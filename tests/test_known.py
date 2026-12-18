import json
from unittest.mock import patch

import cv2
import numpy as np
import pytest
import torch

from config import Config
from data.known import KnownDataset, contract
from inference.pipeline import InferencePipeline
from models.deviation import KnownCropEngine, fit_reference, measured_features
from models.hybrid import HybridModel
from scripts.healthy_references import healthy_rows
from training.overnight import metrics, run_training


def test_training_provenance():
    from collections import Counter
    rows = healthy_rows()
    stats = contract()["references"]["crops"]
    assert len(rows)==16903
    assert {k:v["count"] for k,v in stats.items()} == Counter(r["crop"] for r in rows)
    assert all(r["split"]=="train" and r["label"].lower().endswith("___healthy") for r in rows)


def test_zero_dispersion_and_derived_statistics():
    refs = contract()["references"]
    x = np.zeros((3,26))
    x[2,7] = .6
    refs["crops"]["Apple"] = fit_reference(x)
    stats = refs["crops"]["Apple"]
    assert stats["mean"][9] == pytest.approx(.2)
    assert stats["std"][9] == pytest.approx(np.std([0,0,.6]))
    assert stats["median"][9] == stats["mad"][9] == 0
    engine = KnownCropEngine(refs)
    vec = engine.vector(x[2],"apple")
    assert vec.shape==(78,) and vec[15]==pytest.approx(.2)
    assert np.isfinite(vec).all() and 0 < vec[61] <= 1
    for bad in (None,"","rice","Orange","squash","Apple___healthy"):
        with pytest.raises(ValueError):
            engine.vector(x[2],bad)
    for bad in (np.inf,np.nan):
        with pytest.raises(ValueError):
            engine.vector(np.full(26,bad),"Apple")


def test_real_contract_fusion_and_crop_selection(tmp_path,monkeypatch):
    spec = contract()
    model = HybridModel(len(spec["label_map"])).eval()
    path = tmp_path/"model.pth"
    torch.save(dict(**spec,model_state_dict=model.state_dict()),path)
    pipeline = InferencePipeline(path)
    assert pipeline.loaded
    img = np.random.default_rng(2).integers(0,120,(160,180,3),dtype=np.uint8)
    img[:,:,1]+=110
    file = tmp_path/"leaf.png"
    cv2.imwrite(str(file),img[:,:,::-1])
    monkeypatch.setattr(Config,"DATA_DIR",str(tmp_path))
    from data.manifest import checksum
    ds = KnownDataset("train",spec,augment=False)
    ds.samples = [(file.name,checksum(file),"Apple","Apple___healthy")]
    x,f,_ = ds[0]
    with patch.object(pipeline.model,"forward",wraps=pipeline.model.forward) as forward:
        assert not pipeline.predict(img,"Rice")["success"]
        assert not forward.called
        assert pipeline.predict(img,"Apple")["success"]
        a,b = forward.call_args.args
        assert torch.equal(x,a[0].cpu()) and torch.equal(f,b[0].cpu())
    alt = ds.engine.features(img,"Tomato")
    assert np.any(alt[26:52]!=f[26:52].numpy())
    assert measured_features(img)[26:].sum()==0
    with torch.no_grad():
        assert not torch.equal(model(x[None],f[None])[0],model(x[None],torch.zeros_like(f[None]))[0])


def test_f1_and_resume(tmp_path):
    acc,f1 = metrics(torch.tensor([[2,0],[1,1]]))
    assert acc==.75 and f1==pytest.approx((.8+2/3)/2)
    spec = contract()
    samples = torch.utils.data.TensorDataset(torch.randn(8,3,224,224),torch.rand(8,78),torch.arange(8))
    run_training(tmp_path,spec,samples,samples,lambda:True,workers=0,epochs=1)
    state = torch.load(tmp_path/"latest.pth",weights_only=True)
    assert state["progress"]["offset"]==4 and state["optimizer"]["state"]
    del state
    run_training(tmp_path,spec,samples,samples,lambda:False,True,workers=0,epochs=1)
    assert (tmp_path/"best.pth").exists() and (tmp_path/"training.png").stat().st_size>0
    assert len(json.loads((tmp_path/"history.json").read_text()))==1
