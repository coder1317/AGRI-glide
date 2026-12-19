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


def test_completed_run_extension(tmp_path, monkeypatch):
    """Exercise epoch selection without doing any training or saving weights."""
    from training import overnight

    class EmptyData:
        def __len__(self):
            return 4

    history = [dict(epoch=i, train_loss=1., validation_accuracy=.5, macro_f1=.6)
               for i in range(1, 6)]
    progress = dict(history=history, offset=0, loss_sum=0.)
    train = EmptyData()
    seen = []

    def loader(data, **kwargs):
        if data is train:
            seen.append((data.epoch, kwargs["batch_size"], kwargs["num_workers"]))
        return []

    with patch.object(overnight, "restore_training") as restore, \
            patch.object(overnight, "fresh", side_effect=AssertionError), \
            patch.object(overnight, "save") as save:
        restore.return_value = (torch.nn.Identity(), torch.nn.Identity(), progress)
        monkeypatch.setattr(overnight, "DataLoader", loader)
        monkeypatch.setattr(overnight, "metrics", lambda matrix: (.7, .55))
        run_training(tmp_path, {"label_map": {"a": 0}}, train, EmptyData(),
                     lambda: False, resume=True, epochs=10)
        assert seen == [(i, 4, 2) for i in range(5, 10)]
        assert [r["epoch"] for r in history] == list(range(1, 11))
        assert all(call.args[0].name == "latest.pth" for call in save.call_args_list)
        assert (tmp_path / "training.png").exists()


def test_validation_metrics(tmp_path):
    from scripts.known_report import report
    labels = ["Apple___Healthy", "Apple___scab", "Pear___rot"]
    result, stats = report(tmp_path, labels, torch.tensor([0, 0, 1, 2]), torch.tensor([0, 1, 1, 1]))
    assert result["accuracy"] == .5
    assert result["wrong_crop"] == 1
    assert result["binary_actual_by_predicted"] == [[1, 1], [0, 2]]
    assert stats[1].tolist() == pytest.approx([1, 3, 1, 1/3, 1, .5])
    assert stats[2, 3:].tolist() == [0, 0, 0]


def test_wrong_crop_probe_and_group_pairing():
    from scripts.known_report import crop_test, paired_intervals

    refs = contract()["references"]
    refs["crops"] = {crop: refs["crops"][crop] for crop in ("Apple", "Tomato")}
    engine = KnownCropEngine(refs)
    names = ["Apple___healthy", "Tomato___Early_blight"]
    features = torch.from_numpy(np.stack([engine.vector(np.zeros(26), crop)
                                          for crop in refs["crops"]]))

    class ReferenceOnly:
        def feat_branch(self, x):
            return x[:, 26:52]

        def heads(self, x):
            return (-torch.cdist(x[:, 1:], features[:, 26:52]),)

    y = torch.arange(2)
    result = crop_test(ReferenceOnly(), torch.zeros(2, 1), features, y, y, engine, names)
    assert result["trials"] == 2
    assert result["followed_wrong_crop"] == result["changed"] == 1
    assert result["correct"] == 0
    scores = torch.eye(2)
    intervals = paired_intervals([{"group": "a"}] * 2, y, scores, scores)
    assert intervals == dict(groups=1, accuracy=[0, 0], macro_f1=[0, 0])


def test_confidence_errors_and_averages(tmp_path):
    import csv
    from scripts.compare_known import confidence_errors
    from scripts.known_report import report

    names = ["Apple___healthy", "Apple___scab"]
    y = torch.tensor([0, 1, 1, 1])
    scores = torch.tensor([[5., 0.], [5., 0.], [1., 0.], [0., 4.]])
    val = [dict(path=str(i), group="a") for i in range(4)]
    counts = confidence_errors(tmp_path, val, names, y, scores)
    assert counts == dict(at_least_90=3, errors_at_least_90=1, errors_at_least_95=1, error_groups=1)
    with (tmp_path / "high_confidence_errors.csv").open() as stream:
        assert [row["path"] for row in csv.DictReader(stream)] == ["1"]
    result, _ = report(tmp_path, names, y, scores.argmax(1))
    assert result["balanced_accuracy"] == pytest.approx(2/3)
    assert result["weighted_precision"] == pytest.approx(5/6)
    assert result["weighted_f1"] == .5
    assert result["diseased_recall"] == pytest.approx(1/3)
