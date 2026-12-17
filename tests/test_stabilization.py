import json
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pytest
import torch

from config import Config
from data.dataset import HybridDataset
from data.transforms import get_val_transform
from export.export_onnx import export_onnx
from inference.pipeline import InferencePipeline
from models.deviation import FEATURE_VERSION, build_78_vector, measured_features
from models.hybrid import HybridModel
from scripts.audit_dataset import audit
from training.train import optimizer_for, run_epoch


def leaf():
    image = np.random.default_rng(42).integers(0, 100, (96, 96, 3), dtype=np.uint8)
    image[:, :, 1] += 100
    return image


def test_split_and_corruption_checks(tmp_path):
    for split, name in zip(("train","val","test"), ("a","b","a")):
        folder = tmp_path / split / name
        folder.mkdir(parents=True)
        assert cv2.imwrite(str(folder / "leaf.png"), leaf())
    (folder / "bad.jpg").write_bytes(b"bad")
    report = audit(tmp_path, {"a":0,"b":1})
    assert not report["clean"] and len(report["conflicts"]) == 1
    assert report["overlap"]["train/val"] == 1
    assert any("Unreadable" in e for e in report["errors"])
    with pytest.raises(ValueError, match="Unreadable"):
        HybridDataset(tmp_path, "test", get_val_transform(), {"a":0})[0]


def test_same_pixels_different_labels(tmp_path):
    labels = {"Apple___healthy":0, "Rice___Brownspot":1}
    for key in labels:
        folder = tmp_path / "train" / key
        folder.mkdir(parents=True)
        assert cv2.imwrite(str(folder / "leaf.png"), leaf()[:,:,::-1])
    ds = HybridDataset(tmp_path, "train", get_val_transform(), labels)
    x, features, label = ds[0]
    other_x, other_features, other_label = ds[1]
    assert label != other_label
    assert torch.equal(features, other_features) and torch.equal(x, other_x)
    assert not features[26:].any()
    assert not torch.equal(features, torch.from_numpy(measured_features(255-leaf())))


@pytest.mark.parametrize("phase", [1,2])
def test_disease_training_updates_both_branches(phase):
    torch.manual_seed(42)
    model = HybridModel(3)
    opt = optimizer_for(model, phase)
    assert {id(p) for g in opt.param_groups for p in g["params"]} == {id(p) for p in model.parameters()}
    weights = [model.cnn_branch.stem[0].weight, model.feat_branch.net[0].weight,
               model.heads.disease_head.weight]
    before = [w.detach().clone() for w in weights]
    batch = (torch.randn(3,3,224,224), torch.rand(3,78), torch.arange(3))
    run_epoch(model, [batch], torch.nn.CrossEntropyLoss(), "cpu", opt)
    for w, prev in zip(weights, before):
        assert w.grad.norm() > 0 and not torch.equal(w, prev)
    for head in (model.heads.score_head, model.heads.severity_head, model.heads.cause_head):
        assert all(p.grad is None for p in head.parameters())


def test_legacy_request_is_single_pass_and_needs_crop():
    pipeline = InferencePipeline()
    assert pipeline.loaded, pipeline.load_error
    with patch.object(pipeline.model, "forward", wraps=pipeline.model.forward) as forward:
        for crop in (None, "", "unknown", "rice", "tom"):
            assert not pipeline.predict(leaf(), crop)["success"]
        for invalid in (b"", b"bad", np.empty((0,0,3)), np.array([1]), np.full((50,50,3), np.nan)):
            assert not pipeline.predict(invalid, "tomato")["success"]
        assert not forward.called
        result = pipeline.predict(leaf(), "tomato")
        assert result["success"] and forward.call_count == 1
        assert not {"health_score","severity","cause","health_score_engine"} & result.keys()
        assert result["timing_ms"]["total"] >= result["inference_ms"]


def test_new_contract_parity_and_incompatible_checkpoint(tmp_path):
    labels = json.loads(Path(Config.LABEL_MAP).read_text())
    state = dict(features=FEATURE_VERSION, label_map=labels, model_state_dict=HybridModel(len(labels)).state_dict())
    path = tmp_path / "fixture.pth"
    torch.save(state, path)
    pipeline = InferencePipeline(path)
    with patch.object(pipeline.model, "forward", wraps=pipeline.model.forward) as forward:
        assert pipeline.predict(leaf())["success"]
        x, features = forward.call_args.args
        assert torch.equal(x[0].cpu(), get_val_transform()(leaf()))
        np.testing.assert_array_equal(features[0].cpu().numpy(), measured_features(leaf()))
    torch.save(dict(state, features="unexpected"), path)
    assert not InferencePipeline(path).loaded


def test_invalid_baselines_and_derived_cdi():
    base = np.full(26, .3, np.float32)
    raw = base.copy()
    raw[15] = 0
    first = build_78_vector(raw, base)
    raw[11] = .8
    second = build_78_vector(raw, base)
    assert first[15] != second[15]
    for bad in (np.nan, np.inf):
        base[0] = bad
        with pytest.raises(ValueError):
            build_78_vector(raw, base)


def test_verified_onnx_export(tmp_path, monkeypatch):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    monkeypatch.chdir(tmp_path)
    output = tmp_path / "model.onnx"
    assert export_onnx(output=output) == output
    with pytest.raises(FileExistsError):
        export_onnx(output=output)
