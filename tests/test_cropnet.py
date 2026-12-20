"""CropNet tests use development metadata and tiny synthetic tensors only."""
import shutil

import numpy as np
import pytest
import torch

from cropnet.data import CROPS, Leaves, transform, verify_contract
from cropnet.model import CropNet
from cropnet.train import (cache, evaluate, restore, save_epoch, setup, sync_aliases,
                           train_epoch)
from models.deviation import KnownCropEngine
from scripts.healthy_references import rows_for


@pytest.fixture
def model():
    setup()
    return CropNet(pretrained=False)


def test_crop_contract_and_no_leakage():
    spec = verify_contract()
    engine = KnownCropEngine(spec["references"])
    assert len(CROPS) == len(set(CROPS)) == 15
    assert set(CROPS) == {label.split("___")[0] for label in spec["label_map"]}
    for crop in CROPS:
        assert engine.key(crop) == crop.lower()
    with pytest.raises(ValueError):
        Leaves("test")
    groups, hashes = set(), set()
    for row in rows_for("train"):
        groups.add(row["group"])
        hashes.add(row["sha256"])
    for row in rows_for("validation"):
        assert row["group"] not in groups and row["sha256"] not in hashes
    for part, count in [("train", 54167), ("validation", 11615)]:
        data = Leaves(part)
        assert len(data) == count
        assert all(path.split("/")[1].split("___")[0] == CROPS[y] for path, _, y in data.rows)


def test_rgb_and_inference(model, tmp_path):
    rgb = np.zeros((224, 260, 3), dtype=np.uint8)
    rgb[:, :, 0] = 255
    x = transform(rgb)
    assert x.shape == (3, 160, 160)
    torch.testing.assert_close(x[:, 0, 0], torch.tensor([.515/.229, -.456/.224, -.406/.225]))
    with pytest.raises(ValueError):
        transform(rgb[:, :, 0])
    expected = model.eval().predict(rgb)
    assert expected["crop"] in CROPS and sum(expected["scores"].values()) == pytest.approx(1)
    opt = torch.optim.AdamW(model.head.parameters())
    save_epoch(tmp_path, model, opt, [{"epoch": 1}], False)
    assert CropNet.load(tmp_path / "epoch01.pth").predict(rgb) == expected
    save_epoch(tmp_path, model, opt, [{"epoch": 1}, {"epoch": 2}], True)
    with pytest.raises(ValueError):
        CropNet.load(tmp_path / "epoch02.pth")


def test_frozen_parameters_bn_and_repeatable_resume(model, tmp_path):
    before = {k: v.clone() for k, v in model.backbone.state_dict().items()}
    initial = model.head.weight.detach().clone()
    model.train()
    assert not any(m.training for m in model.backbone.modules())
    images = torch.randn(9, 3, 160, 160)
    data = model.backbone(images), torch.arange(9)
    torch.testing.assert_close(model(images), model.head(data[0]))
    opt = torch.optim.AdamW(model.head.parameters())
    train_epoch(model, opt, data, 1)
    assert model.head.weight.grad.norm() > 0 and not torch.equal(initial, model.head.weight)
    assert all(p.grad is None and not p.requires_grad for p in model.backbone.parameters())
    assert all(torch.equal(before[k], t) for k, t in model.backbone.state_dict().items())
    history = [dict(epoch=1, **evaluate(model, data))]
    save_epoch(tmp_path, model, opt, history, True)
    with pytest.raises(FileExistsError):
        save_epoch(tmp_path, model, opt, history, True)
    train_epoch(model, opt, data, 2)
    other = CropNet(pretrained=False)
    opt2 = torch.optim.AdamW(other.head.parameters())
    assert restore(tmp_path, other, opt2, True) == history
    train_epoch(other, opt2, data, 2)
    assert all(torch.equal(v, other.state_dict()[k]) for k, v in model.state_dict().items())


def test_different_winners_and_ties(tmp_path):
    history = []
    for i, (accuracy, f1) in enumerate([(0.8, 0.7), (0.6, 0.8), (0.8, 0.8)], 1):
        (tmp_path / f"epoch{i:02}.pth").write_text(str(i))
        history.append(dict(epoch=i, accuracy=accuracy, macro_f1=f1))
        sync_aliases(tmp_path, history)
    for key, expected in [("best_accuracy", "1"), ("best_macro_f1", "2"), ("latest", "3")]:
        assert (tmp_path / f"{key}.pth").read_text() == expected


def test_partition_cache_guard(model, tmp_path):
    class Tiny:
        split, identity = "train", "a"
        rows = [("", "", 0)]

        def __len__(self):
            return 1

        def __getitem__(self, index):
            return torch.ones(3, 160, 160), 0

    data = Tiny()
    x, y = cache(tmp_path, data, model)
    assert x.shape == (1, 576) and y.tolist() == [0]
    assert torch.equal(cache(tmp_path, data, model)[0], x)
    shutil.copyfile(tmp_path / "train.pt", tmp_path / "validation.pt")
    data.split = "validation"
    with pytest.raises(ValueError, match="partition"):
        cache(tmp_path, data, model)
    data.split, data.identity = "train", "b"
    with pytest.raises(ValueError, match="stale"):
        cache(tmp_path, data, model)
    data.split = "test"
    with pytest.raises(ValueError, match="test caching"):
        cache(tmp_path, data, model)
