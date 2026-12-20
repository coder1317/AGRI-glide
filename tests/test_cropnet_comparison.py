"""Small synthetic checks only, without pretrained downloads or training."""
import numpy as np
import pytest
import torch

from cropnet.compare import calibrate, describe
from cropnet.experiments import Enhanced, large_transform, plateau
from cropnet.train import setup


@pytest.mark.parametrize("name,dim,size", [("B", 576, 160), ("C", 960, 224)])
def test_architecture_and_frozen_bn(name, dim, size):
    setup()
    model = Enhanced(name).train()
    assert not any(p.requires_grad for p in model.backbone.parameters())
    assert not any(m.training for m in model.backbone.modules())
    assert [m.p for m in model.head if isinstance(m, torch.nn.Dropout)] == [.3, .3]
    assert [tuple(m.weight.shape) for m in model.head if isinstance(m, torch.nn.Linear)] == [
        (256, dim), (128, 256), (15, 128)]
    rgb = np.full((192, 250, 3), 100, dtype=np.uint8)
    assert large_transform(rgb).shape == (3, 224, 224)
    with torch.no_grad():
        assert model.eval()(torch.zeros(1, 3, size, size)).shape == (1, 15)
        result = model.predict(rgb)
    assert sum(result["scores"].values()) == pytest.approx(1)


def test_patience_counts_ties():
    history = [{"epoch": i+1, "macro_f1": value}
               for i, value in enumerate([.1, .4, .4, .3, .3, .3, .4])]
    assert not plateau(history[:-1])
    assert plateau(history)
    assert not plateau(history + [dict(epoch=8, macro_f1=.401)])


def test_reliability_and_missing_classes(tmp_path):
    y = torch.tensor([0, 1])
    probs = torch.zeros(2, 15)
    probs[:, :2] = torch.tensor([[.8, .2], [.8, .2]])
    result = calibrate(tmp_path, probs.log(), y)
    assert result["ece"] == pytest.approx(.3)
    assert result["brier"] == pytest.approx(.68)
    metrics = describe(tmp_path, y, probs.argmax(1), "example", y >= 0)
    assert metrics["classes"] == 2 and metrics["macro_f1"] == pytest.approx(1/3)
