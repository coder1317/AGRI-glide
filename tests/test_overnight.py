"""Test checkpoint control flow without training or loading dataset images."""
import json
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from training import overnight


@pytest.fixture
def simulate(tmp_path, monkeypatch):
    class Train:
        def __len__(self):
            return 8

    train = Train()
    val = SimpleNamespace()
    seen = []
    progress = dict(history=[dict(epoch=i, train_loss=1., validation_accuracy=.5,
                                  macro_f1=i/20) for i in range(1, 11)],
                    offset=0, loss_sum=0.)
    latest = tmp_path / "latest.pth"

    def restore(path, spec):
        state = torch.load(path, weights_only=True)["progress"] if path.exists() else progress
        return torch.nn.Identity(), torch.nn.Identity(), state

    def loader(data, **kwargs):
        if data is train:
            seen.append((train.epoch + 1, kwargs["sampler"]))
            assert kwargs["batch_size"] == 4 and kwargs["num_workers"] == 2
        return []

    monkeypatch.setattr(overnight, "restore_training", restore)
    monkeypatch.setattr(overnight, "DataLoader", loader)

    def run(scores, patience=4, stop=lambda: False):
        scores = iter(scores)
        monkeypatch.setattr(overnight, "metrics", lambda _: (.9, next(scores)))
        overnight.run_training(tmp_path, {"label_map": {"a": 0}}, train, val, stop,
                               resume=True, epochs=20, patience=patience)
        return torch.load(latest, weights_only=True)["progress"]

    return run, seen, progress


def test_patience_includes_ties_and_survives_resume(simulate, tmp_path):
    run, seen, _ = simulate
    assert len(run([.50, .49], stop=lambda: True)["history"]) == 11
    assert len(run([.48, .50, .49], patience=None)["history"]) == 14
    assert len(run([])["history"]) == 14
    assert [e for e, _ in seen] == [11, 12, 13, 14]
    assert not (tmp_path / "epoch15.pth").exists()


def test_improvement_resets_patience_and_saves_nonbest_epoch15(simulate, tmp_path):
    run, _, _ = simulate
    state = run([.4, .4, .4, .6, .58, .59, .6, .57])
    assert len(state["history"]) == 18
    best = torch.load(tmp_path / "best.pth", weights_only=True)
    assert best["epoch"] == 14
    assert torch.load(tmp_path / "epoch15.pth", weights_only=True)["epoch"] == 15
    snap = torch.load(tmp_path / "epoch15-resume.pth", weights_only=True)
    assert snap["resume_only"] and len(snap["progress"]["history"]) == 15
    assert snap["progress"]["offset"] == 0 and "optimizer" in snap and "rng" in snap


def test_partial_resume_and_epoch_cap(simulate, tmp_path):
    run, seen, progress = simulate
    progress.update(offset=4, loss_sum=2.)
    state = run([i / 25 for i in range(14, 24)])
    assert [e for e, _ in seen] == list(range(11, 21))
    expected = torch.randperm(8, generator=torch.Generator().manual_seed(52)).tolist()
    assert seen[0][1] == expected[4:]
    assert state["history"][10]["train_loss"] == .25
    assert len(run([])["history"]) == 20
    assert json.loads((tmp_path / "history.json").read_text()) == state["history"]
    with Image.open(tmp_path / "training.png") as graph:
        assert graph.height == 900
        graph.verify()
