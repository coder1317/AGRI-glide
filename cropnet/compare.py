"""Validation-only crop metrics and frozen AGRINet replay with predicted crop inputs."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from config import Config
from data.manifest import checksum
from inference.gate import is_likely_leaf
from models.deviation import KnownCropEngine
from scripts.healthy_references import rows_for
from scripts.known_report import classification, confusion, report, table
from scripts.known_validation import restore
from training.overnight import metrics
from .data import CROPS, Leaves, verify_contract
from .experiments import folder, load, read_rgb
from .train import setup

POST = Path(Config.OUTPUT_DIR) / "runs/post20"


def rate(mask):
    return float(mask.double().mean()) if mask.numel() else None


def describe(out, y, pred, name, mask):
    cm = confusion(y[mask], pred[mask], len(CROPS))
    table(out / f"{name}_matrix.csv", ["actual / predicted", *CROPS],
          ([k, *r] for k, r in zip(CROPS, cm.tolist())))
    stats = classification(cm)
    table(out / f"{name}_classes.csv",
          ["crop", "support", "predictions", "correct", "precision", "recall", "f1"],
          ([k, *r] for k, r in zip(CROPS, stats.tolist())))
    supported = stats[:, 0] > 0
    return dict(count=int(mask.sum()), accuracy=rate(y[mask] == pred[mask]),
                macro_f1=float(stats[supported, 5].mean()), classes=int(supported.sum()),
                precision=float(stats[supported, 3].mean()), recall=float(stats[supported, 4].mean()))


def calibrate(out, scores, y):
    p = scores.double().softmax(1)
    conf, pred = p.max(1)
    hit = pred == y
    bins = []
    index = (conf * 15).long().clamp_max(14)
    ece = 0.
    for i in range(15):
        mask = index == i
        if mask.any():
            acc, avg = rate(hit[mask]), rate(conf[mask])
            bins.append([i/15, (i+1)/15, int(mask.sum()), avg, acc])
            ece += abs(avg-acc)*rate(mask)
    table(out / "reliability.csv", ["lower", "upper", "n", "mean_score", "accuracy"], bins)
    return dict(ece=ece, mean_score=rate(conf),
                nll=float(F.cross_entropy(scores.double(), y)),
                brier=float((p-F.one_hot(y, len(CROPS))).square().sum(1).mean()))


class Replay:
    def __init__(self, leaves, quality):
        spec = verify_contract()
        self.names = sorted(spec["label_map"], key=spec["label_map"].get)
        self.engine = KnownCropEngine(spec["references"])
        self.crop_ids = torch.tensor([CROPS.index(k.partition("___")[0]) for k in self.names])
        self.sick = torch.tensor([k.partition("___")[2].lower() != "healthy" for k in self.names])
        if (checksum(POST / "epoch18.pth") != "2b62a5211fbe277de2aef025a25edd262e813b3b77224c1066e603382cc754d2"
                or checksum(POST / "validation.pt") != "4d90ec5142a38dccb27dfc511a7171e241d1bedf4fd01a8051dbd60c3a7d794c"):
            raise ValueError("Changed epoch 18 evidence")
        self.model = restore(POST / "epoch18.pth", spec)
        self.y, f, self.visual, self.original, _, _ = torch.load(POST / "validation.pt", weights_only=True)
        self.rows = [r for r in rows_for("validation") if r["label"] in spec["label_map"]]
        assert [r["path"] for r in self.rows] == [row[0] for row in leaves.rows]
        assert torch.equal(self.y, torch.tensor([spec["label_map"][r["label"]] for r in self.rows]))
        self.raw = f[:, :26].numpy().copy()
        self.raw[:, [9, 10, 12, 15]] = 0
        self.actual = self.crop_ids[self.y]
        self.quality = quality
        rebuilt = self.vector(self.actual)
        torch.testing.assert_close(rebuilt, f, rtol=1e-5, atol=1e-5)
        baseline = self.infer(self.actual)
        assert torch.equal(baseline.argmax(1), self.original.argmax(1))
        assert int((baseline.argmax(1) == self.y).sum()) == 8655

    def vector(self, crop_ids):
        return torch.from_numpy(np.stack([self.engine.vector(raw, CROPS[c])
                                          for raw, c in zip(self.raw, crop_ids.tolist())]))

    def infer(self, ids):
        feat = self.model.feat_branch(self.vector(ids))
        logits = self.model.heads(torch.cat([self.visual, feat], 1))[0]
        if not torch.isfinite(logits).all():
            raise ValueError("Nonfinite AGRINet output")
        return logits

    def evaluate(self, out, ids):
        scores = self.infer(ids)
        conf, pred = scores.softmax(1).max(1)
        hit = self.y == pred
        accepted = self.quality & (self.crop_ids[pred] == ids) & (conf >= Config.CONF_THRESHOLD)
        result, _ = report(out, self.names, self.y, pred)
        result.update(gate_coverage=rate(accepted), gate_accuracy=rate(hit[accepted]),
                      gate_correct=int((hit & accepted).sum()), accepted=int(accepted.sum()),
                      wrong_crop_inputs=int((ids != self.actual).sum()),
                      accepted_wrong_crop_inputs=int((accepted & (ids != self.actual)).sum()))
        return result, scores


@torch.inference_mode()
def compare(root, name):
    out = root / ("eval-" + name)
    out.mkdir()
    run = folder(root, name)
    leaves = Leaves("validation")
    y = torch.tensor([row[2] for row in leaves.rows])
    model = load(name, run / "best_macro_f1.pth")
    source = folder(root, "A") if name == "B" else run
    cached = torch.load(source / "validation.pt", map_location="cpu", weights_only=True)
    key = cached if name == "C" else cached["key"]
    if key["rows"] != leaves.identity or key["split"] != "validation" or not torch.equal(y, cached["targets"]):
        raise ValueError("Mismatched cached order")
    logits = model.head(cached["features"])
    assert torch.isfinite(logits).all()
    conf, pred = logits.softmax(1).max(1)
    history = json.loads((run / "history.json").read_text())
    best = max(history, key=lambda row: row["macro_f1"])
    assert metrics(confusion(y, pred, len(CROPS))) == (best["accuracy"], best["macro_f1"])
    quality_path = root / "validation_quality.pt"
    if not quality_path.exists():
        quality = torch.tensor([is_likely_leaf(read_rgb(row))[0] for row in leaves.rows])
        torch.save((leaves.identity, quality), quality_path)
    identity, quality = torch.load(quality_path, weights_only=True)
    assert identity == leaves.identity
    replay = Replay(leaves, quality)
    assert torch.equal(replay.actual, y)
    sick = replay.sick[replay.y]
    result = dict(epoch=best["epoch"], epochs=len(history),
                  all=describe(out, y, pred, "crop", torch.ones_like(sick)),
                  healthy=describe(out, y, pred, "healthy", ~sick),
                  diseased=describe(out, y, pred, "diseased", sick),
                  calibration=calibrate(out, logits, y),
                  checkpoint_bytes=(run / "best_macro_f1.pth").stat().st_size,
                  parameters=sum(p.numel() for p in model.parameters()))
    torch.save(model.state_dict(), out / "weights.pt")
    result["weights_bytes"] = (out / "weights.pt").stat().st_size
    known, baseline = replay.evaluate(out / "known", y)
    result["known"] = known
    result["predicted"], automatic = replay.evaluate(out / "predicted", pred)
    torch.save((y, logits, automatic), out / "scores.pt")
    rows = []
    for t in (0, .5, .7, .8, .9, .95, .975, .99, .995, .999):
        auto = conf >= t
        hit = automatic.argmax(1) == replay.y
        ref = baseline.argmax(1) == replay.y
        rows.append([t, int(auto.sum()), rate(auto), rate((pred == y)[auto]),
                     rate(hit[auto]), rate(ref[auto]), rate(torch.where(auto, hit, ref))])
    table(out / "coverage.csv", ["min_score", "n", "coverage", "crop_accuracy", "disease_accuracy",
                                "known_same_subset", "perfect_manual_fallback_overall"], rows)
    (out / "summary.json").write_text(json.dumps(result, indent=2))
    print(result)


@torch.inference_mode()
def latency(root, name):
    # Separate process. Timed calls start at decoded RGB and include the transform.
    model = load(name, folder(root, name) / "best_macro_f1.pth")
    leaves = Leaves("validation")
    sample = np.random.default_rng(42).permutation(len(leaves))[:220]
    times = []
    answers = []
    for i, idx in enumerate(sample):
        rgb = read_rgb(leaves.rows[idx])
        start = perf_counter()
        prediction = model.predict(rgb)
        elapsed = 1000 * (perf_counter()-start)
        if i >= 20:
            times.append(elapsed)
        answers.append(CROPS.index(prediction["crop"]))
    y, logits, _ = torch.load(root / ("eval-" + name) / "scores.pt", weights_only=True)
    assert torch.equal(torch.tensor(answers), logits[sample].argmax(1))
    record = dict(n=len(times), p50_p95_ms=np.percentile(times, [50, 95]).tolist(),
                  verified=len(answers))
    with (root / ("eval-" + name) / "timing.json").open("x") as stream:
        json.dump(record, stream, indent=2)
    print(record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("name", choices=["A", "B", "C"])
    parser.add_argument("--latency", action="store_true")
    args = parser.parse_args()
    setup()
    (latency if args.latency else compare)(args.root, args.name)
