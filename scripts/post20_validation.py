"""Report frozen validation replays. Only uses validation and train references."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from data.known import contract
from models.deviation import KnownCropEngine
from scripts.healthy_references import rows_for
from scripts.known_report import confusion, paired_intervals, report, table
from scripts.known_validation import restore
from training.overnight import metrics


@torch.inference_mode()
def analyze(folder, history):
    spec = contract()
    names = sorted(spec["label_map"], key=spec["label_map"].get)
    rows = [r for r in rows_for("validation") if r["label"] in names]
    y, f, visual, scores, _, last = torch.load(folder / "validation.pt", weights_only=True)
    assert torch.equal(y, torch.tensor([spec["label_map"][r["label"]] for r in rows]))
    assert torch.isfinite(f).all() and f.shape == (len(y), 78)
    model = restore(folder / "epoch18.pth", spec)
    engine = KnownCropEngine(spec["references"])
    crops = sorted(engine.centers)
    crop_ids = torch.tensor([crops.index(engine.key(n.split("___")[0])) for n in names])
    actual = crop_ids[y]
    pred = scores.argmax(1)
    summary = {}
    for epoch, logits in [(18, scores), (20, last)]:
        result, _ = report(folder / f"val{epoch}", names, y, logits.argmax(1))
        recorded = history[epoch - 1]
        result["matches_history"] = (recorded["validation_accuracy"] == result["accuracy"]
                                     and recorded["macro_f1"] == result["macro_f1"])
        summary[str(epoch)] = result
    summary["20_minus_18"] = paired_intervals(rows, y, scores, last)
    summary["varying_signed"] = int((f[:, 52:].std(0) > 0).sum())

    def predict(inputs):
        logits = model.heads(torch.cat([visual, model.feat_branch(inputs)], 1))[0]
        assert torch.isfinite(logits).all()
        return logits

    baseline = predict(f)
    assert torch.equal(baseline.argmax(1), pred)
    generator = torch.Generator().manual_seed(42)
    shuffled = torch.arange(len(y))
    for c in range(len(crops)):
        idx = (actual == c).nonzero().flatten()
        shuffled[idx] = idx[torch.randperm(len(idx), generator=generator)]
    signed = list(range(52, 78))
    derived = [9, 10, 12, 15]
    probes = {}
    for key, slots in [("signed_zero", signed), ("all_deviations_zero", derived + signed),
                       ("within_crop_signed_shuffle", signed), ("within_crop_vector_shuffle", list(range(78))),
                       ("primitive_only", derived + list(range(26, 78))), ("zeros", list(range(78)))]:
        modified = f.clone()
        modified[:, slots] = f[shuffled][:, slots] if "shuffle" in key else 0
        logits = predict(modified)
        p = logits.argmax(1)
        acc, f1 = metrics(confusion(y, p, len(names)))
        probes[key] = dict(accuracy=acc, macro_f1=f1, changes=int((pred != p).sum()),
                           crop_accuracy=float((crop_ids[p] == actual).double().mean()))
        if key == "signed_zero":
            probes[key]["delta_interval"] = paired_intervals(rows, y, scores, logits)
    summary["ablation"] = probes

    # Rebuild every vector from image primitives, overwriting all four derived slots.
    # Each candidate is scored independently of the dataset crop.
    raw = f[:, :26].numpy().copy()
    raw[:, derived] = 0
    candidates, mass = [], []
    for c, crop in enumerate(crops):
        inputs = torch.from_numpy(np.stack([engine.vector(row, crop) for row in raw]))
        torch.testing.assert_close(inputs[actual == c], f[actual == c], atol=1e-5, rtol=1e-5)
        logits = predict(inputs)
        candidates.append(logits.argmax(1))
        mass.append(logits.softmax(1)[:, crop_ids == c].sum(1))
    guesses = torch.stack(candidates, 1)
    choice = torch.stack(mass, 1).argmax(1)
    selected = guesses[torch.arange(len(y)), choice]
    ids = torch.arange(len(crops))[None, :]
    wrong = actual[:, None] != ids
    matrix = confusion(actual, choice, len(crops))
    table(folder / "crop_probe.csv", ["actual / candidate", *crops],
          ([name, *r] for name, r in zip(crops, matrix.tolist())))
    summary["crop_probe"] = dict(
        candidate_accuracy=metrics(matrix)[0], candidate_macro_f1=metrics(matrix)[1],
        candidate_disease_accuracy=float((selected == y).double().mean()),
        majority_share=float(matrix.sum(1).max() / len(y)),
        wrong_trials=int(wrong.sum()),
        follows_wrong=int(((crop_ids[guesses] == ids) & wrong).sum()),
        switched=int(((guesses != pred[:, None]) & wrong).sum()))
    (folder / "validation.json").write_text(json.dumps(summary, indent=2))
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("history", type=Path)
    args = parser.parse_args()
    analyze(args.folder, json.loads(args.history.read_text()))
