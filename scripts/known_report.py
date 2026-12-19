"""Report both checkpoints from scripts.known_validation without reading test data."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from data.known import contract
from models.deviation import KnownCropEngine
from scripts.healthy_references import rows_for
from scripts.known_validation import restore
from training.overnight import metrics


def table(path, columns, rows):
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        writer.writerows(rows)


def classification(matrix):
    actual = matrix.sum(1)
    predicted = matrix.sum(0)
    hits = matrix.diag().double()
    return torch.stack([actual, predicted, hits, hits / predicted.clamp_min(1),
                        hits / actual.clamp_min(1), 2 * hits / (actual + predicted).clamp_min(1)], 1)


def confusion(y, pred, size):
    return torch.bincount(y * size + pred, minlength=size**2).view(size, size)


def report(folder, names, y, pred):
    folder.mkdir(exist_ok=True)
    matrix = confusion(y, pred, len(names))
    acc, f1 = metrics(matrix)
    table(folder / "confusion.csv", ["actual / predicted", *names],
          ([name, *row] for name, row in zip(names, matrix.tolist())))
    columns = ["label", "support", "predictions", "correct", "precision", "recall", "f1"]
    stats = classification(matrix)
    table(folder / "classes.csv", columns, ([k, *r] for k, r in zip(names, stats.tolist())))
    crops = np.array([name.partition("___")[0] for name in names])
    by_crop = []
    for crop in sorted(set(crops)):
        mask = torch.from_numpy(crops == crop)
        n, _, hits = stats[mask, :3].sum(0).tolist()
        by_crop.append((crop, int(n), int(hits), hits / n, int(matrix[mask][:, ~mask].sum())))
    table(folder / "crops.csv", ["crop", "support", "correct", "accuracy", "wrong_crop"], by_crop)
    sick = torch.tensor([int(n.partition("___")[2].lower() != "healthy") for n in names])
    binary = confusion(sick[y], sick[pred], 2)
    # Healthy-only crops can inflate the apparent ability to detect disease.
    mixed = np.isin(crops, crops[sick.bool().numpy()])
    keep = torch.from_numpy(mixed)[y]
    mixed_binary = confusion(sick[y[keep]], sick[pred[keep]], 2)
    table(folder / "health.csv", columns, ([k, *r] for k, r in zip(
        ["healthy", "diseased"], classification(binary).tolist())))
    errors = [(names[i], names[j], int(matrix[i,j]), bool(sick[i] and sick[j]))
              for i,j in matrix.nonzero().tolist() if i != j]
    table(folder / "confusions.csv", ["actual", "predicted", "count", "both_diseased"],
          sorted(errors, key=lambda r: -r[2]))
    precision, recall, _ = stats[:, 3:].mean(0).tolist()
    wp, wr, wf = ((stats[:, 3:] * stats[:, :1]).sum(0) / len(y)).tolist()
    return dict(accuracy=acc, macro_f1=f1, correct=int(matrix.trace()),
                macro_precision=precision, macro_recall=recall, balanced_accuracy=recall,
                weighted_precision=wp, weighted_recall=wr, weighted_f1=wf,
                healthy_recall=float(binary[0,0] / binary[0].double().sum().clamp_min(1)),
                diseased_recall=float(binary[1,1] / binary[1].double().sum().clamp_min(1)),
                binary_accuracy=metrics(binary)[0], binary_actual_by_predicted=binary.tolist(),
                binary_excluding_healthy_only=mixed_binary.tolist(),
                wrong_crop=sum(r[-1] for r in by_crop)), stats


def crop_test(model, visual, features, y, pred, engine, names):
    # Recompute all crop-dependent inputs, including the four derived slots.
    crops = sorted(engine.centers)
    ids = torch.tensor([crops.index(engine.key(n.partition("___")[0])) for n in names])
    actual = ids[y]
    allowed = ids[None, :] == actual[:, None]
    sick = torch.tensor([n.partition("___")[2].lower() != "healthy" for n in names])
    totals = Counter()
    for i, crop in enumerate(crops):
        alt = torch.from_numpy(np.stack([engine.vector(row, crop) for row in features[:, :26].numpy()]))
        mask = actual != i
        torch.testing.assert_close(alt[~mask], features[~mask], atol=1e-5, rtol=1e-5)
        logits = model.heads(torch.cat([visual, model.feat_branch(alt)], 1))[0]
        if not torch.isfinite(logits).all():
            raise ValueError("Nonfinite crop probe")
        changed = logits.argmax(1)
        constrained = logits.masked_fill(~allowed, -torch.inf).argmax(1)
        totals.update(trials=int(mask.sum()), changed=int(((changed != pred) & mask).sum()),
                      correct=int(((changed == y) & mask).sum()),
                      health_changed=int(((sick[changed] != sick[pred]) & mask).sum()),
                      constrained_accuracy=int(((constrained == y) & mask).sum()),
                      followed_wrong_crop=int(((ids[changed] == i) & mask).sum()))
    return {k: v / totals["trials"] for k, v in totals.items() if k != "trials"} | {
        "trials": totals["trials"]}


def paired_intervals(val, y, s4, s5):
    """Percentile intervals resampling capture groups, paired across epochs."""
    _, groups = np.unique([r["group"] for r in val], return_inverse=True)
    count = int(groups.max()) + 1
    size = s4.shape[1]
    codes = [(size*y + s.argmax(1)).numpy() for s in (s4, s5)]
    rng = np.random.default_rng(42)

    def score(code, weights):
        m = np.bincount(code, weights, minlength=size**2).reshape(size, size)
        f1 = 2 * m.diagonal() / np.maximum(1, m.sum(0) + m.sum(1))
        return np.array([m.trace() / m.sum(), f1.mean()])

    changes = []
    for _ in range(2000):
        w = np.bincount(rng.integers(count, size=count), minlength=count)[groups]
        changes.append(score(codes[1], w) - score(codes[0], w))
    acc, f1 = np.percentile(changes, [2.5, 97.5], axis=0).T
    return dict(groups=count, accuracy=acc.tolist(), macro_f1=f1.tolist())


@torch.inference_mode()
def main(folder):
    torch.set_num_threads(2)
    spec = contract()
    names = sorted(spec["label_map"], key=spec["label_map"].get)
    y, features, v4, s4, v5, s5 = torch.load(folder / "validation.pt", weights_only=True)
    val = [r for r in rows_for("validation") if r["label"] in names]
    if y.tolist() != [spec["label_map"][r["label"]] for r in val]:
        raise ValueError("Validation rows mismatch")
    counts = defaultdict(Counter)
    for r in rows_for("train"):
        if r["label"] in names:
            counts[r["crop"]][r["label"]] += 1
    majority = {k: c.most_common(1)[0][0] for k, c in counts.items()}
    baseline = sum(majority[r["crop"]] == r["label"] for r in val) / len(val)
    results = dict(train_majority_by_crop_accuracy=baseline, images=len(val))
    results["paired_delta_95"] = paired_intervals(val, y, s4, s5)
    stats = []
    history = torch.load(folder / "epoch5.pth", weights_only=True)["progress"]["history"]
    for epoch, visual, scores in [(4, v4, s4), (5, v5, s5)]:
        model = restore(folder / f"epoch{epoch}.pth", spec)
        pred = scores.argmax(1)
        recorded = history[epoch - 1]
        measured = metrics(confusion(y, pred, len(names)))
        if measured != (recorded["validation_accuracy"], recorded["macro_f1"]):
            raise ValueError(f"Epoch {epoch} does not reproduce saved metrics: {measured}")
        result, rows = report(folder / f"epoch{epoch}", names, y, pred)
        crops = [n.partition("___")[0] for n in names]
        same = torch.from_numpy(np.equal.outer(crops, crops))[y]
        constrained = scores.masked_fill(~same, -torch.inf).argmax(1)
        result["constrained_accuracy"] = (constrained == y).double().mean().item()
        result["wrong_reference"] = crop_test(model, visual, features, y, pred,
                                               KnownCropEngine(spec["references"]), names)
        results[str(epoch)] = result
        stats.append(rows)
    delta = stats[1] - stats[0]
    table(folder / "changes.csv", ["label", "support", "correct_change", "f1_4", "f1_5", "f1_change"],
          ([names[i], int(stats[0][i,0]), int(delta[i,2]), float(stats[0][i,5]),
            float(stats[1][i,5]), float(delta[i,5])] for i in delta[:,5].argsort().tolist()))
    (folder / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    main(parser.parse_args().folder)
