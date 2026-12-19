"""Compare the preserved v4 epoch 5 and 10 validation caches, before gating."""
import argparse
import json
from pathlib import Path

import torch

from data.known import contract
from scripts.healthy_references import rows_for
from scripts.known_report import paired_intervals, report, table


def confidence_errors(folder, rows, names, y, scores):
    confidence, pred = scores.softmax(1).max(1)
    indices = (confidence >= .90) & (pred != y)
    ordered = indices.nonzero().flatten()
    ordered = ordered[confidence[ordered].argsort(descending=True)]
    table(folder / "high_confidence_errors.csv",
          ["path", "group", "actual", "predicted", "softmax"],
          ([rows[i]["path"], rows[i]["group"], names[y[i]], names[pred[i]],
            float(confidence[i])] for i in ordered.tolist()))
    return dict(at_least_90=int((confidence >= .90).sum()), errors_at_least_90=len(ordered),
                errors_at_least_95=int((indices & (confidence >= .95)).sum()),
                error_groups=len({rows[i]["group"] for i in ordered.tolist()}))


def compare(previous, folder):
    torch.set_num_threads(2)
    labels = contract()["label_map"]
    names = sorted(labels, key=labels.get)
    val = [r for r in rows_for("validation") if r["label"] in labels]
    old_y, old_f, _, _, _, old = torch.load(previous / "validation.pt", weights_only=True)
    y, features, _, new = torch.load(folder / "validation.pt", weights_only=True)
    if (not torch.equal(old_y, y) or not torch.equal(old_f, features)
            or y.tolist() != [labels[r["label"]] for r in val]):
        raise ValueError("Validation data or features changed")
    history = json.loads((folder / "history.json").read_text())
    results = dict(images=len(val), paired_delta_95=paired_intervals(val, y, old, new))
    stats = []
    for epoch, scores in [(5, old), (10, new)]:
        if scores.shape != (len(y), len(labels)) or not torch.isfinite(scores).all():
            raise ValueError("Invalid logits")
        dest = folder / f"epoch{epoch}"
        result, rows = report(dest, names, y, scores.argmax(1))
        saved = history[epoch - 1]
        if (result["accuracy"] != saved["validation_accuracy"] or
                result["macro_f1"] != saved["macro_f1"]):
            raise ValueError(f"Epoch {epoch} validation metrics differ from history")
        result.update(confidence_errors(dest, val, names, y, scores))
        results[str(epoch)] = result
        stats.append(rows)
    (folder / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
    a, b = stats
    table(folder / "class_changes.csv",
          ["label", "support", "correct_change", "recall5", "recall10", "f1_5", "f1_10", "delta_f1"],
          ([n, int(a[i,0]), int(b[i,2]-a[i,2]), *map(float, (a[i,4], b[i,4], a[i,5], b[i,5],
            b[i,5]-a[i,5]))] for i, n in enumerate(names)))
    crops = sorted({r["crop"] for r in val})
    changes = []
    for crop in crops:
        mask = [name.startswith(crop + "___") for name in names]
        support = int(a[mask,0].sum())
        acc5, acc10 = [float(s[mask,2].sum()) / support for s in stats]
        changes.append([crop, support, acc5, acc10, acc10 - acc5,
                        float(a[mask,5].mean()), float(b[mask,5].mean())])
    table(folder / "crop_changes.csv",
          ["crop", "support", "accuracy5", "accuracy10", "delta", "macro_f1_5", "macro_f1_10"], changes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    compare(args.previous, args.folder)
