"""Validation-only paired group intervals, after all model choices are frozen."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from scripts.healthy_references import rows_for
from .data import CROPS, verify_contract


def intervals(root, names):
    labels = verify_contract()["label_map"]
    rows = [r for r in rows_for("validation") if r["label"] in labels]
    group, index = np.unique([r["group"] for r in rows], return_inverse=True)
    n = len(CROPS)
    y = np.array([CROPS.index(r["crop"]) for r in rows])
    actual = np.array([labels[r["label"]] for r in rows])
    preds = {}
    for name in names:
        targets, scores, disease = torch.load(root / ("eval-"+name) / "scores.pt", weights_only=True)
        np.testing.assert_array_equal(targets.numpy(), y)
        preds[name] = (n*y + scores.argmax(1).numpy(), disease.argmax(1).numpy() == actual)
    rng = np.random.default_rng(42)
    samples = {name: [] for name in names}
    for _ in range(2000):
        weights = np.bincount(rng.integers(len(group), size=len(group)), minlength=len(group))[index]
        count = weights.sum()
        for name, (codes, hit) in preds.items():
            m = np.bincount(codes, weights=weights, minlength=n*n).reshape(n, n)
            f1 = (2*m.diagonal()/np.maximum(1, m.sum(0)+m.sum(1))).mean()
            samples[name].append([m.trace()/count, f1, weights[hit].sum()/count])
    results = {}
    for a, b in itertools.combinations(names, 2):
        changes = np.array(samples[b])-np.array(samples[a])
        results[b+"-"+a] = np.percentile(100*changes, [2.5, 97.5], axis=0).tolist()
    info = dict(groups=len(group), columns=["crop_accuracy_pp", "macro_f1_pp", "disease_accuracy_pp"],
                intervals=results)
    with (root / "intervals.json").open("x") as stream:
        json.dump(info, stream, indent=2)
    print(info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("names", nargs="+", choices=["A", "B", "C"])
    args = parser.parse_args()
    intervals(args.root, args.names)
