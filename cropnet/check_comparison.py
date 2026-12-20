"""Cross-check study artifacts without reopening images or updating any weights."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from data.manifest import checksum
from scripts.healthy_references import rows_for
from .data import CROPS
from .experiments import Enhanced, folder, load, plateau
from .model import CropNet
from .train import setup


def resources(root, tag):
    with (root / (tag + ".csv")).open() as f:
        data = list(csv.DictReader(f))
    def column(key):
        return np.array([float(r[key]) for r in data])
    temp = column("package_c")
    seconds = column("seconds")
    hot = run = 0
    for value in temp:
        run = run+1 if value >= 90 else 0
        hot = max(hot, run)
    return dict(duration=float(seconds[-1]), peak_c=float(temp.max()),
                temp_p95=float(np.percentile(temp, 95)), max_hot_samples=hot,
                max_sample_gap_s=float(np.diff(seconds).max()),
                peak_rss=float(column("peak_rss_mib").max()),
                min_ram=float(column("available_mib").min()), min_disk=float(column("disk_gib").min()),
                pause_s=float(np.diff(seconds) @ column("paused")[:-1]))


def check(root, name):
    out = root / ("eval-" + name)
    run = folder(root, name)
    history = json.loads((run / "history.json").read_text())
    if name == "A":
        assert len(history) == 5
        base = CropNet()
    else:
        assert len(history) == 25 or plateau(history)
        assert not any(plateau(history[:i]) for i in range(1, len(history)))
        base = Enhanced(name, root / "large.pth" if name == "C" else True)
    frozen = base.backbone.state_dict()
    for i in range(1, len(history)+1):
        path = run / f"epoch{i:02}.pth"
        model = load(name, path)
        state = torch.load(path, map_location="cpu", weights_only=True)
        assert state["history"] == history[:i]
        assert all(torch.equal(v, frozen[k]) for k, v in model.backbone.state_dict().items())
        assert all(torch.isfinite(t).all() for t in model.head.state_dict().values())
        assert all(int(row["step"]) == 6771*i for row in state["optimizer"]["state"].values())
        assert not path.stat().st_mode & 0o222
    for metric in ("accuracy", "macro_f1"):
        winner = max(history, key=lambda r: r[metric])["epoch"]
        assert (run / f"best_{metric}.pth").samefile(run / f"epoch{winner:02}.pth")
    assert (run / "latest.pth").samefile(path)
    summary = json.loads((out / "summary.json").read_text())
    y, scores, disease = torch.load(out / "scores.pt", weights_only=True)
    hits = scores.argmax(1).numpy()
    n = len(CROPS)
    cm = np.bincount(n*y.numpy()+hits, minlength=n*n).reshape(n, n)
    with (out / "crop_matrix.csv").open() as f:
        header, *rows = csv.reader(f)
    assert header[1:] == list(CROPS) == [r[0] for r in rows]
    assert np.array_equal(cm, np.array([r[1:] for r in rows], dtype=int))
    f1 = 2 * cm.diagonal() / (cm.sum(1)+cm.sum(0))
    assert abs(f1.mean()-summary["all"]["macro_f1"]) < 1e-12
    assert int(cm.trace()) == round(summary["all"]["accuracy"]*len(y))
    expected, _, _, known, _, _ = torch.load(root.parent/"post20/validation.pt", weights_only=True)
    match = scores.argmax(1) == y
    assert torch.equal(disease[match].argmax(1), known[match].argmax(1))
    assert int((disease.argmax(1) == expected).sum()) == summary["predicted"]["correct"]
    assert summary["known"]["correct"] == 8655
    for key in ("train", "validation"):
        if name in ("A", "B"):
            verified = json.loads((root / "verified.json").read_text())
            assert checksum(folder(root, "A") / (key+".pt")) == verified[key]["sha256"]
    return dict(training=resources(root, name), inference=resources(root, "latency-"+name),
                epochs=len(history), best_accuracy=max(history, key=lambda r: r["accuracy"]),
                checkpoint=checksum(run/"best_macro_f1.pth"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    setup()
    fields = ["group", "sha256", "pixel_hash", "family", "near", "exact"]
    seen = {k: set() for k in fields}
    for row in rows_for("train"):
        for k in fields:
            seen[k].add(row[k])
    for row in rows_for("validation"):
        assert all(row[k] not in seen[k] for k in fields)
    results = {name: check(args.root, name) for name in "ABC"}
    results["pilot"] = resources(args.root, "pilot")
    print(results)
    with (args.root / "checks.json").open("x") as f:
        json.dump(results, f, indent=2)
