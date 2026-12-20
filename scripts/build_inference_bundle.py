"""Assemble an offline asset overlay in a new directory outside the checkout."""
import argparse
import json
from pathlib import Path
from shutil import copyfile

import torch

from cropnet.data import CROPS, MEAN, STD
from data.manifest import checksum
from inference.automatic import AGRI_SHA, CROP_SHA, RUNS, verified
from models.deviation import known_labels


def build(destination):
    root = RUNS.parents[1]
    if destination.resolve().is_relative_to(root):
        raise ValueError("Choose a directory outside the source tree")
    agri = verified(RUNS / "post20/epoch18.pth", AGRI_SHA)
    crop = verified(RUNS / "cropnet-comparison/C/epoch12.pth", CROP_SHA)
    state = torch.load(agri, weights_only=True, map_location="cpu")
    refs = root / "config/healthy-v4.json"
    labels = root / "artifacts/models/label_map.json"
    if (state["references"] != json.loads(refs.read_text())
            or state["label_map"] != known_labels(json.loads(labels.read_text()))):
        raise ValueError("Reference or label mismatch")
    destination.mkdir(mode=0o700, parents=True, exist_ok=False)
    for source in (agri, crop, refs, labels):
        target = destination / source.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        copyfile(source, target)
        verified(target, checksum(source))
    # Expose the embedded runtime contract for independent deployment checks.
    contract = dict(agrinet=dict(labels=state["label_map"], normalization=state["normalization"],
                                resize=[256, 256], center_crop=224),
                    cropnet=dict(labels=CROPS, mean=MEAN.tolist(), std=STD.tolist(),
                                 resize_short_edge=232, center_crop=224))
    (destination / "preprocessing.json").write_text(json.dumps(contract, indent=2) + "\n")
    entries = [f"{checksum(p)}  {p.relative_to(destination)}\n"
               for p in sorted(destination.rglob("*")) if p.is_file()]
    (destination / "SHA256SUMS").write_text("".join(entries))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    build(parser.parse_args().destination)
