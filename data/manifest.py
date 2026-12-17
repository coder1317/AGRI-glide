"""Strict v1 manifest checks. The test split is read only for integrity."""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

PARTS = ("train","validation","test")
ALL = (*PARTS,"quarantine","redundant")


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_rows(directory, split):
    if split not in ALL:
        raise ValueError(f"Invalid partition {split}")
    with (Path(directory)/f"{split}.csv").open(newline="") as f:
        yield from csv.DictReader(f)


def check_rows(rows, labels, root):
    if not labels or sorted(labels.values()) != list(range(len(labels))):
        raise ValueError("Invalid class indices")
    seen, active = set(), set()
    groups = {}
    assignments = {}
    redundant = []
    coverage = defaultdict(set)
    for r in rows:
        name, label, split = r["path"],r["label"],r["split"]
        p = Path(name)
        if (len(p.parts) != 3 or p.parts[0] not in ("train","val","test") or
                p.parts[1] != label or name != p.as_posix() or label not in labels or
                r["crop"] != label.split("___")[0] or split not in ALL):
            raise ValueError(f"Invalid path or mapping {name}")
        if name in seen or not (root / p).is_file():
            raise ValueError(f"Repeated or missing path {name}")
        seen.add(name)
        for field in ("sha256","pixel_hash","exact","family","near","group"):
            token = r[field]
            if not token or groups.setdefault((field,token),r["group"]) != r["group"]:
                raise ValueError(f"Broken {field} group at {name}")
        if split in PARTS:
            coverage[split,label].add(r["group"])
            for field in ("sha256","pixel_hash","exact"):
                key = field,r[field]
                if key in active:
                    raise ValueError(f"Duplicate {field} in active data {name}")
                active.add(key)
        if split == "redundant":
            redundant.append((r["exact"], r["group"], label))
        else:
            entry = None if split == "quarantine" else (label,split)
            if assignments.setdefault(r["group"],entry) != entry:
                raise ValueError(f"Conflict or group overlap {name}")
    for exact,gid,label in redundant:
        if (("exact",exact) not in active or not assignments.get(gid)
                or assignments[gid][0] != label):
            raise ValueError("Redundant row lacks an active copy with the same label")
    for label in labels:
        for split in PARTS:
            if len(coverage[split,label]) < 2:
                raise ValueError(f"Insufficient groups for {label} in {split}")
    return seen


def validate(directory, root, labels):
    directory, root = Path(directory),Path(root)
    meta = json.loads((directory/"metadata.json").read_text())
    if meta["version"] != "v1" or meta["labels"] != labels:
        raise ValueError("Incompatible dataset metadata")
    for split in ALL:
        name = split+".csv"
        if checksum(directory/name) != meta["checksums"][name]:
            raise ValueError(f"Modified manifest {name}")

    def checked():
        for split in ALL:
            for row in read_rows(directory,split):
                if row["split"] != split:
                    raise ValueError("Wrong partition")
                yield row

    check_rows(checked(),labels,root)
    norm = meta["normalization"]
    if norm["fit_split"] != "train" or norm["train_sha256"] != meta["checksums"]["train.csv"]:
        raise ValueError("Normalization must be fitted on this training manifest")
    validate_norm(norm)
    return norm


def validate_norm(norm):
    for key in ("mean","std"):
        v = np.asarray(norm[key])
        if v.shape != (3,) or not np.isfinite(v).all() or (v <= 0).any() or (v > 1).any():
            raise ValueError(f"Invalid RGB {key}")
