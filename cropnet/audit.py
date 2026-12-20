"""Structural audit only. No image decoding, feature fitting or test scoring."""
import json
from collections import Counter, defaultdict
from pathlib import Path

from config import Config
from data.manifest import PARTS, read_rows, validate
from scripts.healthy_references import V1
from .data import CROPS, verify_contract


def audit():
    spec = verify_contract()
    validate(V1, Path(Config.DATA_DIR), json.loads(Path(Config.LABEL_MAP).read_text()))
    counts = defaultdict(Counter)
    groups = defaultdict(set)
    for part in PARTS:
        for row in read_rows(V1, part):
            crop = row["crop"]
            if (crop in CROPS) != (row["label"] in spec["label_map"]):
                raise ValueError("Unexpected v4 mapping")
            counts[crop][part] += 1
            if row["label"].partition("___")[2].lower() == "healthy":
                counts[crop][part + "_healthy"] += 1
            groups[part, crop].add(row["group"])
    print("Crop | train H/D | validation H/D | reserved H/D | active | groups")
    for crop in sorted(counts):
        row = counts[crop]
        cells = []
        for part in PARTS:
            h = row[part + "_healthy"]
            cells.append(f"{h}/{row[part]-h}")
        print(crop, *cells, sum(row[p] for p in PARTS),
              sum(len(groups[p, crop]) for p in PARTS), sep=" | ")


if __name__ == "__main__":
    audit()
