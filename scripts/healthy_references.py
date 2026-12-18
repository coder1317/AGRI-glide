"""Fit only the healthy rows of the frozen v1 training manifest."""
import json
from datetime import date
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from config import Config
from data.manifest import checksum, read_rows
from data.transforms import crop_rgb
from models.deviation import extract_26_params
from scripts.scan_images import decode, digest

V1 = Path(Config.ROOT)/"dataset_manifests/v1"
REFERENCES = Path(Config.ROOT)/"config/healthy-v4.json"


def rows_for(split):
    if split not in ("train", "validation"):
        raise ValueError("Only development splits permitted")
    meta = json.loads((V1/"metadata.json").read_text())
    name = split+".csv"
    if checksum(V1/name) != meta["checksums"][name]:
        raise ValueError("Manifest checksum mismatch")
    for r in read_rows(V1,split):
        if r["split"] != split:
            raise ValueError("Partition mismatch")
        yield r


def healthy_rows():
    return [r for r in rows_for("train") if r["label"].partition("___")[2].lower()=="healthy"]


def extract(r):
    cv2.setNumThreads(1)
    data, bgr, _ = decode(Path(Config.DATA_DIR)/r["path"])
    if digest(data) != r["sha256"]:
        raise ValueError(f"Changed file {r['path']}")
    return extract_26_params(crop_rgb(bgr[:,:,::-1]))


def collect():
    rows = healthy_rows()
    print(len(rows),"healthy training files",flush=True)
    with ProcessPoolExecutor(3) as pool:
        raw = []
        for i,x in enumerate(pool.map(extract,rows,chunksize=32)):
            raw.append(x)
            if i%1000==0:
                print(i,flush=True)
    return rows, np.stack(raw)


def build(rows, raw, output):
    from models.deviation import fit_reference, KNOWN_VERSION, PARAM_NAMES
    if rows != healthy_rows() or len(rows) != len(raw):
        raise ValueError("Healthy training inventory mismatch")
    pools = defaultdict(list)
    for r,x in zip(rows,raw):
        pools[r["crop"]].append(x)
    refs = dict(version=KNOWN_VERSION, split="train", manifest="v1",
                train_sha256=checksum(V1/"train.csv"), names=PARAM_NAMES,
                created=date.today().isoformat(), missing_policy="reject",
                method="unaugmented paired RGB; population std; unscaled MAD",
                sources=sorted({r["source"] for r in rows}),
                crops={k:fit_reference(np.stack(v)) for k,v in sorted(pools.items())})
    with output.open("x") as f:
        json.dump(refs, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(*collect(), args.output)
