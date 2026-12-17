"""Independently re-read every split file. Derive RGB moments from train only."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from config import Config
from data.manifest import ALL, check_rows, read_rows, validate
from data.transforms import crop_rgb
from scripts.scan_images import decode, digest, files


def inspect(root,row):
    data, img, pixels = decode(root / row["path"])
    if digest(data) != row["sha256"] or pixels != row["pixel_hash"]:
        raise ValueError(f"Content changed {row['path']}")
    if row["split"] == "train":
        rgb = crop_rgb(img)[:,:,::-1]
        mean,std = cv2.meanStdDev(rgb)
        return np.stack([mean.ravel(), (mean**2+std**2).ravel()])
    return None


def verify_content(directory,root,labels):
    cv2.setNumThreads(1)
    rows = [row for part in ALL for row in read_rows(directory,part)]
    seen = check_rows(rows,labels,root)
    if seen != {p.relative_to(root).as_posix() for p in files(root)}:
        raise ValueError("Incomplete manifest inventory")
    moments = np.zeros((2,3))
    count = 0
    with ThreadPoolExecutor(3) as pool:
        for start in range(0,len(rows),512):
            for value in pool.map(lambda r:inspect(root,r),rows[start:start+512]):
                if value is not None:
                    moments += value
                    count += 1
    mean,second = moments/count
    norm = dict(fit_split="train", train_sha256=digest((directory/"train.csv").read_bytes()),
                count=count,mean=(mean/255).tolist(),std=(np.sqrt(second-mean**2)/255).tolist())
    return norm


def check(directory,fit=False):
    root = Path(Config.DATA_DIR)
    labels = json.loads(Path(Config.LABEL_MAP).read_text())
    path = directory/"metadata.json"
    meta = json.loads(path.read_text())
    mapping = root/"label_map.json"
    if mapping.exists() and json.loads(mapping.read_text()) not in (
            labels, {str(v):k for k,v in labels.items()}):
        raise ValueError("Original label map mismatch")
    if fit and "normalization" in meta:
        raise ValueError("Use a new version to refit normalization")
    for name,expected in meta["checksums"].items():
        if digest((directory/name).read_bytes()) != expected:
            raise ValueError(f"Changed file {name}")
    norm = verify_content(directory,root,labels)
    if fit:
        meta.update(labels=labels, normalization=norm)
        path.write_text(json.dumps(meta,indent=2,sort_keys=True)+"\n")
    if validate(directory,root,labels) != norm:
        raise ValueError("Training statistics do not match")
    print("Verified all original paths, hashes, groups and RGB statistics",norm)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory",type=Path)
    parser.add_argument("--fit",action="store_true")
    args = parser.parse_args()
    check(args.directory,args.fit)
