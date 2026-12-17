"""Read original split files, verify local provenance and cache small comparison images."""
import csv
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from config import Config, IMAGE_SUFFIXES

CACHE = Path(".dataset-cache")
# From the original merge_datasets.py. Only credit a source on byte agreement.
SOURCES = {
    "NewAug": "New Plant Diseases Dataset(Augmented)/New Plant Diseases Dataset(Augmented)/train",
    "Mango": "mango_leaf_disease_dataset",
    "Rice": "rice leaf diseases dataset",
    "Cotton": "cotton_leaf_disease_dataset/cotton",
    "Wheat": "wheat_plant_diseases/extracted/data/train",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def files(root):
    for split in ("train", "val", "test"):
        for folder in sorted((root / split).iterdir()):
            if folder.is_dir():
                for path in sorted(folder.iterdir()):
                    if path.suffix.lower() in IMAGE_SUFFIXES:
                        yield path


def decode(path):
    data = path.read_bytes()
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    if img is None:
        raise ValueError(f"Cannot decode {path}")
    h,w = img.shape[:2]
    pixels = hashlib.sha256(f"{w}x{h}:BGR8:".encode())
    pixels.update(img)
    return data, img, pixels.hexdigest()


def inspect(path):
    root = path.parents[2]
    label = path.parent.name
    crop, disease = label.split("___", 1)
    source = crop if crop in SOURCES else "NewAug"
    original = Path(SOURCES[source]) / (label if source == "NewAug" else disease) / path.name
    data, img, pixels = decode(path)
    if not (root.parent / original).is_file() or (root.parent / original).read_bytes() != data:
        source, original = "unknown", ""
    thumb = cv2.resize(img, (48,48), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(thumb, cv2.COLOR_BGR2GRAY)
    edge = np.concatenate((gray[:3], gray[-3:], gray.T[:3], gray.T[-3:]))
    fmt = "JPEG" if data.startswith(b"\xff\xd8") else "PNG" if data.startswith(b"\x89PNG") else "other"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        fmt = "WebP"
    return dict(path=path.relative_to(root).as_posix(), label=label, crop=crop, source=source,
                original=str(original), sha256=digest(data), pixel_hash=pixels, format=fmt,
                shape=f"{img.shape[1]}x{img.shape[0]}", border_mean=round(edge.mean(),2),
                border_std=round(edge.std(),2)), gray


def scan(root, cache):
    cv2.setNumThreads(1)
    paths = list(files(root))
    cache.mkdir(exist_ok=True, parents=True)
    thumbs = np.lib.format.open_memmap(cache/"thumbs.npy", mode="w+", dtype="u1", shape=(len(paths),48,48))
    with (cache/"scan.tmp").open("w", newline="") as f, ThreadPoolExecutor(3) as pool:
        for start in range(0,len(paths),512):
            for i,(row, gray) in enumerate(pool.map(inspect, paths[start:start+512]),start):
                if i == 0:
                    writer = csv.DictWriter(f, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                thumbs[i] = gray
            if start % 8192 == 0:
                print(start, len(paths), flush=True)
    thumbs.flush()
    (cache/"scan.tmp").replace(cache/"scan.csv")


if __name__ == "__main__":
    scan(Path(Config.DATA_DIR), CACHE)
