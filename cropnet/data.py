"""Development-only views of the pinned v1 split and v4 crop vocabulary."""
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from config import Config
from data.known import contract
from data.manifest import checksum
from models.deviation import KnownCropEngine, MISSING_CROPS
from scripts.healthy_references import V1, rows_for
from scripts.scan_images import digest

METADATA_SHA = "5e3d7eb98f373c04514016075c0435b390e8183dad6f35686699fb10732c77ad"
CROPS = ("Apple", "Blueberry", "Cherry_(including_sour)", "Corn_(maize)", "Cotton",
         "Grape", "Mango", "Peach", "Pepper,_bell", "Potato", "Raspberry", "Soybean",
         "Strawberry", "Tomato", "Wheat")
MEAN = np.array([.485, .456, .406], dtype=np.float32)
STD = np.array([.229, .224, .225], dtype=np.float32)


def verify_contract():
    if checksum(V1 / "metadata.json") != METADATA_SHA:
        raise ValueError("Unexpected v1 split")
    spec = contract()
    engine = KnownCropEngine(spec["references"])
    if set(CROPS) != set(spec["references"]["crops"]) or any(
            engine.key(c) != c.lower() for c in CROPS):
        raise ValueError("AGRINet crop contract changed")
    return spec


def transform(rgb):
    if (not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or not rgb.size
            or rgb.ndim != 3 or rgb.shape[2] != 3):
        raise ValueError("Expected a nonempty uint8 RGB image")
    h, w = rgb.shape[:2]
    if max(h, w) > 32 * min(h, w):
        raise ValueError("Provide a single leaf with a less extreme aspect ratio")
    scale = 176 / min(h, w)
    resized = cv2.resize(rgb, (round(w * scale), round(h * scale)),
                         interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    y, x = ((n - 160) // 2 for n in resized.shape[:2])
    view = resized[y:y + 160, x:x + 160].astype(np.float32) / 255
    return torch.from_numpy(((view - MEAN) / STD).transpose(2, 0, 1).copy())


class Leaves(Dataset):
    def __init__(self, split, limit=None):
        if split not in ("train", "validation"):
            raise ValueError("Only train and validation are available")
        labels = verify_contract()["label_map"]
        self.split = split
        self.rows = []
        for r in rows_for(split):
            crop = r["crop"]
            if crop != r["label"].partition("___")[0]:
                raise ValueError("Inconsistent crop assignment")
            if crop.lower() in MISSING_CROPS:
                continue
            if r["label"] not in labels:
                raise ValueError("Unsupported label")
            self.rows.append((r["path"], r["sha256"], CROPS.index(crop)))
        if limit is not None:
            indices = np.random.default_rng(42).choice(len(self.rows), limit, replace=False)
            self.rows = [self.rows[i] for i in indices]
        self.identity = digest(json.dumps(self.rows).encode())

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        name, expected, target = self.rows[index]
        data = (Path(Config.DATA_DIR) / name).read_bytes()
        if digest(data) != expected:
            raise ValueError(f"Changed image {name}")
        bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Undecodable image {name}")
        return transform(bgr[:, :, ::-1]), target
