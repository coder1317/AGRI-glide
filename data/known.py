"""Operator-known crop experiment. v1 crop metadata simulates a correct selection."""
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from config import Config
from data.manifest import checksum, validate_norm
from data.transforms import normalize, paired_crop
from models.deviation import KnownCropEngine, MISSING_CROPS, known_labels
from scripts.healthy_references import REFERENCES, V1, rows_for
from scripts.scan_images import digest


def contract():
    refs = json.loads(REFERENCES.read_text())
    meta = json.loads((V1/"metadata.json").read_text())
    if refs["train_sha256"] != checksum(V1/"train.csv") or refs["train_sha256"] != meta["normalization"]["train_sha256"]:
        raise ValueError("Training manifest does not match reference data")
    validate_norm(meta["normalization"])
    if meta["labels"] != json.loads(Path(Config.LABEL_MAP).read_text()):
        raise ValueError("Class mapping mismatch")
    labels = known_labels(meta["labels"])
    if {k.partition("___")[0] for k in labels} != set(refs["crops"]):
        raise ValueError("Incomplete crop references")
    return dict(features=refs["version"], references=refs, normalization=meta["normalization"],
                label_map=labels,tasks=["disease"])


class KnownDataset(Dataset):
    def __init__(self, split, spec, augment=True, cache=None):
        self.epoch = 0
        self.training = split == "train" and augment
        self.norm = spec["normalization"]
        self.engine = KnownCropEngine(spec["references"])
        self.labels = spec["label_map"]
        self.samples = [(r["path"],r["sha256"],r["crop"],r["label"])
                        for r in rows_for(split) if r["crop"].lower() not in MISSING_CROPS]
        if {s[3] for s in self.samples} != set(self.labels):
            raise ValueError("Eligible class mismatch")
        self.cache = cache
        if cache is not None and self.training:
            raise ValueError("Only deterministic views can use this cache")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        name, expected, crop, label = self.samples[idx]
        data = (Path(Config.DATA_DIR)/name).read_bytes()
        if digest(data) != expected:
            raise ValueError(f"Changed image {name}")
        bgr = cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Cannot decode {name}")
        rgb = paired_crop(bgr[:,:,::-1], False)
        if self.training:
            # Deterministic per image and epoch regardless of worker scheduling.
            rng = np.random.default_rng([42,self.epoch,idx])
            if rng.random() < .5:
                rgb = rgb[:,::-1]
            if rng.random() < .2:
                rgb = rgb[::-1]
            rgb = np.ascontiguousarray(rgb)
        if self.cache is None:
            vector = self.engine.features(rgb,crop)
        else:
            if idx not in self.cache:
                self.cache[idx] = self.engine.features(rgb,crop)
            vector = self.cache[idx]
        return normalize(rgb,self.norm), torch.from_numpy(vector), self.labels[label]
