"""Pinned offline laptop deployment. Keep standalone checkpoint loaders reusable."""
from pathlib import Path

import cv2
import torch

from cropnet.data import CROPS
from cropnet.experiments import VERSIONS, load
from data.manifest import checksum
from inference.pipeline import InferencePipeline
from models.deviation import KNOWN_VERSION

RUNS = Path(__file__).resolve().parents[1] / "artifacts/runs"
CROP_SHA = "432c4ea8bd78107c16f57ed0862d71c384987736283e6836c8df789eecfcd2e5"
AGRI_SHA = "2b62a5211fbe277de2aef025a25edd262e813b3b77224c1066e603382cc754d2"


def verified(path, expected):
    if checksum(path) != expected:
        raise ValueError(f"Checkpoint digest mismatch for {path.name}")
    return path


def load_pipeline():
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    pipeline = InferencePipeline(verified(RUNS / "post20/epoch18.pth", AGRI_SHA), device="cpu")
    if not pipeline.loaded:
        raise RuntimeError(pipeline.load_error)
    if (pipeline.version != KNOWN_VERSION or pipeline.epoch != 18 or len(pipeline.label_map) != 56
            or set(pipeline.engine.centers) != {c.lower() for c in CROPS}):
        raise ValueError("Unexpected AGRINet checkpoint or crop vocabulary")
    pipeline.crop_model = load("C", verified(RUNS / "cropnet-comparison/C/epoch12.pth", CROP_SHA))
    pipeline.versions = {
        "cropnet": dict(variant="C", version=VERSIONS["C"], epoch=12, sha256=CROP_SHA, crops=CROPS),
        "agrinet": dict(version=pipeline.version, epoch=pipeline.epoch, sha256=AGRI_SHA, classes=56),
    }
    return pipeline
