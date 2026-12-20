"""Frozen MobileNetV3-Small feature extractor and a linear crop head."""
from pathlib import Path

import torch
from torch import nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from data.manifest import checksum
from .data import CROPS, transform

VERSION = "cropnet-v1-imagenet-176-center160"
WEIGHTS_SHA = "047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f"


class CropNet(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        base = mobilenet_v3_small(weights=None)
        if pretrained:
            weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1
            state = weights.get_state_dict(progress=True, check_hash=True, weights_only=True)
            path = Path(torch.hub.get_dir()) / "checkpoints" / weights.url.split("/")[-1]
            if checksum(path) != WEIGHTS_SHA:
                raise ValueError("Unexpected ImageNet weight digest")
            base.load_state_dict(state)
        dim = base.classifier[0].in_features
        self.backbone = nn.Sequential(base.features, base.avgpool, nn.Flatten(1))
        self.backbone.requires_grad_(False).eval()
        self.head = nn.Linear(dim, len(CROPS))

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, image):
        return self.head(self.backbone(image))

    @classmethod
    def load(cls, path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        if (state["version"] != VERSION or state["crops"] != CROPS or state["smoke"]):
            raise ValueError("Requires a production CropNet checkpoint")
        model = cls(pretrained=False)
        model.load_state_dict(state["model"])
        return model.eval()

    @torch.inference_mode()
    def predict(self, rgb):
        if self.training:
            raise ValueError("Use eval mode")
        logits = self(transform(rgb).unsqueeze(0))[0]
        if not torch.isfinite(logits).all():
            raise ValueError("Nonfinite crop scores")
        scores = logits.softmax(0)
        return {"crop": CROPS[int(scores.argmax())], "scores": dict(zip(CROPS, scores.tolist()))}
