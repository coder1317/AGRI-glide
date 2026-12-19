"""Collect validation embeddings from preserved known-crop checkpoints."""
import argparse
from pathlib import Path

import cv2
import torch
from torch.utils.data import DataLoader

from data.known import KnownDataset, contract
from models.hybrid import HybridModel


def restore(path, spec):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if any(state[k] != v for k, v in spec.items()):
        raise ValueError("Incompatible v4 checkpoint")
    with torch.device("meta"):
        model = HybridModel(len(spec["label_map"]))
    model.load_state_dict(state["model_state_dict"], assign=True)
    if not all(torch.isfinite(t).all() for t in model.state_dict().values()):
        raise ValueError("Invalid weights")
    return model.eval()


@torch.inference_mode()
def collect(folder, epochs=(4, 5)):
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    spec = contract()
    val = KnownDataset("validation", spec)
    models = [restore(folder / f"epoch{i}.pth", spec) for i in epochs]
    batches = []
    for i, (x, f, y) in enumerate(DataLoader(val, batch_size=4, num_workers=2)):
        # Release worker shared-memory descriptors after each batch.
        row = [y.clone(), f.clone()]
        for m in models:
            v = m.cnn_branch(x)
            scores = m.heads(torch.cat([v, m.feat_branch(f)], 1))[0]
            if not torch.isfinite(scores).all():
                raise ValueError("Invalid logits")
            row.extend([v, scores])
        batches.append(row)
        if i % 100 == 0:
            print(i * 4, len(val), flush=True)
    torch.save(tuple(map(torch.cat, zip(*batches))), folder / "validation.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--epochs", nargs="+", type=int, default=[4, 5])
    args = parser.parse_args()
    collect(args.folder, args.epochs)
