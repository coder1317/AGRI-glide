"""CPU frozen-feature training. Full runs require --start or --resume."""
import argparse
import json
import os
import random
import resource
import tempfile
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
import torchvision
from torch.utils.data import DataLoader

from config import Config
from data.manifest import checksum
from .data import CROPS, METADATA_SHA, Leaves
from .model import VERSION, WEIGHTS_SHA, CropNet

SEED = 42
BATCH = 8
EPOCHS = 5
PLAN = dict(version=VERSION, crops=list(CROPS), weights=WEIGHTS_SHA, metadata=METADATA_SHA,
            torch=str(torch.__version__), torchvision=torchvision.__version__, cv2=cv2.__version__,
            seed=SEED, batch=BATCH, threads=4, epochs=EPOCHS, lr=.001, weight_decay=.01)


def setup():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)


def atomic_save(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


@torch.no_grad()
def cache(folder, leaves, model):
    if leaves.split not in ("train", "validation"):
        raise ValueError("No test caching during development")
    path = folder / (leaves.split + ".pt")
    key = dict(plan=PLAN, split=leaves.split, rows=leaves.identity)
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["key"] != key:
            raise ValueError("Wrong partition or stale cache")
        features, y = saved["features"], saved["targets"]
    else:
        features = torch.empty(len(leaves), model.head.in_features)
        y = torch.empty(len(leaves), dtype=torch.long)
        for i, (images, labels) in enumerate(DataLoader(leaves, batch_size=BATCH, num_workers=0)):
            start = i * BATCH
            features[start:start + len(labels)] = model.backbone(images)
            y[start:start + len(labels)] = labels
            if i and i % 250 == 0:
                print(leaves.split, start, "/", len(leaves), flush=True)
    if (features.shape != (len(leaves), model.head.in_features) or features.dtype != torch.float32
            or not torch.isfinite(features).all() or y.dtype != torch.long
            or not torch.equal(y, torch.tensor([r[2] for r in leaves.rows]))):
        raise ValueError("Invalid cached features or labels")
    if not path.exists():
        atomic_save(path, dict(key=key, features=features, targets=y))
    return features, y


def train_epoch(model, opt, train, epoch):
    model.train()
    x, y = train
    order = torch.randperm(len(y), generator=torch.Generator().manual_seed(SEED + epoch))
    total = 0.
    for idx in order.split(BATCH):
        opt.zero_grad(set_to_none=True)
        loss = torch.nn.functional.cross_entropy(model.head(x[idx]), y[idx])
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite loss")
        loss.backward()
        opt.step()
        total += loss.item() * len(idx)
    return total / len(y)


@torch.no_grad()
def evaluate(model, val):
    model.eval()
    x, y = val
    logits = model.head(x)
    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite logits")
    n = len(CROPS)
    cm = torch.bincount(y * n + logits.argmax(1), minlength=n*n).view(n, n)
    hits = cm.diag().double()
    return dict(accuracy=float(hits.sum()/len(y)),
                macro_f1=float((2*hits/(cm.sum(0)+cm.sum(1)).clamp_min(1)).mean()),
                recall=(hits/cm.sum(1).clamp_min(1)).tolist())


def save_epoch(folder, model, opt, history, smoke):
    path = folder / f"epoch{len(history):02}.pth"
    if path.exists():
        raise FileExistsError(path)
    atomic_save(path, dict(version=VERSION, crops=CROPS, smoke=smoke, plan=PLAN,
                           model=model.state_dict(), optimizer=opt.state_dict(),
                           history=history, rng=torch.get_rng_state()))
    path.chmod(0o444)


def sync_aliases(folder, history):
    # Completed epochs are authoritative even if interrupted during alias updates.
    winners = {f"best_{k}": max(history, key=lambda row: row[k])["epoch"]
               for k in ("macro_f1", "accuracy")}
    for name, epoch in dict(winners, latest=len(history)).items():
        alias = folder / (name + ".pth")
        source = folder / f"epoch{epoch:02}.pth"
        if alias.exists() and alias.samefile(source):
            continue
        tmp = folder / (name + ".link")
        tmp.unlink(missing_ok=True)
        tmp.hardlink_to(source)
        os.replace(tmp, alias)
    (folder / "history.json").write_text(json.dumps(history, indent=2))


def restore(folder, model, opt, smoke):
    paths = sorted(folder.glob("epoch??.pth"))
    if not paths:
        return []
    if paths != [folder / f"epoch{i+1:02}.pth" for i in range(len(paths))]:
        raise ValueError("Incomplete epoch sequence")
    state = torch.load(paths[-1], map_location="cpu", weights_only=True)
    history = state["history"]
    if state["plan"] != PLAN or state["smoke"] != smoke or len(history) != len(paths):
        raise ValueError("Incompatible resume state")
    model.load_state_dict(state["model"])
    opt.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["rng"])
    sync_aliases(folder, history)
    return history


def run(folder, smoke=False, resume=False):
    setup()
    start = perf_counter()
    config = folder / "plan.json"
    plan = dict(PLAN, smoke=smoke)
    if resume:
        if json.loads(config.read_text()) != plan:
            raise ValueError("Cannot change plan or resume a smoke run as production")
    else:
        with config.open("x") as stream:
            json.dump(plan, stream, indent=2)
    model = CropNet()
    opt = torch.optim.AdamW(model.head.parameters(), lr=PLAN["lr"], weight_decay=PLAN["weight_decay"])
    history = restore(folder, model, opt, smoke) if resume else []
    target = 2 if smoke else EPOCHS
    if len(history) >= target:
        return
    frozen = {k: t.clone() for k, t in model.backbone.state_dict().items()}
    before = model.head.weight.detach().clone()
    train = Leaves("train", 512 if smoke else None)
    val = Leaves("validation", 128 if smoke else None)
    prepared = perf_counter()
    training = cache(folder, train, model)
    cached = perf_counter()
    validation = cache(folder, val, model)
    ready = perf_counter()
    for epoch in range(len(history)+1, target+1):
        loss = train_epoch(model, opt, training, epoch)
        row = dict(epoch=epoch, loss=loss, **evaluate(model, validation))
        history.append(row)
        if any(not torch.equal(t, frozen[k]) for k, t in model.backbone.state_dict().items()):
            raise RuntimeError("Backbone changed")
        save_epoch(folder, model, opt, history, smoke)
        sync_aliases(folder, history)
        print(row, flush=True)
    if smoke:
        end = perf_counter()
        metrics = dict(setup_s=prepared-start, train_cache_s=cached-prepared,
                       validation_cache_s=ready-cached, head_s=end-ready, total_s=end-start,
                       rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                       cache_bytes=sum(p.stat().st_size for p in folder.glob("*.pt")),
                       epoch_bytes=(folder/"epoch01.pth").stat().st_size,
                       head_delta=float((before-model.head.weight.detach()).norm()),
                       train_cache_sha=checksum(folder/"train.pt"))
        (folder/"benchmark.json").write_text(json.dumps(metrics, indent=2))
        print(metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--start", action="store_true")
    action.add_argument("--resume", type=Path)
    action.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    root = Path(Config.OUTPUT_DIR) / "runs"
    root.mkdir(exist_ok=True, parents=True)
    prefix = "cropnet-smoke-" if args.smoke else "cropnet-v1-"
    folder = args.resume or Path(tempfile.mkdtemp(prefix=prefix, dir=root))
    if folder.resolve().parent != root.resolve() or not folder.name.startswith(prefix):
        parser.error("Use a CropNet production run under artifacts/runs")
    print(folder, flush=True)
    run(folder, smoke=args.smoke, resume=args.resume is not None)


if __name__ == "__main__":
    main()
