"""Sequential frozen-backbone comparisons on CropNet development partitions."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models import mobilenet_v3_large

from config import Config
from data.manifest import checksum
from scripts.scan_images import digest
from .data import CROPS, MEAN, STD, Leaves, transform
from .model import CropNet, VERSION
from .train import (BATCH, PLAN, SEED, atomic_save, cache, evaluate, setup,
                    sync_aliases, train_epoch)

LARGE_SHA = "5c1a416349c4cf298f2a6a5e2600ed0ee55e604713578f5e74e6bc8bcaef7997"
VERSIONS = dict(A=VERSION, B="small160-mlp-v1", C="large224-mlp-v1")


def folder(root, name):
    if name == "A":
        return Path((root / "A.log").read_text().splitlines()[0])
    return root / name


def large_transform(rgb):
    if (not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or not rgb.size
            or rgb.ndim != 3 or rgb.shape[2] != 3):
        raise ValueError("Expected a nonempty uint8 RGB image")
    h, w = rgb.shape[:2]
    if max(h, w) > 32 * min(h, w):
        raise ValueError("Extreme aspect ratio")
    scale = 232 / min(h, w)
    resized = cv2.resize(rgb, (round(w*scale), round(h*scale)), interpolation=cv2.INTER_LINEAR)
    y, x = ((n-224)//2 for n in resized.shape[:2])
    view = resized[y:y+224, x:x+224].astype(np.float32) / 255
    return torch.from_numpy(((view - MEAN) / STD).transpose(2, 0, 1).copy())


def read_rgb(row):
    name, expected, _ = row
    data = (Path(Config.DATA_DIR) / name).read_bytes()
    if digest(data) != expected:
        raise ValueError("Changed image " + name)
    bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Undecodable image " + name)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


class LargeLeaves(Leaves):
    def __getitem__(self, index):
        row = self.rows[index]
        return large_transform(read_rgb(row)), row[2]


class Enhanced(nn.Module):
    def __init__(self, name, weights=None):
        super().__init__()
        self.name = name
        if name == "B":
            self.backbone = CropNet(pretrained=weights is not None).backbone
            dim = 576
        elif name == "C":
            net = mobilenet_v3_large(weights=None)
            if weights is not None:
                if checksum(weights) != LARGE_SHA:
                    raise ValueError("Wrong ImageNet weights")
                net.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"))
            self.backbone = nn.Sequential(net.features, net.avgpool, nn.Flatten(1))
            self.backbone.to(memory_format=torch.channels_last)
            dim = 960
        else:
            raise ValueError(name)
        self.backbone.requires_grad_(False).eval()
        torch.manual_seed(SEED)
        self.head = nn.Sequential(nn.Linear(dim, 256), nn.ReLU(), nn.Dropout(.3),
                                  nn.Linear(256, 128), nn.ReLU(), nn.Dropout(.3),
                                  nn.Linear(128, len(CROPS)))

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, x):
        return self.head(self.backbone(x))

    @torch.inference_mode()
    def predict(self, rgb):
        if self.training:
            raise ValueError("Use eval mode")
        x = (large_transform if self.name == "C" else transform)(rgb)
        logits = self(x[None])[0]
        if not torch.isfinite(logits).all():
            raise ValueError("Invalid output")
        scores = logits.softmax(0)
        return dict(crop=CROPS[int(scores.argmax())], scores=dict(zip(CROPS, scores.tolist())))


def load(name, path):
    if name == "A":
        return CropNet.load(path)
    state = torch.load(path, weights_only=True, map_location="cpu")
    if state["version"] != VERSIONS[name] or state["crops"] != CROPS or state["smoke"]:
        raise ValueError("Incompatible checkpoint")
    model = Enhanced(name)
    model.load_state_dict(state["model"])
    return model.eval()


@torch.no_grad()
def verify(data, pair, model):
    x, y = pair
    if len(data) != len(x) or not torch.equal(y, torch.tensor([r[2] for r in data.rows])):
        raise ValueError("Misaligned labels")
    if not torch.isfinite(x).all():
        raise ValueError("Nonfinite cache")
    # Spread checks across all classes represented and the tail batch.
    indices = [int((y == i).nonzero()[0]) for i in y.unique()] + [len(data)-1]
    fresh = model.backbone(torch.stack([data[i][0] for i in indices]))
    torch.testing.assert_close(fresh, x[indices], rtol=1e-4, atol=2e-5)
    return float((fresh - x[indices]).abs().max())


@torch.no_grad()
def extract(data, model):
    chunks = []
    for i, (x, y) in enumerate(DataLoader(data, batch_size=BATCH, num_workers=0)):
        chunks.append((model.backbone(x.contiguous(memory_format=torch.channels_last)), y))
        if i and i % 250 == 0:
            print(data.split, i * BATCH, "/", len(data))
    return tuple(torch.cat(parts) for parts in zip(*chunks))


def check_small(root):
    source = folder(root, "A")
    history = json.loads((source / "history.json").read_text())
    if len(history) != 5:
        raise ValueError("Incomplete experiment A")
    model = CropNet().eval()
    chosen = CropNet.load(source / "best_macro_f1.pth")
    results = {}
    for p in source.glob("epoch??.pth"):
        current = CropNet.load(p)
        if any(not torch.equal(t, current.backbone.state_dict()[k])
               for k, t in model.backbone.state_dict().items()):
            raise ValueError("Small backbone changed")
    for split in ("train", "validation"):
        path = source / (split + ".pt")
        if not path.is_file():
            raise ValueError("Missing A cache")
        data = Leaves(split)
        pair = cache(source, data, model)
        results[split] = dict(sha256=checksum(path), max_error=verify(data, pair, model),
                              rows=data.identity, count=len(data))
        if split == "validation":
            assert evaluate(chosen, pair)["macro_f1"] == max(r["macro_f1"] for r in history)
    with (root / "verified.json").open("x") as stream:
        json.dump(results, stream, indent=2)
    print(results)


def benchmark(root):
    model = Enhanced("C", root / "large.pth").eval()
    data = LargeLeaves("train", 512)
    start = perf_counter()
    pair = extract(data, model)
    seconds = perf_counter() - start
    info = dict(n=len(data), seconds=seconds, images_per_second=len(data)/seconds,
                max_error=verify(data, pair, model), estimated_s=65782*seconds/len(data))
    with (root / "pilot.json").open("x") as f:
        json.dump(info, f, indent=2)
    print(info)


def plateau(history):
    winner = max(history, key=lambda row: row["macro_f1"])
    return len(history) - winner["epoch"] >= 5


def run(root, name):
    start = perf_counter()
    out = folder(root, name)
    verified = json.loads((root / "verified.json").read_text())
    if name == "C" and not (root / "pilot.json").is_file():
        raise ValueError("Benchmark C first")
    out.mkdir()
    model = Enhanced(name, root / "large.pth" if name == "C" else True)
    plan = dict(PLAN, version=VERSIONS[name], epochs=25, patience=5, dropout=.3,
                weights=LARGE_SHA if name == "C" else PLAN["weights"])
    frozen = {k: v.clone() for k, v in model.backbone.state_dict().items()}
    pairs = {}
    for split in ("train", "validation"):
        data = (LargeLeaves if name == "C" else Leaves)(split)
        if data.identity != verified[split]["rows"]:
            raise ValueError("Different data")
        if name == "B":
            source = folder(root, "A")
            if checksum(source / (split + ".pt")) != verified[split]["sha256"]:
                raise ValueError("Changed A cache")
            saved = torch.load(source / (split + ".pt"), weights_only=True, map_location="cpu")
            if saved["key"] != dict(plan=PLAN, split=split, rows=data.identity):
                raise ValueError("Unexpected Small cache contract")
            pair = saved["features"], saved["targets"]
        else:
            pair = extract(data, model)
            path = out / (split + ".pt")
            atomic_save(path, dict(rows=data.identity, split=split, plan=plan,
                                   features=pair[0], targets=pair[1]))
            path.chmod(0o444)
            saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            if not torch.equal(saved["features"], pair[0]) or not torch.equal(saved["targets"], pair[1]):
                raise ValueError("Cache serialization mismatch")
            del saved
        print("verified", split, "max error", verify(data, pair, model))
        pairs[split] = pair
    ready = perf_counter()
    opt = torch.optim.AdamW(model.head.parameters(), lr=plan["lr"], weight_decay=plan["weight_decay"])
    history = []
    torch.manual_seed(SEED)
    for epoch in range(1, 26):
        loss = train_epoch(model, opt, pairs["train"], epoch)
        row = dict(epoch=epoch, loss=loss, **evaluate(model, pairs["validation"]))
        if any(not torch.equal(v, frozen[k]) for k, v in model.backbone.state_dict().items()):
            raise RuntimeError("Backbone or BN changed")
        history.append(row)
        path = out / f"epoch{epoch:02}.pth"
        atomic_save(path, dict(version=VERSIONS[name], crops=CROPS, smoke=False, plan=plan,
                               model=model.state_dict(), optimizer=opt.state_dict(),
                               history=history, rng=torch.get_rng_state()))
        path.chmod(0o444)
        sync_aliases(out, history)
        print(row)
        if plateau(history):
            break
    print(dict(cache_and_setup=ready-start, head=perf_counter()-ready))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("action", choices=["verify", "pilot", "B", "C"])
    args = parser.parse_args()
    setup()
    if args.action == "verify":
        check_small(args.root)
    elif args.action == "pilot":
        benchmark(args.root)
    else:
        run(args.root, args.action)
