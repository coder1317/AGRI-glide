"""Two-stage disease-only training for the measured RGB feature contract."""
import argparse
import csv
import json
import sys
import tempfile
import time
from pathlib import Path

import torch
import cv2
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import Config
from data.dataset import HybridDataset
from data.transforms import PAIRED_VERSION, get_train_transform, get_val_transform
from models.deviation import FEATURE_VERSION
from models.hybrid import HybridModel
from scripts.audit_dataset import audit
from utils import set_seed


def optimizer_for(model, phase):
    # Both stages start with trainable visual weights. Only the learning rates change.
    groups = []
    for name in ("cnn_branch", "feat_branch", "heads"):
        branch = getattr(model, name)
        rate = Config.LR_P2_CNN if name == "cnn_branch" else Config.LR_P2_HEAD
        groups.append(dict(name=name, params=branch.parameters(),
                           lr=Config.LR_P1 if phase == 1 else rate))
    return torch.optim.AdamW(groups, weight_decay=Config.WEIGHT_DECAY)


def run_epoch(model, loader, criterion, device, optimizer=None, scheduler=None):
    model.train(optimizer is not None)
    total = correct = 0
    loss_sum = 0.
    with torch.set_grad_enabled(model.training):
        for images, features, targets in tqdm(loader):
            targets = targets.to(device)
            if model.training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images.to(device), features.to(device))[0]
            loss = criterion(logits, targets)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite disease loss")
            if model.training:
                loss.backward()
                if total == 0:
                    for group in optimizer.param_groups:
                        norms = [p.grad.norm() for p in group["params"] if p.grad is not None]
                        if not norms or torch.stack(norms).norm().item() == 0:
                            raise RuntimeError(f"No gradient in {group['name']}")
                        print(group["name"], "gradient norm", torch.stack(norms).norm().item())
                torch.nn.utils.clip_grad_norm_(model.parameters(), Config.GRAD_CLIP, error_if_nonfinite=True)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
            total += targets.size(0)
            correct += (logits.argmax(1) == targets).sum().item()
            loss_sum += loss.item() * targets.size(0)
    if not total:
        raise ValueError("No complete batches in split")
    return loss_sum / total, correct / total


def main(quick_test=False, epochs=None, manifest=None):
    cv2.setNumThreads(1)
    if quick_test:
        # Local CPU repeats diverged after one optimizer step with two threads.
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
    set_seed(42)
    cfg = Config()
    if quick_test:
        cfg.BATCH_SIZE = 4
        cfg.NUM_WORKERS = 0
    labels = json.loads(Path(cfg.LABEL_MAP).read_text())
    if epochs is not None and epochs < 1:
        raise ValueError("Expected positive epochs per phase")
    if manifest:
        if not quick_test:
            from scripts.check_manifest import check
            check(Path(manifest))
        train = HybridDataset.from_manifest(cfg.DATA_DIR, manifest, "train", labels)
        val = HybridDataset.from_manifest(cfg.DATA_DIR, manifest, "validation", labels)
    else:
        if not quick_test and not audit(cfg.DATA_DIR, labels)["clean"]:
            raise ValueError("Dataset failed validation. Run python -m scripts.audit_dataset for details.")
        train = HybridDataset(cfg.DATA_DIR, "train", get_train_transform(), labels)
        val = HybridDataset(cfg.DATA_DIR, "val", get_val_transform(), labels)
    if quick_test:
        # An engineering smoke check only. Never evaluate the held-out test set here.
        for dataset in (train, val):
            dataset.samples = dataset.samples[::max(1, len(dataset)//32)][:32]
    train_loader = DataLoader(train, batch_size=cfg.BATCH_SIZE, shuffle=True,
                              num_workers=cfg.NUM_WORKERS, drop_last=True)
    val_loader = DataLoader(val, batch_size=cfg.BATCH_SIZE, num_workers=cfg.NUM_WORKERS)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HybridModel(len(labels), width_mult=cfg.WIDTH_MULT).to(device)
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=cfg.LABEL_SMOOTH)
    root = Path(cfg.OUTPUT_DIR) / "runs"
    root.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(dir=root, prefix="smoke-" if quick_test else "train-"))
    print("Run directory", run)
    best = -1.
    with (run / "training_log.csv").open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "phase", "train_loss", "train_acc", "val_loss", "val_acc", "time"])
        for phase, limit, patience in [(1, cfg.PHASE1_EPOCHS, cfg.EARLY_STOP_P1),
                                       (2, cfg.PHASE2_EPOCHS, cfg.EARLY_STOP_P2)]:
            steps = 1 if quick_test else epochs or limit
            opt = optimizer_for(model, phase)
            if phase == 1:
                sched = torch.optim.lr_scheduler.OneCycleLR(
                    opt, max_lr=cfg.LR_P1, steps_per_epoch=len(train_loader), epochs=steps)
            else:
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
            phase_best, stale = -1., 0
            for epoch in range(1, steps + 1):
                start = time.monotonic()
                metrics = run_epoch(model, train_loader, criterion, device, opt,
                                    sched if phase == 1 else None)
                if phase == 2:
                    sched.step()
                val_loss, acc = run_epoch(model, val_loader, criterion, device)
                writer.writerow([epoch, phase, *metrics, val_loss, acc, time.monotonic()-start])
                f.flush()
                state = dict(epoch=epoch, phase=phase, val_acc=acc, seed=42, quick_test=quick_test,
                             model_state_dict=model.state_dict(), label_map=labels,
                             features=PAIRED_VERSION if manifest else FEATURE_VERSION,
                             normalization=train.norm, tasks=["disease"])
                paths = ["latest.pth"]
                stale += 1
                if acc > phase_best:
                    phase_best, stale = acc, 0
                    paths.append(f"best_phase{phase}.pth")
                if acc > best:
                    best = acc
                    paths.append("best_model.pth")
                for name in paths:
                    torch.save(state, run / "pending.tmp")
                    (run / "pending.tmp").replace(run / name)
                if stale >= patience:
                    break
    return run


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, help="Validated dataset manifest directory")
    parser.add_argument("--quick_test", action="store_true")
    parser.add_argument("--epochs", type=int, help="Epochs per phase")
    main(**vars(parser.parse_args()))
