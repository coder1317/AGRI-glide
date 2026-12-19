"""Resumable CPU run for the v4 known-crop model. Requires explicit opt-in."""
import argparse
import json
import signal
import tempfile
from pathlib import Path

import cv2
import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import Config
from data.known import KnownDataset, contract
from models.hybrid import HybridModel
from training.cpu_check import fresh, update


def metrics(matrix):
    tp = matrix.diag().double()
    denom = matrix.sum(0)+matrix.sum(1)
    return (tp.sum()/matrix.sum()).item(), (2*tp/denom.clamp_min(1)).mean().item()


def report(run, history):
    (run/"history.json").write_text(json.dumps(history,indent=2)+"\n")
    width = max(275, 75 + 50*(len(history)-1))
    stacked = len(history) > 10
    graph = Image.new("RGB", (width+15,900) if stacked else (3*width+15,300), "white")
    for i,key in enumerate(("train_loss","validation_accuracy","macro_f1")):
        panel = Image.new("RGB", (width, 300), "white")
        pen = ImageDraw.Draw(panel)
        left = 30
        values = [r[key] for r in history]
        ceiling = max(values+[1]) if i==0 else 1
        pen.text((left,10),key.replace("_"," "),fill="black")
        pen.line([(left,40),(left,250),(left+width-60,250)],fill="grey")
        pen.text((left-25,35),f"{ceiling:.1f}",fill="black")
        points = [(left+50*k,250-210*v/ceiling) for k,v in enumerate(values)]
        if len(points)>1:
            pen.line(points,fill="#126041",width=2)
        for k,(x,y) in enumerate(points):
            pen.ellipse((x-3,y-3,x+3,y+3),fill="#126041")
            pen.text((x,260),str(k+1),fill="black")
            pen.text((x,y-16),f"{values[k]:.3f}",fill="black")
        graph.paste(panel, (0, 300*i) if stacked else (width*i, 0))
    tmp = run / "training.partial.png"
    graph.save(tmp)
    tmp.replace(run / "training.png")


def save(path,state):
    tmp = path.with_suffix(".partial")
    torch.save(state,tmp)
    tmp.replace(path)


def restore_training(latest, spec):
    state = torch.load(latest, map_location="cpu", weights_only=True)
    if not state.get("resume_only") or any(state[k] != v for k, v in spec.items()):
        raise ValueError("Incompatible checkpoint")
    # Bind the optimizer only after assigning the saved tensors.
    with torch.device("meta"):
        model = HybridModel(len(spec["label_map"]))
    model.load_state_dict(state["model_state_dict"], assign=True)
    opt = torch.optim.AdamW(model.parameters())
    opt.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["rng"])
    return model, opt, state["progress"]


def patience_exhausted(history, patience):
    # Reconstruct from completed validations. A tie does not replace best.pth.
    if patience is None or len(history) <= patience:
        return False
    best = max(range(len(history)), key=lambda i: history[i]["macro_f1"])
    return len(history) - 1 - best >= patience


def run_training(run, spec, train, val, stop, resume=False, workers=2, epochs=5, patience=None):
    latest = run/"latest.pth"
    progress = dict(history=[],offset=0,loss_sum=0.)
    if resume:
        model, opt, progress = restore_training(latest, spec)
        if progress["history"]:
            report(run,progress["history"])
        if len(progress["history"]) >= epochs:
            print("Target already reached. Use --epochs with a larger total on a copy.")
            return
    elif latest.exists() or (run/"best.pth").exists():
        raise FileExistsError(latest)
    else:
        model,opt = fresh(len(spec["label_map"]))

    if patience is None:
        patience = progress.get("patience")
    if patience is not None:
        progress["patience"] = patience

    def checkpoint(path=latest):
        save(path,dict(**spec,model_state_dict=model.state_dict(),optimizer=opt.state_dict(),
                         rng=torch.get_rng_state(),progress=progress,resume_only=True))

    history = progress["history"]
    if patience_exhausted(history, patience):
        print("Early stopping already reached at epoch", len(history))
        return
    for epoch in range(len(history),epochs):
        train.epoch = epoch
        order = torch.randperm(len(train),generator=torch.Generator().manual_seed(42+epoch)).tolist()
        loader = DataLoader(train,batch_size=4,num_workers=workers,
                            sampler=order[progress["offset"]:],generator=torch.Generator().manual_seed(epoch))
        model.train()
        for batch in tqdm(loader,desc=f"Epoch {epoch+1}"):
            n = len(batch[2])
            progress["loss_sum"] += n*update(model,opt,batch)
            progress["offset"] += n
            if stop() or progress["offset"]%2000==0:
                checkpoint()
                if stop():
                    return
        checkpoint()
        model.eval()
        classes = len(spec["label_map"])
        matrix = torch.zeros(classes,classes,dtype=torch.long)
        with torch.inference_mode():
            for x,f,y in tqdm(DataLoader(val,batch_size=4,generator=torch.Generator()),desc="Validation"):
                if stop():
                    return
                scores = model(x,f)[0]
                if not torch.isfinite(scores).all():
                    raise ValueError("Invalid validation logits")
                ids = classes*y + scores.argmax(1)
                matrix += torch.bincount(ids,minlength=classes**2).reshape_as(matrix)
        accuracy,f1 = metrics(matrix)
        row = dict(epoch=epoch+1,train_loss=progress["loss_sum"]/len(train),
                   validation_accuracy=accuracy,macro_f1=f1)
        print(row,flush=True)
        improved = f1 > max((r["macro_f1"] for r in history),default=-1)
        snapshot = dict(**spec,model_state_dict=model.state_dict(),**row)
        if improved:
            save(run/"best.pth",snapshot)
        history.append(row)
        progress.update(offset=0,loss_sum=0.)
        if row["epoch"] == 15:
            save(run / "epoch15.pth", snapshot)
            checkpoint(run / "epoch15-resume.pth")
        checkpoint()
        report(run,history)
        if patience_exhausted(history, patience):
            print(f"Early stopping at epoch {epoch+1} after {patience} validations without a new best macro F1.")
            return
        if stop():
            return


def main():
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--start",action="store_true")
    action.add_argument("--resume",type=Path,metavar="RUN_DIRECTORY")
    parser.add_argument("--epochs",type=int,default=5,help="Total epochs including completed history (default 5)")
    parser.add_argument("--patience", type=int, help="Stop after this many epochs without a higher validation macro F1")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.patience is not None and args.patience < 1:
        parser.error("--patience must be positive")
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    spec = contract()
    train = KnownDataset("train",spec)
    val = KnownDataset("validation",spec,cache={})
    root = Path(Config.OUTPUT_DIR)/"runs"
    root.mkdir(exist_ok=True,parents=True)
    run = args.resume or Path(tempfile.mkdtemp(prefix="known-v4-",dir=root))
    print("Run directory",run,"train",len(train),"validation",len(val),flush=True)
    stopping = False

    def request_stop(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGINT,request_stop)
    signal.signal(signal.SIGTERM,request_stop)
    run_training(run,spec,train,val,lambda:stopping,resume=bool(args.resume),epochs=args.epochs,
                 patience=args.patience)
    if stopping:
        print("Stopped. Resume with --resume",run)


if __name__=="__main__":
    main()
