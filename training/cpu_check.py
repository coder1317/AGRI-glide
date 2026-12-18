"""Bounded CPU engineering experiments on training data only."""
import time
import resource
import cv2
import torch
from torch.utils.data import DataLoader, Subset
from data.known import KnownDataset, contract
from models.hybrid import HybridModel
from utils import set_seed


def fresh(n):
    set_seed(42)
    model = HybridModel(n).to(memory_format=torch.channels_last)
    return model, torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.0001)


def update(model,opt,batch):
    x,f,y = batch
    opt.zero_grad(set_to_none=True)
    logits = model(x.contiguous(memory_format=torch.channels_last),f)[0]
    loss = torch.nn.functional.cross_entropy(logits,y)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return loss.item()


def benchmark():
    cv2.setNumThreads(1)
    spec = contract()
    ds = KnownDataset("train",spec)
    print(len(ds),len(spec["label_map"]))
    ids = torch.randperm(len(ds), generator=torch.Generator().manual_seed(42))[:192].tolist()
    sub = Subset(ds,ids)
    results = []
    def trial(b,t,w,steps):
        torch.set_num_threads(t)
        model,opt = fresh(len(spec["label_map"]))
        loader = iter(DataLoader(sub,batch_size=b,num_workers=w))
        update(model,opt,next(loader))
        start = time.monotonic()
        for _ in range(steps):
            update(model,opt,next(loader))
        speed = steps*b/(time.monotonic()-start)
        print(b,t,w,steps,round(speed,3),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
        results.append((speed,b,t,w))
    for b in (4,8,16):
        for t in (1,2,4,8):
            trial(b,t,0,3)
    _,b,t,_ = max(results)
    for w in (1,2,0):
        trial(b,t,w,8)
    ds.training = False
    ds.cache = {}
    for mode in ("cold","warm"):
        start = time.monotonic()
        for i in ids[:64]:
            ds[i]
        print(mode,time.monotonic()-start)


def sustained():
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    spec = contract()
    train = KnownDataset("train",spec)
    val = KnownDataset("validation",spec,cache={})
    for ds,w in [(train,2),(train,0),(train,1),(train,2),(val,0),(val,0)]:
        ids = torch.randperm(len(ds),generator=torch.Generator().manual_seed(42))[:136].tolist()
        model,opt = fresh(len(spec["label_map"]))
        model.train(ds.training)
        loader = DataLoader(Subset(ds,ids),batch_size=4,num_workers=w)
        for i,(x,f,y) in enumerate(loader):
            if ds.training:
                update(model,opt,(x,f,y))
            else:
                with torch.inference_mode():
                    model(x,f)
            if i==1:
                start = time.monotonic()
        print(ds.training,w,128/(time.monotonic()-start),flush=True)


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--sustained",action="store_true")
    if parser.parse_args().sustained:
        sustained()
    else:
        benchmark()
