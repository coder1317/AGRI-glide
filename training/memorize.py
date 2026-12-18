"""Memorization diagnostic only. No held-out data or persisted weights."""
import cv2
import torch
from torch.utils.data import DataLoader
from training.cpu_check import fresh, update
from data.known import KnownDataset, contract
from scripts.healthy_references import rows_for


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    spec = contract()
    ds = KnownDataset("train",spec,augment=False)
    chosen = set()
    groups = set()
    counts = {}
    for r in rows_for("train"):
        label = r["label"]
        if r["crop"]=="Apple" and r["group"] not in groups and counts.get(label,0)<16:
            chosen.add(r["path"])
            groups.add(r["group"])
            counts[label] = counts.get(label,0)+1
    ds.samples = [s for s in ds.samples if s[0] in chosen]
    assert len(ds)==64
    model,opt = fresh(len(spec["label_map"]))
    # Isolate capacity from stochastic regularization for this diagnostic.
    for module in model.modules():
        if isinstance(module,torch.nn.Dropout):
            module.p = 0
    cnn = model.cnn_branch
    probes = dict(stem=cnn.stem[0].weight,se=cnn.stage1[0].se.se[2].weight,
                  cbam=next(cnn.cbam.parameters()),transformer=cnn.transformer.attn.in_proj_weight,
                  numerical=model.feat_branch.net[0].weight)
    initial = {k:v.detach().clone() for k,v in probes.items()}
    data = next(iter(DataLoader(ds,batch_size=64)))
    print(counts,"varying slots",int((data[1].std(0)>1e-6).sum()))
    def batch(ids):
        return tuple(z[ids] for z in data)
    for epoch in range(31):
        model.eval()
        with torch.no_grad():
            out = torch.cat([model(x,f)[0] for x,f,y in map(batch,torch.arange(64).split(8))])
            correct = (out.argmax(1)==data[2]).sum().item()
            print(epoch,torch.nn.functional.cross_entropy(out,data[2]).item(),correct)
        if correct==64 or epoch==30:
            break
        model.train()
        for step,idx in enumerate(torch.randperm(64).split(8)):
            update(model,opt,batch(idx))
            if epoch==step==0:
                for k,v in probes.items():
                    grad,change = v.grad.norm().item(),(v.detach()-initial[k]).norm().item()
                    print(k,grad,change)
                    assert grad>0 and change>0


if __name__=="__main__":
    main()
