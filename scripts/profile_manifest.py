"""Write inventory tables and profile a deterministic training-only feature sample."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from config import Config
from data.manifest import ALL, PARTS, read_rows
from data.transforms import crop_rgb
from models.deviation import PARAM_NAMES, measured_features
from scripts.reconstruct import write_csv


def profile(path):
    counts = defaultdict(Counter)
    groups = defaultdict(set)
    crops = defaultdict(Counter)
    sources = defaultdict(list)
    samples = defaultdict(list)
    for part in ALL:
        for row in read_rows(path, part):
            label, crop = row["label"],row["crop"]
            healthy = label.split("___")[1].lower() == "healthy"
            counts[label][part] += 1
            counts[label]["original"] += 1
            crops[crop]["original"] += 1
            crops[crop]["healthy_original"] += int(healthy)
            sources[row["source"]].append([float(row["border_mean"]),float(row["border_std"])])
            if part in PARTS:
                counts[label]["active"] += 1
                groups[label,part].add(row["group"])
                crops[crop]["active"] += 1
                crops[crop]["healthy_active"] += int(healthy)
            if part == "train":
                samples[label].append(row["path"])
    fields = ["original","active",*ALL]
    write_csv(path/"classes.csv", (dict(label=k,**{f:v[f] for f in fields},
              **{f+"_groups":len(groups[k,f]) for f in PARTS}) for k,v in sorted(counts.items())),
              ["label",*fields,*[f+"_groups" for f in PARTS]])
    fields = ["original","active","healthy_original","healthy_active"]
    write_csv(path/"crops.csv", (dict(crop=k,**{f:v[f] for f in fields})
              for k,v in sorted(crops.items())), ["crop",*fields])
    for key,values in sources.items():
        print(key,len(values),"median border mean/std",np.median(values,axis=0))
    feats = []
    rng = np.random.default_rng(42)
    for label,paths in sorted(samples.items()):
        for name in rng.choice(sorted(paths),size=min(len(paths),32),replace=False):
            bgr = cv2.imread(str(Path(Config.DATA_DIR)/name))
            feats.append(measured_features(crop_rgb(bgr[:,:,::-1])))
    x = np.array(feats,dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite feature sample")
    active = np.flatnonzero(np.ptp(x,axis=0))
    corr = np.corrcoef(x[:,active].T)
    print("Training sample",len(x),"varying",active)
    print("Strong correlations",[(int(active[i]),int(active[j]),round(corr[i,j],3))
          for i,j in zip(*np.where(np.triu(np.abs(corr),1)>.90))])
    write_csv(path/"features.csv", (dict(index=i,name=name,minimum=v.min(),maximum=v.max(),
              std=v.std(),zeros=int((v==0).sum()),ones=int((v==1).sum()))
              for i,(name,v) in enumerate(zip(PARAM_NAMES,x.T))),
              ["index","name","minimum","maximum","std","zeros","ones"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory",type=Path)
    profile(parser.parse_args().directory)
