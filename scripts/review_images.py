"""Reproduce threshold checks and local contact sheets without copying full images."""
import csv
import random
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from scripts.near_images import confirmed, orient, scores, view
from scripts.scan_images import CACHE


def calibration(rows, thumbs):
    rng = random.Random(42)
    sources,labels = defaultdict(list),defaultdict(list)
    for i,r in enumerate(rows):
        if r["path"].startswith("train/"):
            sources[r["source"]].append(i)
            labels[r["label"]].append(i)
    tests,passed = Counter(),Counter()
    for indices in sources.values():
        for i in rng.sample(indices,min(100,len(indices))):
            a = thumbs[i]
            jpeg = cv2.imdecode(cv2.imencode(".jpg",a,[cv2.IMWRITE_JPEG_QUALITY,80])[1],0)
            j = rng.choice(labels[rows[i]["label"]])
            variants = {
                "brightness_contrast":cv2.convertScaleAbs(a,alpha=.85,beta=20),
                "jpeg":jpeg, "resize":cv2.resize(cv2.resize(a,(40,40)),(48,48)),
                "same_class_control":thumbs[j], "rotation":orient(np.rot90(a),5),
                "flip":orient(a[::-1],2)}
            for name,b in variants.items():
                tests[name] += 1
                passed[name] += confirmed(a,b,*scores(a,b))
    print("Score checks after alignment",dict(passed),dict(tests))


def sheets(directory):
    with (CACHE/"scan.csv").open() as f:
        rows = list(csv.DictReader(f))
    thumbs = np.load(CACHE/"thumbs.npy",mmap_mode="r")
    calibration(rows,thumbs)
    lookup = {r["path"]:i for i,r in enumerate(rows)}
    with (directory/"visual_links.csv").open() as f:
        links = [r for r in csv.DictReader(f) if Path(r["left"]).parent.name != Path(r["right"]).parent.name]
    with Path("data/reviewed_links.csv").open() as f:
        links.extend(dict(r,margin=0,orientation=0) for r in csv.DictReader(f)
                     if Path(r["left"]).parent.name != Path(r["right"]).parent.name)
    linked = {frozenset((r["left"],r["right"])) for r in links}
    pairs = []
    for r in links:
        a = orient(view(thumbs[lookup[r["left"]]],int(r["margin"])),int(r["orientation"]))
        pairs.append((r["left"],r["right"],a,thumbs[lookup[r["right"]]]))
    # Highest-scoring rejected cross-label candidates with strong common borders.
    rejected = []
    with (CACHE/"pairs.csv").open() as f:
        for rec in csv.reader(f):
            i,j,m,n = map(int,rec[:4])
            light,texture = map(float,rec[4:])
            if frozenset((rows[i]["path"],rows[j]["path"])) in linked:
                continue
            if rows[i]["label"] == rows[j]["label"] or light < .90 or texture < .65:
                continue
            a = orient(view(thumbs[i],m),n)
            if not confirmed(a,thumbs[j],light,texture):
                rejected.append((light+texture,i,j,m,n))
    for _,i,j,m,n in sorted(rejected,reverse=True)[:12]:
        pairs.append((rows[i]["path"],rows[j]["path"],orient(view(thumbs[i],m),n),thumbs[j]))
    out = CACHE/"review"
    out.mkdir(exist_ok=True)
    with (out/"index.csv").open("w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["pair","decision","left","right"])
        sheet = np.full((((len(pairs)+3)//4)*124,4*210),255,np.uint8)
        for k,(left,right,a,b) in enumerate(pairs):
            decision = "quarantine" if k<len(links) else "unconfirmed"
            writer.writerow([k+1,decision,left,right])
            y,x = k//4*124,k%4*210
            cv2.putText(sheet,f"{k+1} {decision}",(x,y+17),cv2.FONT_HERSHEY_SIMPLEX,.48,0)
            sheet[y+22:y+118,x:x+192] = cv2.resize(np.hstack([a,b]),(192,96))
        cv2.imwrite(str(out/"pairs.png"),sheet)


if __name__ == "__main__":
    sheets(Path("dataset_manifests/v1"))
