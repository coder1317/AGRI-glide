"""Build a reproducible, path-only split from scan_images and near_images results."""
import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from datetime import datetime
from itertools import combinations
from pathlib import Path

import numpy as np

from scripts.near_images import confirmed, orient, view
from scripts.scan_images import CACHE, digest

SEED = 42
PARTS = ("train", "validation", "test")


def write_csv(path, rows, fields):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def parent_key(row):
    stem = Path(row["path"]).stem
    if row["source"] == "NewAug":
        # Keep named derivatives together, including corn files without UUIDs.
        base = re.sub(r"_(?:\d+deg|flipLR|flipTB|new.*)$", "", stem.split("___")[-1])
        return row["label"], base
    return None


def summarize(rows, field):
    counts = defaultdict(Counter)
    labels = defaultdict(set)
    for row in rows:
        key = row[field]
        counts[key][row["path"].split("/")[0]] += 1
        labels[key].add(row["label"])
    return dict(unique=len(counts), groups=sum(c.total()>1 for c in counts.values()),
                excess=len(rows)-len(counts), conflicts=sum(len(v)>1 for v in labels.values()),
                within={s:sum(c[s]>1 for c in counts.values()) for s in ("train","val","test")},
                cross={a+"/"+b:sum(bool(c[a] and c[b]) for c in counts.values())
                       for a,b in combinations(("train","val","test"),2)})


def group(rows, cache):
    parents = list(range(len(rows)))

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    def join(i,j):
        a,b = root(i),root(j)
        parents[max(a,b)] = min(a,b)

    def mark(field):
        for i,row in enumerate(rows):
            row[field] = rows[root(i)]["sha256"]

    for key in ("sha256","pixel_hash", "uuid","family"):
        first = {}
        for i,row in enumerate(rows):
            if key == "uuid":
                m = re.match(r"([0-9a-f-]{36})___",Path(row["path"]).name,re.I)
                token = m[1] if m else None
            elif key == "family":
                token = parent_key(row)
            else:
                token = row[key]
            if token is not None:
                join(i, first.setdefault(token,i))
        if key == "pixel_hash":
            mark("exact")
    mark("family")
    imgs = np.load(cache/"thumbs.npy",mmap_mode="r")
    if len(imgs) != len(rows):
        raise ValueError("Scan and comparison image counts differ")
    edges = []
    with (cache/"pairs.csv").open() as f:
        for rec in csv.reader(f):
            i,j,m,n = map(int,rec[:4])
            if root(i) == root(j):
                continue
            if confirmed(orient(view(imgs[i],m),n),imgs[j],*map(float,rec[4:])):
                join(i,j)
                edges.append(dict(left=rows[i]["path"],right=rows[j]["path"],
                                  margin=m,orientation=n,light=rec[4],texture=rec[5]))
    # Manually reviewed borderline Wheat candidates, linked only by verified bytes.
    lookup = {r["sha256"]: i for i,r in enumerate(rows)}
    with (Path(__file__).resolve().parents[1]/"data/reviewed_links.csv").open() as f:
        for link in csv.DictReader(f):
            a,b = link["left_sha256"],link["right_sha256"]
            if a in lookup and b in lookup:
                join(lookup[a],lookup[b])
    mark("near")
    # Capture bursts are a conservative split constraint, not proof of identity.
    times = []
    for i,row in enumerate(rows):
        if row["source"] == "Mango":
            m = re.search(r"(20\d{6}_\d{6})",row["path"])
            if m:
                times.append((row["label"],datetime.strptime(m[1],"%Y%m%d_%H%M%S"),i))
    times.sort()
    for (la,a,i),(lb,b,j) in zip(times,times[1:]):
        if la == lb and (b-a).total_seconds() <= 15:
            join(i,j)
    mark("group")
    return edges


def partition(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["group"]].append(r)
    per_label = defaultdict(list)
    for gid, members in groups.items():
        if len({r["label"] for r in members}) != 1:
            for r in members:
                r["split"] = "quarantine"
            continue
        keep = {}
        for r in sorted(members,key=lambda x:x["path"]):
            if r["exact"] in keep:
                r["split"] = "redundant"
            else:
                keep[r["exact"]] = r
        per_label[members[0]["label"]].append((gid,list(keep.values())))
    for label, items in per_label.items():
        size = sum(len(v) for _,v in items)
        if len(items) < 3:
            raise ValueError(f"Too few independent groups for {label}")
        targets = [size*p for p in (.70,.15,.15)]
        remaining = targets.copy()
        # Largest groups first. Seeded digest breaks ties independently of CSV order.
        items.sort(key=lambda x:(-len(x[1]),digest(f"{SEED}:{x[0]}".encode())))
        used = set()
        for k,(_,members) in enumerate(items):
            choices = set(range(3))
            if len(items)-k == 3-len(used):
                choices -= used
            # Minimize squared count error relative to each target, so large
            # augmentation families do not all end up in the training set.
            idx = max(sorted(choices), key=lambda i: (remaining[i]-len(members)/2)/targets[i])
            used.add(idx)
            remaining[idx] -= len(members)
            for r in members:
                r["split"] = PARTS[idx]


def build(cache,out):
    with (cache/"scan.csv").open() as f:
        rows = list(csv.DictReader(f))
    stats = {key:summarize(rows,key) for key in ("sha256","pixel_hash")}
    edges = group(rows,cache)
    partition(rows)
    out.mkdir(parents=True, exist_ok=False)
    fields = list(rows[0])
    for split in (*PARTS,"quarantine","redundant"):
        write_csv(out/f"{split}.csv", (r for r in rows if r["split"]==split), fields)
    sizes = Counter(r["group"] for r in rows)
    write_csv(out/"duplicate_groups.csv",(r for r in rows if sizes[r["group"]]>1),
              ["path","label","split","exact","family","near","group"])
    write_csv(out/"visual_links.csv", edges, ["left","right","margin","orientation","light","texture"])
    for field, sub in (("family","exact"),("near","exact"),("group","near")):
        sets = defaultdict(set)
        for r in rows:
            sets[r[field]].add(r[sub])
        stats[field+"_groups_merging_"+sub] = sum(len(s)>1 for s in sets.values())
    stats["visual_links"] = len(edges)
    stats["counts"] = dict(Counter(r["split"] for r in rows))
    stats["sources"] = dict(Counter(r["source"] for r in rows))
    stats["formats"] = dict(Counter(r["format"] for r in rows))
    stats["resolutions"] = dict(Counter(r["shape"] for r in rows))
    stats["seed"] = SEED
    stats["version"] = "v1"
    stats["checksums"] = {p.name:digest(p.read_bytes()) for p in sorted(out.glob("*.csv"))}
    (out/"metadata.json").write_text(json.dumps(stats,indent=2,sort_keys=True)+"\n")
    print({k:v for k,v in stats.items() if k not in ("checksums","resolutions")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    build(CACHE,parser.parse_args().output)
