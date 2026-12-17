import json
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pytest
import torch

from config import Config
from data.dataset import HybridDataset
from data.manifest import ALL, check_rows, checksum, validate
from data.transforms import PAIRED_VERSION, crop_rgb, normalize
from inference.pipeline import InferencePipeline
from models.deviation import measured_features
from models.hybrid import HybridModel
from scripts.check_manifest import verify_content
from scripts.near_images import candidates, confirmed, orient
from scripts.reconstruct import group, partition, write_csv
from scripts.scan_images import inspect

LABELS = {"Apple___healthy":0}


@pytest.fixture
def inventory(tmp_path):
    rows = []
    for n,part in enumerate(("train","validation","test")):
        folder = tmp_path/("val" if n == 1 else part)/"Apple___healthy"
        folder.mkdir(parents=True)
        for i in range(2):
            path = folder/f"{i}.png"
            image = np.random.default_rng(10*n+i).integers(0,150,(70,90,3),dtype=np.uint8)
            image[:,:,1] += 80
            assert cv2.imwrite(str(path),image)
            row,_ = inspect(path)
            row.update(split=part)
            for field in ("exact","group","near","family"):
                row[field] = row["sha256"]
            rows.append(row)
    for part in ALL:
        write_csv(tmp_path/f"{part}.csv",[r for r in rows if r["split"]==part],list(rows[0]))
    norm = verify_content(tmp_path,tmp_path,LABELS)
    checks = {p.name:checksum(p) for p in tmp_path.glob("*.csv")}
    meta = dict(version="v1",checksums=checks,labels=LABELS,normalization=norm)
    (tmp_path/"metadata.json").write_text(json.dumps(meta))
    return rows


@pytest.mark.parametrize("field",["sha256","pixel_hash","family","near","group"])
def test_no_shared_groups(inventory,tmp_path,field):
    inventory[-1][field] = inventory[0][field]
    with pytest.raises(ValueError):
        check_rows(inventory,LABELS,tmp_path)


def test_wrong_mapping_missing_and_corrupt(inventory,tmp_path):
    row = inventory[0]
    row["crop"] = "Tomato"
    with pytest.raises(ValueError):
        check_rows(inventory,LABELS,tmp_path)
    path = tmp_path/row["path"]
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError,match="decode"):
        verify_content(tmp_path,tmp_path,LABELS)
    path.unlink()
    with pytest.raises(ValueError,match="missing"):
        validate(tmp_path,tmp_path,LABELS)


def test_train_only_normalization(inventory,tmp_path):
    norm = validate(tmp_path,tmp_path,LABELS)
    pixels = np.stack([crop_rgb(cv2.imread(str(tmp_path/r["path"]))[:,:,::-1])
                       for r in inventory if r["split"]=="train"])/255
    np.testing.assert_allclose(norm["mean"],pixels.mean(axis=(0,1,2)))
    np.testing.assert_allclose(norm["std"],pixels.std(axis=(0,1,2)))
    path = tmp_path/"metadata.json"
    meta = json.loads(path.read_text())
    meta["normalization"]["fit_split"] = "test"
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError,match="Normalization"):
        validate(tmp_path,tmp_path,LABELS)


def test_pairing_after_flip_and_deterministic_evaluation(inventory,tmp_path):
    for split in ("train","validation","test"):
        ds = HybridDataset.from_manifest(tmp_path,tmp_path,split,LABELS)
        with patch("numpy.random.rand",side_effect=[0.,1.]) as rand:
            tensor,features,_ = ds[0]
        rgb = crop_rgb(cv2.imread(ds.samples[0][0])[:,:,::-1])
        if split == "train":
            rgb = np.fliplr(rgb).copy()
        else:
            assert not rand.called
            assert torch.equal(ds[0][0],tensor)
        assert torch.equal(tensor,normalize(rgb,ds.norm))
        np.testing.assert_array_equal(features,measured_features(rgb))
    with pytest.raises(ValueError):
        HybridDataset.from_manifest(tmp_path,tmp_path,"quarantine",LABELS)


def test_inference_uses_same_crop_and_statistics(inventory,tmp_path):
    ds = HybridDataset.from_manifest(tmp_path,tmp_path,"validation",LABELS)
    labels = json.loads(Path(Config.LABEL_MAP).read_text())
    path = tmp_path/"paired.pth"
    torch.save(dict(features=PAIRED_VERSION,normalization=ds.norm,label_map=labels,
                    model_state_dict=HybridModel(len(labels)).state_dict()),path)
    pipeline = InferencePipeline(path)
    with patch.object(pipeline.model,"forward",wraps=pipeline.model.forward) as forward:
        assert pipeline.predict(Path(ds.samples[0][0]).read_bytes())["success"]
        x,features = forward.call_args.args
        assert torch.equal(x[0].cpu(),ds[0][0])
        assert torch.equal(features[0].cpu(),ds[0][1])


def test_visual_search_and_corner_rejection():
    rng = np.random.default_rng(0)
    gray = rng.integers(40,180,(48,48),dtype=np.uint8)
    imgs = np.stack([gray,orient(gray,5)+15])
    assert any(confirmed(orient(imgs[i],n),imgs[j],light,detail)
               for i,j,m,n,light,detail in candidates(imgs) if m==0)
    other = gray.copy()
    other[8:-8,8:-8] = np.flipud(gray[8:-8,8:-8])
    assert not confirmed(gray,other,.99,.98)


def test_transitive_quarantine_and_reproducible_split(tmp_path):
    rows = [dict(label="Apple___healthy",source="NewAug",sha256=str(i),
                 pixel_hash=str(i),path=f"train/Apple___healthy/leaf{i}.jpg") for i in range(24)]
    rows[1]["pixel_hash"] = rows[0]["pixel_hash"]
    rows[2]["path"] = "test/Apple___healthy/leaf1_flipLR.jpg"
    rows[0]["label"] = "Apple___Black_rot"
    rows[4]["pixel_hash"] = rows[3]["pixel_hash"]
    np.save(tmp_path/"thumbs.npy",np.zeros((len(rows),48,48),dtype=np.uint8))
    (tmp_path/"pairs.csv").touch()
    group(rows,tmp_path)
    partition(rows)
    assert all(r["split"]=="quarantine" for r in rows[:3])
    assert rows[4]["split"] == "redundant"
    expected = [r["split"] for r in rows]
    partition(list(reversed(rows)))
    assert expected == [r["split"] for r in rows]


def test_v1_reproduces_every_assignment_and_reviewed_link():
    """Exercise the actual v1 graph without requiring the original image archive."""
    import csv
    from data.manifest import read_rows
    directory = Path(Config.ROOT)/"dataset_manifests/v1"
    meta = json.loads((directory/"metadata.json").read_text())
    for name,expected in meta["checksums"].items():
        assert checksum(directory/name) == expected
    rows = [r for part in ALL for r in read_rows(directory,part)]
    expected = [r.pop("split") for r in rows]
    assert len(rows)==len({r["path"] for r in rows})==86540
    partition(rows)
    assert [r["split"] for r in rows] == expected
    lookup = {r["path"]:r for r in rows}
    for file in (directory/"visual_links.csv",Path(Config.ROOT)/"data/reviewed_links.csv"):
        with file.open() as f:
            for edge in csv.DictReader(f):
                a,b = lookup[edge["left"]],lookup[edge["right"]]
                assert a["group"]==b["group"]
                if a["label"] != b["label"]:
                    assert a["split"]==b["split"]=="quarantine"
    for key in ("sha256","pixel_hash","near","group"):
        owners = {}
        for r in rows:
            if r["split"] == "redundant":
                continue
            assert owners.setdefault(r[key], r["split"])==r["split"]
