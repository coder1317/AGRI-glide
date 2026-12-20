"""Single reserved v1 evaluation of the locked epoch 18 selection. No tuning."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from config import Config
from data.known import contract
from data.manifest import checksum, read_rows, validate
from data.transforms import normalize, paired_crop
from inference.gate import is_likely_leaf
from models.deviation import KnownCropEngine, MISSING_CROPS
from scripts.healthy_references import V1
from scripts.known_report import report, table
from scripts.known_validation import restore
from scripts.scan_images import decode, digest

SELECTED = "2b62a5211fbe277de2aef025a25edd262e813b3b77224c1066e603382cc754d2"


def gates(folder, names, y, logits, quality):
    confidence, pred = logits.softmax(1).max(1)
    crops = np.array([name.split("___")[0] for name in names])
    same = torch.from_numpy(crops[pred.numpy()] == crops[y.numpy()])
    accepted = quality & same & (confidence >= Config.CONF_THRESHOLD)
    hit = y == pred
    table(folder / "gates.csv", ["label", "total", "accepted", "correct_accepted"],
          ([name, int((y == i).sum()), int(((y == i) & accepted).sum()),
            int(((y == i) & accepted & hit).sum())] for i, name in enumerate(names)))
    return dict(threshold=Config.CONF_THRESHOLD, quality_rejected=int((~quality).sum()),
                crop_rejected=int((quality & ~same).sum()),
                low_confidence=int((quality & same & ~accepted).sum()),
                accepted=int(accepted.sum()), correct_accepted=int((hit & accepted).sum()),
                high_confidence_errors=int((accepted & (confidence >= .90) & ~hit).sum()))


@torch.inference_mode()
def evaluate(folder):
    path = folder / "epoch18.pth"
    selection = json.loads((folder / "selection.json").read_text())
    if selection["sha256"] != SELECTED or checksum(path) != SELECTED:
        raise ValueError("Only the frozen selection is eligible")
    out = folder / "test18"
    out.mkdir()  # Never replace an existing evaluation.
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    spec = contract()
    root = Path(Config.DATA_DIR)
    validate(V1, root, json.loads(Path(Config.LABEL_MAP).read_text()))
    names = sorted(spec["label_map"], key=spec["label_map"].get)
    engine = KnownCropEngine(spec["references"])
    model = restore(path, spec)
    rows = list(read_rows(V1, "test"))
    eligible = [r for r in rows if r["crop"].lower() not in MISSING_CROPS]
    if {r["label"] for r in eligible} != set(names):
        raise ValueError("Unexpected coverage")
    scores, quality = [], []
    for start in range(0, len(eligible), 8):
        images, vectors = [], []
        for row in eligible[start:start + 8]:
            data, bgr, pixels = decode(root / row["path"])
            if digest(data) != row["sha256"] or pixels != row["pixel_hash"]:
                raise ValueError("Changed image " + row["path"])
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            quality.append(is_likely_leaf(rgb)[0])
            view = paired_crop(rgb, False)
            images.append(normalize(view, spec["normalization"]))
            vectors.append(torch.from_numpy(engine.features(view, row["crop"])))
        logits = model(torch.stack(images), torch.stack(vectors))[0]
        if not torch.isfinite(logits).all():
            raise ValueError("Nonfinite logits")
        scores.append(logits)
        if start % 400 == 0:
            print(start, len(eligible), flush=True)
    y = torch.tensor([spec["label_map"][r["label"]] for r in eligible])
    logits = torch.cat(scores)
    quality = torch.tensor(quality)
    torch.save((y, logits, quality), out / "results.pt")
    summary, _ = report(out, names, y, logits.argmax(1))
    summary.update(sha256=SELECTED, total=len(rows), eligible=len(y),
                   groups=len({r["group"] for r in eligible}),
                   gate=gates(out, names, y, logits, quality))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    evaluate(parser.parse_args().folder)
