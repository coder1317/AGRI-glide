"""Read-only split verification. Run with python -m scripts.audit_dataset."""
import hashlib
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from config import Config, IMAGE_SUFFIXES


def audit(root, label_map):
    root = Path(root)
    hashes = {}
    labels = defaultdict(set)
    counts = {}
    errors = []
    if sorted(label_map.values()) != list(range(len(label_map))):
        errors.append("Invalid class indices")
    mapping = root / "label_map.json"
    if mapping.exists():
        raw = json.loads(mapping.read_text())
        if raw != label_map and raw != {str(i): name for name, i in label_map.items()}:
            errors.append("Dataset label map differs from model mapping")
    for split in ("train", "val", "test"):
        counts[split] = Counter()
        hashes[split] = set()
        for folder in sorted((root / split).iterdir()):
            if not folder.is_dir():
                continue
            for path in sorted(folder.iterdir()):
                if path.suffix.lower() not in IMAGE_SUFFIXES:
                    continue
                counts[split][folder.name] += 1
                data = path.read_bytes()
                key = hashlib.sha256(data).hexdigest()
                labels[key].add(folder.name)
                hashes[split].add(key)
                try:
                    if data and cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) is not None:
                        continue
                except cv2.error:
                    pass
                errors.append(f"Unreadable image {path.relative_to(root)}")
        if set(counts[split]) != set(label_map):
            errors.append(f"{split} classes differ from mapping")
    overlap = {f"{a}/{b}": len(hashes[a] & hashes[b]) for a, b in itertools.combinations(hashes, 2)}
    conflicts = {k: sorted(v) for k, v in labels.items() if len(v) > 1}
    return dict(counts=counts, unique={k: len(v) for k, v in hashes.items()},
                overlap=overlap, conflicts=conflicts, errors=errors,
                clean=not (errors or conflicts or any(overlap.values())))


if __name__ == "__main__":
    result = audit(Config.DATA_DIR, json.loads(Path(Config.LABEL_MAP).read_text()))
    print(json.dumps(result, indent=2))
    raise SystemExit(int(not result["clean"]))
