"""Isolated FP32 parity probe for the selected known-crop model."""
import argparse
import json
import tempfile
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch.utils.data import default_collate

from data.known import KnownDataset, contract
from data.manifest import checksum
from export.export_onnx import OUTPUTS
from scripts.known_validation import restore
from scripts.post20_test import SELECTED


def compare(model, path, batches, level):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.graph_optimization_level = level
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    assert [o.name for o in session.get_outputs()] == OUTPUTS
    results = {}
    with torch.inference_mode():
        for i, (x, f) in enumerate(batches):
            actual = session.run(OUTPUTS, {"image": x.numpy(), "features": f.numpy()})
            for name, a, b in zip(OUTPUTS, actual, model(x, f)):
                b = b.numpy()
                assert a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all()
                group = "synthetic" if i < 2 else "validation"
                row = results.setdefault(group + "_" + name, dict(max_abs=0, failed=0,
                                          elements=0, disagreements=0, max_probability_error=0))
                row["max_abs"] = max(row["max_abs"], float(np.abs(a-b).max()))
                row["elements"] += a.size
                row["failed"] += int((~np.isclose(a, b, rtol=1e-4, atol=1e-5)).sum())
                if name != "health_score":
                    row["disagreements"] += int((a.argmax(1) != b.argmax(1)).sum())
                    diff = torch.from_numpy(a).softmax(1) - torch.from_numpy(b).softmax(1)
                    row["max_probability_error"] = max(row["max_probability_error"], float(diff.abs().max()))
    return results


def export(folder, optimize=True):
    path = folder / "epoch18.pth"
    if checksum(path) != SELECTED:
        raise ValueError("Unexpected checkpoint")
    spec = contract()
    model = restore(path, spec)
    cv2.setNumThreads(1)
    val = KnownDataset("validation", spec)
    first = {}
    for i, row in enumerate(val.samples):
        first.setdefault(row[-1], i)
    rng = torch.Generator().manual_seed(42)
    batches = [(torch.randn(n, 3, 224, 224, generator=rng),
                torch.rand(n, 78, generator=rng)) for n in (2, 1)]
    indices = list(first.values())
    for i in range(0, len(indices), 4):
        x, f, _ = default_collate([val[j] for j in indices[i:i + 4]])
        batches.extend([(x, f), (x[:1], f[:1])])
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        candidate = Path(tmp) / "epoch18.onnx"
        batch = torch.export.Dim("batch", min=1, max=32)
        torch.onnx.export(model, batches[0], str(candidate), opset_version=18, dynamo=True, optimize=optimize,
                          external_data=False, input_names=["image", "features"], output_names=OUTPUTS,
                          dynamic_shapes=({0: batch}, {0: batch}))
        onnx.checker.check_model(str(candidate))
        maxima = {level: compare(model, candidate, batches, getattr(ort.GraphOptimizationLevel, level))
                  for level in ("ORT_ENABLE_ALL", "ORT_DISABLE_ALL")}
        passed = all(not r["failed"] and not r["disagreements"]
                     for r in maxima["ORT_ENABLE_ALL"].values())
        metadata = dict(**spec, checkpoint_sha256=SELECTED, onnx_sha256=checksum(candidate),
                        optimized_export=optimize, parity=maxima, passed=passed, rtol=1e-4, atol=1e-5,
                        validation_indices=indices, sizes=[len(x) for x, _ in batches],
                        auxiliary_outputs_untrained=OUTPUTS[1:])
        suffix = "" if optimize else "-unoptimized"
        if not passed:
            suffix += "-diagnostic-only"
        dest = folder / f"epoch18{suffix}.onnx"
        dest.hardlink_to(candidate)
        with dest.with_suffix(".onnx.json").open("x") as file:
            json.dump(metadata, file, indent=2)
        print(maxima)
        if not passed:
            raise SystemExit("Strict equivalence failed. Do not deploy this graph.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--no-optimize", action="store_true")
    args = parser.parse_args()
    export(args.folder, not args.no_optimize)
