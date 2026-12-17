"""Export a new FP32 artifact only after all four outputs pass CPU parity."""
import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import Config
from data.transforms import PAIRED_VERSION
from data.manifest import validate_norm
from models.hybrid import HybridModel
from models.deviation import FEATURE_VERSION

OUTPUTS = ["disease", "cause", "severity", "health_score"]


def verify(model, path, batches):
    import onnx
    import onnxruntime as ort

    onnx.checker.check_model(str(path))
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    if [o.name for o in session.get_outputs()] != OUTPUTS:
        raise ValueError("Unexpected ONNX output order")
    maxima = np.zeros(4)
    with torch.inference_mode():
        for image, features in batches:
            expected = model(image, features)
            actual = session.run(OUTPUTS, {"image": image.numpy(), "features": features.numpy()})
            for i, (ref, out) in enumerate(zip(expected, actual)):
                if not np.isfinite(out).all():
                    raise ValueError("Nonfinite ONNX result")
                np.testing.assert_allclose(out, ref.numpy(), rtol=1e-4, atol=1e-5, equal_nan=False)
                if i < 3:
                    np.testing.assert_array_equal(out.argmax(1), ref.argmax(1).numpy())
                maxima[i] = max(maxima[i], np.abs(ref.numpy()-out).max())
    return dict(zip(OUTPUTS, maxima.tolist()))


def export_onnx(checkpoint=None, output=None, extra_batches=()):
    checkpoint = Path(checkpoint or Config.CHECKPOINT)
    labels = json.loads(Path(Config.LABEL_MAP).read_text())
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if state.get("quick_test") or ("features" in state and
            (state["features"] not in (FEATURE_VERSION, PAIRED_VERSION) or state.get("label_map") != labels)):
        raise ValueError("Smoke or incompatible checkpoint")
    if state.get("features") == PAIRED_VERSION:
        validate_norm(state["normalization"])
    model = HybridModel(len(labels), width_mult=Config.WIDTH_MULT)
    model.load_state_dict(state["model_state_dict"])
    model.eval()
    if output is None:
        root = Path(Config.OUTPUT_DIR) / "exports"
        root.mkdir(parents=True, exist_ok=True)
        output = Path(tempfile.mkdtemp(dir=root, prefix="fp32-")) / "agriglide.onnx"
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() or Path(str(output)+".data").exists():
        raise FileExistsError(output)
    rng = torch.Generator().manual_seed(42)
    batches = [(torch.randn(n,3,224,224,generator=rng), torch.rand(n,78,generator=rng))
               for n in (2,1)]
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        candidate = Path(temp) / output.name
        batch = torch.export.Dim("batch", min=1, max=32)
        torch.onnx.export(model, batches[0], str(candidate), opset_version=18, dynamo=True,
                          external_data=False, input_names=["image","features"], output_names=OUTPUTS,
                          dynamic_shapes=({0:batch}, {0:batch}))
        maxima = verify(model, candidate, batches + list(extra_batches))
        metadata = dict(checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                        features=state.get("features","legacy-known-crop"), label_map=labels,
                        normalization=state.get("normalization"), max_absolute_error=maxima, rtol=1e-4, atol=1e-5, experimental=True)
        with Path(str(output)+".json").open("x") as f:
            json.dump(metadata, f, indent=2)
        output.hardlink_to(candidate)
    print("Verified", output, maxima)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint")
    parser.add_argument("--output")
    export_onnx(**vars(parser.parse_args()))
