# AGRI-GLIDE inference and telemetry

Use a single Uvicorn worker. Each process loads two models, uses four
Torch threads and keeps its own last 64 prediction results. SQLite writes
to a separate local file. Inference is offline after setup. No training
data, optimizer restoration, ONNX export or pretrained downloads are needed.

## Private assets

Get the C12/A18 directory from the operator over a trusted channel. The
source checkout alone cannot start the ML service. On a machine already
holding the selected files, reproduce the directory with
`python -m scripts.build_inference_bundle ../AGRI_GLIDE_INFERENCE_C12_A18`.
The builder requires a new destination outside the checkout.

From a fresh clone, verify all files before copying. The server reads the
normalization, disease classes and training medians from epoch 18, checks the
source label map and uses the CropNet transform in cropnet/experiments.py.
The bundle includes readable copies of these settings for inspection.

```bash
bundle="$(realpath ../AGRI_GLIDE_INFERENCE_C12_A18)"
(
  set -eu
  cd "$bundle"
  sha256sum -c SHA256SUMS
) && (
  set -eu
  cmp config/healthy-v4.json "$bundle/config/healthy-v4.json"
  cmp artifacts/models/label_map.json "$bundle/artifacts/models/label_map.json"
  mkdir -p artifacts/runs
  cp -rn "$bundle/artifacts/runs/." artifacts/runs/
  sha256sum -c <(grep '  artifacts/runs/' "$bundle/SHA256SUMS")
)
```

Use Bash. Stop on any mismatch. Existing checkpoints are never overwritten.
Startup also checks both checkpoint digests against inference/automatic.py.

## Raspberry Pi 5 ARM64

Use [64-bit Raspberry Pi OS](https://www.raspberrypi.com/software/operating-systems/)
with a native Python 3.12 virtual environment matching the development
interpreter where possible. Check `uname -m` for aarch64 and
`python3 -c 'import platform,sqlite3; print(platform.architecture(), sqlite3.sqlite_version)'`
for a 64-bit interpreter with SQLite. Use a fresh environment on the target.
The laptop runtime, CPU lock and torchvision pin are specific to the laptop.
The ranges in requirements-inference.txt are candidate constraints.
No ARM64 build has been certified.

Check the [Torch and torchvision compatibility table](https://github.com/pytorch/vision#installation)
for the target Python version. On the Pi or a matching ARM64 system with
the same Python ABI and OS, resolve CPU wheels before going offline.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip download --only-binary=:all: -d ../arm64-wheels -r requirements-inference.txt
python -m pip install --no-index --find-links ../arm64-wheels -r requirements-inference.txt
python -m pip check
python -c 'import cv2, skimage, torch, torchvision; print(torch.__version__, torchvision.__version__, torch.version.cuda)'
```

If resolution fails, check wheel availability for the OS, Python ABI and
architecture. Choose a supported interpreter and matching Torch pair using
the [official installer](https://pytorch.org/get-started/locally/).
Require CPU packages and a successful import before proceeding. Record the
validated Pi versions with `python -m pip freeze > ../pi-arm64.lock`.
Provision cooling, writable persistent storage for SQLite and its WAL,
and verify memory, temperatures and latency under sustained load.

## Start and verify

On the existing laptop use the existing interpreter directly. On a fresh
desktop resolve requirements-inference.txt for its native platform first.
Run from the repository root after installing the assets.

```bash
.venv/bin/python -m uvicorn server.app:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/ and inspect /health for CPU, four threads,
CropNet C epoch 12 and AGRINet epoch 18. Compare the same development
leaf on laptop and target, including crop rankings, corrected selection,
features, disease scores and rejection behavior. Avoid reserved test data.
Use [the sensor guide](SENSOR_API.md) to configure device keys, LAN access,
retention and the separate simulator. Keep the live database out of Git.

For focused regression tests, in a separate development environment with
pytest and the HTTP client required by FastAPI TestClient, run

```bash
AGRIGLIDE_SENSOR_DB="$(mktemp -d)/checks.sqlite3" python -m pytest -q \
  tests/test_automatic.py tests/test_gate.py tests/test_server.py tests/test_sensors.py
```

Other historical tests may require private split inventories, development
data or legacy weights. Audit reports describe earlier runs and refer to
local evidence outside the deployment checkout.
