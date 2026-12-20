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

Keep server/static, server/templates and assets/hackathon/hero_leaf.jpg
in the checkout. The dashboard needs no frontend build or internet access.
Each browser origin stores its own theme and last 40 prediction reports.
Download important reports before switching hosts. Images and camera
credentials are excluded from local history.

On the **provisioned exhibition Pi**, use the [persistent service](#exhibition-pi).
Skip the manual and transient startup commands while that service is installed
and running.

On the existing laptop use the existing interpreter directly. On a fresh
desktop resolve requirements-inference.txt for its native platform first.
Run from the repository root after installing the assets.

```bash
.venv/bin/python -m uvicorn server.app:app --host 127.0.0.1 --port 8000 --workers 1 --no-proxy-headers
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
  tests/test_automatic.py tests/test_gate.py tests/test_server.py tests/test_sensors.py \
  tests/test_dashboard.py tests/test_camera.py tests/test_deviation.py
```

Other historical tests may require private split inventories, development
data or legacy weights. Audit reports describe earlier runs and refer to
local evidence outside the deployment checkout.

## Pi Hawkeye

### Camera dashboard over SSH

On a laptop, substitute the reachable Pi SSH account and hostname or IP.
Use the same tunnel over Ethernet or the exhibition hotspot.

```bash
ssh -N -L 127.0.0.1:8080:127.0.0.1:8000 user@pi-host
```

Open http://127.0.0.1:8080/ and enter the existing camera key in Live camera.
The page sends X-Camera-Key on same-origin loopback requests and drops the key
on disconnect or reload. Preview stops on navigation. Capture identifies the
crop and retrieves the matching JPEG with GET /api/v1/camera/still/{capture_id}
under the same authorization. Confirm or correct the species before analysis.
Retake if the quality gate rejects the image or the capture has expired.
Use a close-up of one leaf. Predictions can be incorrect even after acceptance.

### Manual loopback startup for a standalone Pi

From the Pi checkout with the inference environment installed, run in Bash.
The script checks the private bundle on every launch. It takes an optional
bundle directory and keeps the API on loopback. Use a separate terminal
with the same secret for requests. Keep the key private.

```bash
cd ~/AGRI-glide
umask 077
test -e .venv/camera.key || openssl rand -hex 32 > .venv/camera.key
export AGRIGLIDE_CAMERA_KEY="$(cat .venv/camera.key)"
bash scripts/start_pi.sh
```

Camera routes require a loopback peer and X-Camera-Key. They deny access
when the key is unset. Do not proxy them to the LAN. Sensor keys are separate.
The first camera request opens the device using ~/agriglide-camera/with-camera
and /usr/bin/python3. Stop other camera owners first. Shutdown releases it.

```bash
cd ~/AGRI-glide
url=http://127.0.0.1:8000/api/v1/camera
camera_request() {
    printf 'X-Camera-Key: %s\n' "$(cat .venv/camera.key)" | curl -sS -H @- "$@"
}
curl -sS http://127.0.0.1:8000/health
camera_request "$url/status"
camera_request "$url/preview" | ffplay -f mpjpeg -
camera_request -X POST "$url/capture"
```

Frame one leaf. Preview is 640×360 MJPEG. Capture focuses and encodes
1920×1080 JPEG at quality 95. Without a crop, the response is a gated
suggestion for review. Stop on UNKNOWN. Confirm or correct the species
using the returned ID, e.g. for an independently verified Apple leaf
`camera_request -X POST "$url/capture?capture_id=ID&crop=Apple"`.
Providing crop alone analyzes a fresh capture. Only the latest four
JPEGs stay in process memory. Restart or eviction invalidates the ID.
Autofocus failure returns 503. No camera image is written by the service.

## Direct Ethernet on the deployed Pi

The existing isolated .venv uses Python 3.13.5, torch 2.8.0+cpu and
torchvision 0.23.0. The deployed keys are in .secrets/camera.key and
.secrets/sensors.json (mode 0600). Keep these private and reuse them.
Use .secrets/camera.key in the camera_request helper above for this mode.
Sensor writes require a matching per-node key. Provision the ESP32 privately.
Use only on a trusted direct link because HTTP is unencrypted.

### Transient fallback only

Use this only without the persistent service. Start once with eth0
configured as 10.42.5.2. The transient user service
lasts for the lifetime of the user manager and does not auto-start at boot.

```bash
cd ~/AGRI-glide
systemd-run --user --unit=agriglide --collect --working-directory="$PWD" --setenv=AGRIGLIDE_ETHERNET=1 /bin/bash scripts/start_pi.sh
curl -fsS http://10.42.5.2:8000/health
```

Allow several seconds for the models to load before checking health.
Use `systemctl --user status agriglide` to inspect the running unit and
`systemctl --user stop agriglide` to release the camera and both ports.
One Uvicorn process listens on 127.0.0.1 and 10.42.5.2 only. Open
http://10.42.5.2:8000/ on the laptop. Camera calls require loopback
and the camera key even when forwarded headers are supplied.

### Standalone private link

For a standalone Pi with the private bundle and existing .secrets files,
you can select a configured private interface instead of the default
Ethernet address. Set AGRIGLIDE_LINK_ADDRESS to that interface's IPv4
address and run in the foreground.

```bash
AGRIGLIDE_ETHERNET=1 bash scripts/start_pi.sh
```

Open the chosen address on port 8000. This does not configure a hotspot.
Leave the override unset on the managed exhibition Pi. Its Ethernet socket
can bind before link-up, and the separate hotspot listener follows the
active NetworkManager profile. The override cannot select the managed AP
address when AGRIGLIDE_AP_UUID is configured.

## Reproducing the tested Pi environment

For the ARM64 Python 3.13.5 deployment, use requirements-pi-arm64.lock
in place of requirements-inference.txt in the wheel download and install
commands above. The tested Torch wheel reports package version 2.8.0
and runtime version 2.8.0+cpu. Verify torch.version.cuda is None.
Tests used pytest 9.2.0 and httpx 0.29.0 separately. Include
tests/test_camera.py and tests/test_deviation.py in the focused suite.

The source copies in deploy/hawkeye/ correspond to the two files in
~/agriglide-camera/. Keep the operational installation intact. On a new
Pi these files require a separately provisioned vendor/hawkeye/usr tree
under that directory and a working system Python camera installation
(python3-picamera2, python3-libcamera and python3-pil). The wrapper selects
the vendor libraries only for the camera child process. No driver binaries
or images are distributed here.

For a new Ethernet deployment, create .secrets with mode 0700 and use
umask 077. Store a private random camera token in .secrets/camera.key
and the per-node JSON mapping described in SENSOR_API.md in
.secrets/sensors.json. Reuse existing credentials on provisioned devices.

## Exhibition Pi

This setup supersedes the transient launcher on the exhibition device.

The installed system service agriglide-api runs scripts/start_pi.sh as
agri-glide, starts at boot and loads the existing private credentials.
Do not start a second user service. Use `systemctl status agriglide-api`
or `sudo systemctl restart agriglide-api`. See deploy/exhibition for
the helper and unit templates. The live Pi already has rendered copies.
Keep NetworkManager profiles and rendered files outside the repository.
After updating the checkout, restart the service between demonstrations
and verify /health and /static/dashboard.css on the selected address.
A restart clears the server prediction cache and pending camera captures.

To reproduce the files on another Pi with the same account and paths,
first provision the AGRI-GLIDE AP profile and a normal Wi-Fi client profile.
While connected to the normal client on wlan0, run from the checkout in
Bash. This only renders files in a private temporary directory.

```bash
(
  set -eu
  ap=$(nmcli -g connection.uuid connection show id AGRI-GLIDE)
  client=$(nmcli -g GENERAL.CON-UUID device show wlan0)
  [[ $ap =~ ^[0-9a-f-]{36}$ && $client =~ ^[0-9a-f-]{36}$ && $ap != "$client" ]]
  out=$(mktemp -d)
  cp -p deploy/exhibition/* "$out/"
  sed -i "s/@AP_UUID@/$ap/g;s/@CLIENT_UUID@/$client/g" "$out"/*
  echo "$out"
)
```

Install the rendered units under /etc/systemd/system, dnsmasq.conf under
/etc/agriglide, 90-agriglide under /etc/NetworkManager/dispatcher.d and
the two executable helpers under /usr/local/sbin. Use root ownership,
mode 0755 for executables and 0644 for units and dnsmasq.conf. Reload
systemd units and enable agriglide-api only. DHCP starts via the dispatcher.

From an Ethernet terminal on the Pi, use `sudo agriglide-password` to
set the AP secret privately. Enter a unique random 16–63 character
passphrase. Only run `sudo agriglide-mode exhibition` when ready to
disconnect Wi-Fi internet. The NetworkManager dispatcher starts dedicated
DHCP and restarts the API to add the AP address. Allow time for model
loading. Switching modes resets pending camera review IDs and predictions.

Join AGRI-GLIDE on 2.4 GHz with WPA2, choose to stay connected without
internet and check the assigned address (10.42.0.25–220). Use
`ssh agri-glide@10.42.0.1`, http://10.42.0.1:8000/ and /health.
Mitti OS uses that HTTP origin. ESP32 sends POST /api/v1/sensors/readings
with its original X-Device-Key. Check /api/v1/sensors/latest. No DNS
or Internet sharing is provided. Only admit trusted devices. The camera
remains restricted to authenticated loopback requests.

After physical verification use `sudo agriglide-mode enable-after-test`
to select AP autoconnect at priority 900. To disable AP autoconnect and
reconnect the original client use `sudo agriglide-mode normal` from
Ethernet. Check `nmcli device status`. If the original network is out of
range, connect another saved Wi-Fi profile with nmcli. Do not restart
NetworkManager or touch eth0.

To revert application startup after returning to normal mode, run
`sudo systemctl disable --now agriglide-api` and use the transient
systemd-run command above. The original listener source, transient unit,
NetworkManager files and firewall snapshot are backed up under
/var/backups/agriglide-pre-ap (root only). Keep these files private.
