#!/bin/bash
# Run from the Pi checkout. Never replace previously deployed checkpoints.
set -euo pipefail
cd "$(dirname "$0")/.."
bundle="${1:-$HOME/AGRI_GLIDE_INFERENCE_C12_A18}"
(
    cd "$bundle"
    sha256sum --strict -c SHA256SUMS
    for file in config/healthy-v4.json artifacts/models/label_map.json preprocessing.json \
        artifacts/runs/post20/epoch18.pth artifacts/runs/cropnet-comparison/C/epoch12.pth
    do
        grep -Fxq "$(sha256sum "$file")" SHA256SUMS || {
            echo "Missing checksum for $file" >&2
            exit 1
        }
    done
)
cmp config/healthy-v4.json "$bundle/config/healthy-v4.json"
cmp artifacts/models/label_map.json "$bundle/artifacts/models/label_map.json"
for file in artifacts/runs/post20/epoch18.pth artifacts/runs/cropnet-comparison/C/epoch12.pth
do
    mkdir -p "$(dirname "$file")"
    cp -n "$bundle/$file" "$file"
    cmp "$bundle/$file" "$file"
done
sha256sum -c <(grep '  artifacts/runs/' "$bundle/SHA256SUMS")
if [[ ${AGRIGLIDE_ETHERNET:-0} == 1 ]]; then
    umask 077
    export AGRIGLIDE_CAMERA_KEY="${AGRIGLIDE_CAMERA_KEY:-$(cat .secrets/camera.key)}"
    export AGRIGLIDE_SENSOR_KEYS="${AGRIGLIDE_SENSOR_KEYS:-$(cat .secrets/sensors.json)}"
    exec .venv/bin/python -m server.pi
fi
: "${AGRIGLIDE_CAMERA_KEY:?Set AGRIGLIDE_CAMERA_KEY for local camera requests}"
exec .venv/bin/python -m uvicorn server.app:app --host 127.0.0.1 --port 8000 --workers 1 --no-proxy-headers
