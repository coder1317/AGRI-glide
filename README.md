# AGRI-GLIDE (Rebuilt)

Clean rebuild of the plant-disease drone system. See REPORT.md and SELF_CRITIQUE.md.

## Run
```
export PY=/snap/core24/2307/usr/bin/python3.12
export PYTHONPATH=/home/hari/.local/lib/python3.12/site-packages:/home/hari/.platformio/penv/lib/python3.12/site-packages:.
$PY -m unittest discover -s tests
$PY training/train.py --quick_test
$PY server/app.py   # http://127.0.0.1:8000
```

## Python
Use the 3.12 runtime with the .local site-packages (torch, fastapi, cv2, onnxruntime).