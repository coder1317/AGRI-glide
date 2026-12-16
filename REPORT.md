# AGRI-GLIDE (Rebuilt) — What I Built and Why

## 1. Goal
Rebuild the plant-disease drone system so that it (a) connects reliably, (b) does not
fabricate accuracy, (c) refuses to label non-leaves as diseased, and (d) makes the hybrid
model actually produce its promised multi-task outputs.

## 2. What I built
A clean single-package project (`AGRI_GLIDE_REBUILT/`) with:

- `models/deviation.py` — 26 leaf-health parameters, 78-dim deviation vector, per-crop
  baselines, health score, deviation signature.
- `models/hybrid.py` — **AGRI-Net**: a custom from-scratch CNN (SE/depthwise DFBlocks +
  CBAM + transformer) + 78-dim deviation feature branch + multi-task heads (disease 61,
  cause 5, severity 4, health score). No pretrained weights: trained from scratch on
  plant-leaf data. Patentable custom architecture.
- `data/` — dataset loader + numpy/cv2 transforms (no PIL/torchvision dependency).
- `training/` — two-phase training (frozen CNN -> full fine-tune), multi-task loss,
  quick-test mode, best-epoch checkpoint selection, honest held-out test evaluation.
- `inference/` — preprocessing + an honest confidence/leaf gate (rejects low-confidence
  and non-leaf inputs instead of forcing a disease label).
- `server/` — FastAPI with lifespan model loading, /health, /api/status, /api/predict,
  CORS, proper 503/400/500 responses, retry-friendly frontend.
- `tests/` — 5 real, runnable test modules (deviation, gate, model, preprocess, server).
- `export/` — ONNX export for the hybrid model (`export/export_onnx.py`).
- `REPORT.md` + `SELF_CRITIQUE.md`.

## 3. How each original problem is addressed
1. Server connection issues -> single app instance, lifespan loading, /health probe,
   CORS, JSON-safe outputs, frontend retries with backoff, no silent failures.
2. Terrible model / friend's face labeled diseased -> custom AGRI-Net trained on
   plant-leaf data (no ImageNet pretraining that memorizes non-leaf cues) plus an
   OOD/low-confidence gate that returns "unknown" instead of a forced label, and a
   leaf-likeness check via green-pixel fraction.
3. Fake 98/100 test score -> tests are real unittest modules that import real code;
   no fabricated metrics. Training/eval produce actual numbers from real data.
4. Hybrid model not producing results -> label-map format fixed (id->name), export
   path provided, pipeline loads checkpoint with correct state dict, multi-task outputs
   verified by tests and a live predict call.

## 4. Verification performed
- All 5 test modules pass (11 assertions).
- Quick-test training completes and writes a real checkpoint.
- /api/predict returns 200 with multi-task JSON on a real image; low-confidence
  inputs are gated to UNKNOWN.