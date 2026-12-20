# CropNet preparation · December 20, 2026

**Decision for December 22–23.** Keep the verified PyTorch epoch 18 demonstration on manual selection. CropNet is an independent candidate for suggesting the crop. Only bounded feasibility runs have occurred. There is no trained production CropNet, calibrated confidence threshold or automatic handoff yet.

## Dataset audit

[Audit implementation](cropnet/audit.py) · [Pinned development loader](cropnet/data.py) · [Original split methodology](dataset_manifests/v1/README.md)

V4 is a filter over reconstructed v1, with 15 crops and 56 underlying disease/healthy labels. The ordered crop IDs below match the v4 reference keys in the epoch 18 checkpoint. Each H/D pair is healthy / diseased. Groups count related-image components across active partitions. They need not be independent plants.

| ID | Exact AGRINet crop | Train H/D | Validation H/D | Reserved H/D | Images | Groups |
|---:|---|---:|---:|---:|---:|---:|
| 0 | Apple | 1400/4036 | 300/864 | 300/863 | 7763 | 2984 |
| 1 | Blueberry | 1272/0 | 272/0 | 272/0 | 1816 | 1231 |
| 2 | Cherry_(including_sour) | 1278/1178 | 274/253 | 274/252 | 3509 | 1828 |
| 3 | Corn_(maize) | 1301/3821 | 279/818 | 279/818 | 7316 | 3683 |
| 4 | Cotton | 268/842 | 58/182 | 58/181 | 1589 | 345 |
| 5 | Grape | 1184/3872 | 254/829 | 254/829 | 7222 | 3867 |
| 6 | Mango | 350/2434 | 75/524 | 75/521 | 3979 | 331 |
| 7 | Peach | 1210/1286 | 259/276 | 259/276 | 3566 | 2198 |
| 8 | Pepper,_bell | 1392/1339 | 298/287 | 298/287 | 3901 | 2141 |
| 9 | Potato | 1274/2714 | 275/582 | 275/582 | 5702 | 2024 |
| 10 | Raspberry | 1246/0 | 268/0 | 267/0 | 1781 | 371 |
| 11 | Soybean | 1416/0 | 303/0 | 303/0 | 2022 | 2022 |
| 12 | Strawberry | 1276/1242 | 274/266 | 274/266 | 3598 | 1520 |
| 13 | Tomato | 1346/11488 | 289/2462 | 288/2462 | 18335 | 12779 |
| 14 | Wheat | 690/3012 | 148/646 | 148/643 | 5287 | 4943 |
| | **Total** | **16903/37264** | **3626/7989** | **3624/7980** | **77386** | **42267** |

The 54,167 / 11,615 / 11,604 split is unchanged. Across eligible rows, 24,153 are healthy and 53,233 diseased. Exclusions are Rice (2,412 / 516 / 516), Orange (1,407 / 302 / 301) and Squash (1,216 / 260 / 260). Their five disease classes lack healthy reference rows. Unsupported crops require an explicit unsupported response.

The structural audit checked manifest digests, path membership, class mapping, group isolation and duplicate constraints across the original manifests. Reserved information was limited to structural integrity and counts. CropNet development never decoded, cached, predicted or tuned on the reserved partition. V1 assigns split by manifest membership. The first path component is only an old storage location. Train and validation read their own pinned manifests. Each decoded image must match its recorded SHA-256. The smoke runs checked only sampled bytes, not all file contents. No new split, deduplication, label changes or image writes occurred.

### Risks that matter for the demonstration

- Tomato accounts for 12,834 training rows (23.69%) versus 1,110 cotton rows, an 11.56× ratio. Select by macro F1 with per-crop recall review. Retain the accuracy winner separately. Begin with ordinary cross entropy so any later balancing comparison has a clear baseline.
- Blueberry, raspberry and soybean contain only healthy leaves. A correct crop label cannot establish disease recognition there. A symptom pattern can also act as an unintended crop cue.
- NewAug contributes 46,571 of 54,167 training images. Cotton, mango and wheat each have their own source. Source-specific backgrounds, framing, watermarks and resolution can reveal label information through pixels. Mango's 3,979 images represent only 331 groups. Related views reduce effective sample size.
- 213 training and 60 validation wheat images exceed 3:1 aspect ratio. Center crops can discard leaf shape. Inspect these errors separately. Before relying on field performance, test new backgrounds, occlusions, lighting, crop varieties and phone/camera images across independent plants. Compare central leaf and border-only views as diagnostics.
- Existing group checks cover recorded relationships. They cannot exclude missed duplicates, previous ImageNet exposure, or all shared acquisition conditions. The v1 test set already served in the AGRINet audit. Use fresh data for independent system confirmation.

## Implementation

[Model](cropnet/model.py) · [CPU trainer](cropnet/train.py) · [Tests](tests/test_cropnet.py)

The backbone uses torchvision MobileNetV3-Small IMAGENET1K_V1 with a verified cached weight digest. Global pooling gives 576 features. The original classifier is replaced with one 576 → 15 linear layer. There are 927,008 frozen and 8,655 trainable parameters. Batch normalization stays in evaluation mode even under model.train(). The trainer checks every frozen parameter and buffer against a snapshot after each epoch.

The RGB transform preserves aspect ratio, resizes the short side to 176, center-crops 160 × 160, scales to [0,1] and applies ImageNet channel means (0.485, 0.456, 0.406) and standard deviations (0.229, 0.224, 0.225). The model receives only pixels or their embeddings. The metadata supplies targets, sample lookup and integrity checks. There is no disease, filename, source or crop input at inference.

Training uses CPU FP32, four Torch threads, one OpenCV thread, zero loader workers, batches of eight, seed 42, deterministic operations, AdamW at 0.001 with 0.01 weight decay and ordinary cross entropy. Each epoch has a deterministic shuffle. One fixed view per image enables feature reuse. This intentionally omits random augmentation. Any new backbone, preprocessing, augmentation or fine-tuning experiment needs its own cache version and fresh run.

Each run has separate train.pt and validation.pt files with ordered row identity, labels, split, preprocessing version, libraries and model settings. A guard rejects test data, mismatched caches and smoke-to-production resume. Checkpoints include all model weights, optimizer state, Torch RNG, label order, plan and history. Independent epoch01.pth through epoch05.pth snapshots are read-only. Atomic hard links latest.pth, best_macro_f1.pth and best_accuracy.pth select completed snapshots. First winner survives ties. One writer per run. Resume rebuilds links from the latest contiguous epoch and restarts an incomplete epoch or unfinished partition cache. A complete cache assumes the original source bytes remain immutable.

## Commands

The existing project .venv gained only torchvision 0.29.2+cpu, matching Torch 2.14.0+cpu. The additional pin is in requirements-cropnet.txt. For rebuilding this x86 CPU environment install it from the PyTorch CPU index alongside the existing CPU lock. ARM64 compatibility is unverified.

Run from the repository root. The exact full command below is for later authorization only. It creates a new isolated directory under artifacts/runs and prints the path.

```bash
export AGRIGLIDE_DATA_DIR=/path/to/dataset/combined
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m cropnet.train --start
```

To resume, retain those exports and replace RUN_ID with the actual printed suffix.

```bash
.venv/bin/python -m cropnet.train --resume artifacts/runs/cropnet-v1-RUN_ID
```

Audit, tests and bounded benchmark can be repeated independently with the same exports.

```bash
.venv/bin/python -m cropnet.audit
.venv/bin/python -m pytest -q tests/test_cropnet.py
.venv/bin/python -m cropnet.train --smoke
```

## CPU benchmark and verification

Intel Core i5-1145G7, Linux x86-64, 7 GiB visible RAM. Three isolated two-epoch smoke runs used the same 512 training and 128 validation examples sampled without replacement. Timings start after interpreter imports and use locally cached ImageNet weights.

| Run | Cache seconds for 640 images | Images/s | Two cached head epochs incl. saves | Peak RSS MiB |
|---|---:|---:|---:|---:|
| [First](artifacts/runs/cropnet-smoke-s8zzrr6x/benchmark.json) | 3.79 | 169 | 0.076 s | 558.1 |
| [Repeat](artifacts/runs/cropnet-smoke-pmlvjn_y/benchmark.json) | 3.25 | 197 | 0.065 s | 559.0 |
| [Final](artifacts/runs/cropnet-smoke-zu54rvnj/benchmark.json) | 3.06 | 209 | 0.062 s | 560.2 |

**Projected five-epoch runtime is about 5½–7 minutes. Budget 10–15 minutes for rehearsal planning.** Scaling the two partition times separately gives about 315–388 seconds for first extraction. Scaling the two head epochs by 5/2 and 54,167/512 gives roughly 16–20 seconds. Without caching, five extraction passes alone would take approximately 26–32 minutes at the same rates. This is a projection. Sustained CPU heat, concurrent programs, filesystem cache and the full image mix can change it.

Smoke cache size was 1,484,882 bytes and one checkpoint was 3,949,709 bytes. Full FP32 features and int64 labels need approximately 145 MiB across both partitions. Five snapshots add about 19 MiB with hard-linked aliases. Reserve at least 250 MiB of disk per run. Peak smoke RSS plus the additional cache payload suggests about 705 MiB before larger metadata and transient allocations. Allow 1–1.5 GiB of available RAM. Full peak memory is unmeasured.

- All three histories matched exactly, with head weight change norm 2.6297. Two repeats also matched tensor-for-tensor on both partition caches and all model weights. The frozen parameter and batch normalization checks passed.
- Smoke validation reached 98/128 correct and 68.04% macro F1 after two epochs. This tiny repeatable check is unsuitable for setting thresholds, estimating production accuracy or selecting a deployable model. The production loader refuses smoke files.
- In a separate check of the smoke model, all 128 single-image RGB predictions agreed with the cached predictions. Maximum probability difference was 4.77×10⁻⁷. Median / p95 latency was 6.25 / 8.39 ms for 120 warmed RGB calls, excluding decode, gates and AGRINet. All 15 identifiers matched the preserved epoch 18 references.
- Regression result was 51 passed, including five CropNet tests covering mapping, leakage, gradient updates, BN state, checkpoint reload, deterministic recovery, split guards and winner ties. Three existing AGRINet optimization tests were excluded and one existing ONNX shared-axis warning remained. The original audit evidence and checkpoint checksums passed.

## Integration plan after training

1. **Upload and quality.** Apply existing file size, decode, resolution, blur, brightness and green checks. Request a new image for poor quality or several overlapping leaves. Keep the original decoded RGB image for both networks.
2. **Crop suggestion.** Use CropNet.load on the verified production checkpoint and call predict(rgb). The output contains a proposed crop and all raw softmax scores. Model input is a single uint8 RGB array. Keep the 160-square view separate from AGRINet's existing 224-square preprocessing.
3. **Calibrate and decide.** After training, compare the macro F1 and accuracy winners on validation. Within validation, split by related-image group and crop for calibration and policy assessment, or use group-wise cross-fitting. Fit temperature scaling on held-aside logits, assess reliability, NLL and calibration error. Sweep top score and top-two margin, optionally entropy. Plot coverage versus conditional error with group-bootstrap intervals per crop. Choose the highest coverage satisfying an agreed error ceiling on independent policy checks. Keep rare or unreliable crops manual. No numerical threshold is justified yet.
4. **Manual fallback.** Show the proposed crop for confirmation until the policy passes. Always allow correction, unsupported species and unknown. Low confidence, disagreement or out-of-scope images must not silently select a baseline. A 15-way classifier can assign high confidence to unseen crops. Evaluate independent unsupported and non-leaf examples.
5. **Known-crop handoff.** Supply the accepted or corrected canonical name with the original RGB image to InferencePipeline bound to the preserved post20/epoch18.pth. Recompute the crop-specific v4 vector on any correction. Retain the current AGRINet gates. Prior validation found 92.39% of wrong-reference trials followed the wrong crop. Agreement between the networks cannot certify the crop.
6. **Future display.** Show image quality, suggested crop, selected crop and its source, uncertainty/confirmation status, accepted disease or unknown, deviation context and separate timings. Keep untrained auxiliary heads hidden. No dashboard changes are part of this preparation.

### Evaluation before enabling automatic selection

Use the same validation leaves for paired comparisons. Report crop accuracy, macro F1, all 15 recalls, confusion counts and performance by source, health status and crop. Report automatic coverage as accepted / eligible, conditional crop accuracy as correct / accepted, manual intervention rate and unsupported false acceptance. Separate quality rejection from crop uncertainty and disease rejection.

Compare the known-crop epoch 18 baseline (74.52% exact validation accuracy, 66.32% macro F1) with forced predicted crops, accepted-only automatic decisions and an explicitly identified manual-correction scenario. Also compare both models on the same accepted subset. Count rejects separately and report correct automatic diagnoses divided by all eligible images. Include binary errors, per-crop degradation and uncertainty from paired group resampling.

For the exhibition keep the manual workflow available offline. Before deployment collect fresh leaves from separate plants and sites with verified crops and disease labels, including unfamiliar crops and difficult lighting. Freeze all thresholds before evaluating those examples. Repeat correctness, RAM, latency, temperature, power and camera tests on the Pi 5 under sustained load. The laptop benchmark provides no Pi timing guarantee.
