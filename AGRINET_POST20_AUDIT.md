# AGRINet post-training audit · 20 December 2026

**Decision for December 22–23** — Use epoch 18 in PyTorch for a supervised, offline demonstration with one clear leaf and a crop supplied by the operator. Keep the existing rejection gates. Defer autonomous crop recognition, airborne diagnosis, Pi deployment claims and ONNX substitution.

## Reserved test result

**8,635 correct out of 11,604 eligible leaves (74.41%).** Macro F1 was 65.34%, down 0.98 points from validation. This is exact classification among 56 crop-condition labels given the correct crop. A binary decision is much easier. Of 2,969 exact-label mistakes, 2,411 preserved the healthy/diseased status.

| Average | Precision | Recall | F1 |
|---|---:|---:|---:|
| Macro | 68.68% | 67.32% | 65.34% |
| Support-weighted | 75.20% | 74.41% | 72.77% |
| Micro | 74.41% | 74.41% | 74.41% |

Balanced accuracy equals macro recall. Each class contributes equally to the macro metrics. Undefined ratios count as zero. A 2,000-draw v1 group bootstrap (seed 42) gave descriptive 95% percentile intervals of 73.02–75.74% for accuracy and 62.36–66.68% for macro F1. Rare classes may be absent in a draw and still count as zero. These intervals cannot account for source bias or label errors.

[Per-class support, predictions, hits, precision, recall and F1](artifacts/runs/post20/test18/classes.csv) · [56 × 56 count matrix](artifacts/runs/post20/test18/confusion.csv) · [Labelled heatmap](artifacts/runs/post20/test18/confusion.png) · [Directional errors](artifacts/runs/post20/test18/confusions.csv) · [Crop breakdown](artifacts/runs/post20/test18/crops.csv) · [Full metrics](artifacts/runs/post20/test18/summary.json)

### Where it fails

- Wheat black rust (0/47), Fusarium head blight (0/89) and leaf blight (0/31) were never predicted. Wheat blast reached only 2/87. All three zero-recall classes also failed on validation.
- The largest directional errors were maize gray leaf spot → northern leaf blight (162), grape black rot → Esca (139), apple scab → black rot (125) and healthy apple → apple scab (91).
- Exact accuracy varied substantially by crop. Wheat scored 42.86%, tomato 55.38% and cotton 56.07%. Cherry scored 98.67%, strawberry 98.33%, peach 96.07% and potato 92.53%. Crop-specific label sets differ in size and difficulty. Blueberry, raspberry and soybean have only healthy examples, making their perfect results uninformative for disease detection.

### Healthy versus diseased

These results collapse the predicted and true disease labels. The neural health regression, cause and severity outputs had no supervision in this run. Never show them as validated measurements.

| Actual ↓ / predicted → | Healthy | Diseased | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Healthy | 3,366 | 258 | 3,624 | 91.82% | 92.88% | 92.35% |
| Diseased | 300 | 7,680 | 7,980 | 96.75% | 96.24% | 96.49% |

Binary accuracy was **95.19%** (group interval 94.51–95.80%), macro F1 94.42%. With disease positive, specificity was 92.88%. There were 300 missed diseased leaves and 258 false alarms. Removing 842 images from the three healthy-only crops reduced accuracy to 94.82% and specificity to 90.73%. [Binary results](artifacts/runs/post20/test18/health.csv)

### What a visitor would see

Replaying the existing image quality/green check, crop agreement and 0.45 confidence threshold on the same test pass gave the following estimates. These are batch-based gate calculations, not a browser traffic test. The API has additional upload checks.

| Outcome | Images | Share of eligible |
|---|---:|---:|
| Accepted, correct | 7,193 | 61.99% |
| Accepted, incorrect | 1,192 | 10.27% |
| Unknown | 3,219 | 27.74% |

Coverage was **72.26%**. Accuracy among the 8,385 accepted predictions was **85.78%**. Rejections comprised 410 quality/green failures, 5 crop conflicts and 2,804 low scores. There were 27 accepted errors with scores of at least 90%. Softmax confidence is uncalibrated. Do not advertise accepted-only accuracy without coverage. [Per-class acceptance](artifacts/runs/post20/test18/gates.csv)

## Checkpoint recovery and selection

Audit base `54b86f9` on `agrinet-stabilization`. The working tree was initially clean. The [local evidence folder](artifacts/runs/post20/README.md) contains the [original hashes](artifacts/runs/post20/originals.sha256), [preserved hashes](artifacts/runs/post20/copies.sha256), [checkpoint checks](artifacts/runs/post20/inventory.log) and [selection recorded before test scoring](artifacts/runs/post20/selection.json). All original files stayed in place. The archive holds independent read-only copies deduplicated by SHA-256 on the same drive. Make a second backup on other storage before travel.

I located 14 v4 checkpoint files across the run directories, plus the legacy rebuilt checkpoint and two older checkpoints in the adjacent AGRI_GLIDE_1 project. Those three older files and the two historical ONNX exports are preserved separately from v4 selection. The existing validation.pt files contain tensors from evaluation, not recoverable networks.

| Epoch | Recoverable state | Source under artifacts/runs/known-v4-ofhxijio |
|---|---|---|
| 4 | Inference only | Original best and -audit/epoch4.pth |
| 5 | Resume, weights extractable | Original latest and -audit/epoch5.pth |
| 10 | Inference and resume | -epoch10, -to10 and -to15 copies |
| 15 | Inference and resume | -to20/epoch15.pth and epoch15-resume.pth |
| 18 | Inference only | -to20/best.pth |
| 20 | Resume, weights extractable | -to20/latest.pth |

No recoverable snapshots found for 1–3, 6–9, 11–14, 16–17 or 19. The -to15 folder ends at 10. The trainer replaces latest and saves best only for strictly higher macro F1, with a separate epoch 15 snapshot. Epoch 19 therefore has metrics only. A history entry cannot reconstruct predictions. Future runs should also retain an accuracy winner and the last few completed epochs.

All eight distinct v4 checkpoint payloads passed strict model loading, finite tensor checks and comparison to the current v4 contract. Matching inference and resume versions gave identical weight fingerprints. All four recovery states restored AdamW and Torch RNG, with zero offset and partial loss, matching history prefixes, 116 finite optimizer states and 13,542 steps per completed epoch (270,840 at epoch 20). No update was performed. The serving pipeline rejects resume-only files.

**Selected file** [epoch18.pth](artifacts/runs/post20/epoch18.pth)<br>
SHA-256 `2b62a5211fbe277de2aef025a25edd262e813b3b77224c1066e603382cc754d2`

### Validation comparison

The original selection rule maximizes unweighted mean class F1 across 56 classes. It limits dominance by high-support classes. The held-out test played no role. Epoch 18 beat 19 by only 0.0652 percentage points of macro F1 while losing 0.6715 points of accuracy. The evidence cannot establish statistical superiority over 19. The following percentages precede rejection gates.

| Epoch | Accuracy | Macro precision | Macro recall | Macro F1 | Weighted F1 | Binary accuracy | Evidence |
|---|---:|---:|---:|---:|---:|---:|---|
| 18 | 74.52 | 69.94 | 68.31 | **66.32** | 72.62 | 95.38 | 8,655 correct, replay |
| 19 | **75.19** | — | — | 66.25 | — | — | Training history only |
| 20 | 73.36 | 69.21 | 67.15 | 64.01 | 70.62 | **96.13** | 8,521 correct, replay |

Both replays matched logged accuracy and F1 exactly on the same 11,615 images. A paired bootstrap over 6,337 related-image groups puts the epoch 20 minus 18 difference at −2.20 to +0.03 points for accuracy and −4.80 to −0.43 for macro F1 (95% percentile, 2,000 draws, seed 42). This describes sample variation within this dataset. It excludes selection bias and training variance. The last epoch alone does not prove overfitting. [Validation details](artifacts/runs/post20/validation.json) · [Epoch 18 classes](artifacts/runs/post20/val18/classes.csv) · [Epoch 20 classes](artifacts/runs/post20/val20/classes.csv)

## Experimental scope

The v1 manifests define membership regardless of old directory names. The integrity check verified manifest checksums, path and label consistency, group separation and recorded duplicate constraints. Eligible validation bytes were checked by SHA-256. Eligible test files were also checked against decoded pixel hashes. No refitting or augmentation was used. The full v1 set has 59,202 train, 12,693 validation and 12,681 test images. Known-crop v4 retains 54,167 / 11,615 / 11,604. The test exclusion comprises Rice 516, Orange 301 and Squash 260, covering five classes without healthy training references. No performance claim covers them.

The reserved v1 set was held out for this run according to the training code and run records. Its 11,604 eligible images represent 6,345 groups. Of these images, 8,042 reside in the former train tree, 1,716 in former validation and 1,846 in former test. The team used this broader collection in earlier work. Historical access cannot be ruled out. This is an internal holdout with related sources, imperfect labels and possible residual near-duplicates. It is now consumed. Do not tune against these results. A future confirmatory test needs fresh data.

All principal metrics assume perfect crop metadata from dataset organization. A user must supply that crop independently. Test rows range from 31 to 303 examples per class. The numbers count images, so related views can carry extra weight. See the [v1 provenance review](dataset_manifests/v1/README.md) for wheat label quarantine, source shortcuts and limited independent groups.

## Does the deviation engine contribute?

The checkpoint specifies rgb-known-v4 with healthy statistics fitted from 16,903 healthy train rows. Loader and inference share the 224-square RGB crop. The image stream uses train normalization. The numerical stream uses the original RGB crop. It combines 26 current values, 26 crop medians and 26 signed differences scaled by absolute difference plus max(1.4826 × MAD, 0.01). Slots 9, 10, 12 and 15 of the current block also encode absolute color departures or their mean. All 26 signed channels varied in validation.

The controlled probes reuse identical images, cached visual embeddings, frozen epoch 18 weights, class ordering and evaluation mode. Recombining unchanged inputs reproduced every top prediction. Within-crop permutations use seed 42 and preserve crop identity and the marginal distribution of the shuffled block.

| Validation input | Accuracy % | Macro F1 % | Changed predictions |
|---|---:|---:|---:|
| Full v4 | 74.52 | 66.32 | 0 |
| Zero signed block only | 39.18 | 24.17 | 6,981 |
| Also zero the four derived current values | 38.76 | 24.16 | 7,007 |
| Shuffle signed block within crop | 39.72 | 34.23 | 6,552 |
| Shuffle entire numerical vector within crop | 31.16 | 25.80 | 7,730 |
| Retain only 22 primitive measurements | 4.08 | 0.91 | 11,172 |
| Zero all numerical inputs | 2.36 | 0.08 | 11,377 |

**The model relies heavily on signed deviations.** Removing just that block changed 60.10% of predictions while predicted crop still matched on 96.37%. Accuracy fell 35.33 points and macro F1 fell 42.15 points. Paired group-bootstrap 95% intervals for the changes are −37.30 to −33.36 and −43.73 to −39.03 points respectively. The within-crop shuffle supports a role for image-specific information beyond a constant crop code.

Zeroing creates unfamiliar combinations. Shuffling breaks consistency between image and features. Signed departures are deterministic given the measurements and crop statistics. These probes cannot measure the incremental benefit over an independently trained baseline. The all-zero case still runs the numerical network and its learned normalization. It is not an image-only classifier. After the exhibition, compare matched training runs with identical crop access, seeds, splits and budgets for primitive measurements plus references, full deviations and an image-only control. No such training occurred here.

## Can AGRINet identify the crop automatically?

There is no separate crop head. Only 7 of 11,615 full validation predictions crossed crop boundaries with the correct reference supplied. This is circular evidence for automatic identification. Recomputing features with each of the 14 wrong references per image changed 160,650 of 162,610 predictions (98.79%). The prediction followed the wrong crop in 150,240 cases (92.39%). Even the mismatch gate can therefore miss an incorrect selection.

For a label-free validation probe, clear all four derived slots, rebuild features for every candidate from the same image primitives, reuse the visual embedding and sum each candidate's softmax probability over its own disease classes. Choose the candidate with largest mass. The actual crop enters scoring and consistency checks only. This yielded **22.81% crop accuracy, 8.31% crop macro F1 and 13.62% exact disease accuracy** using the chosen pass's unrestricted top prediction. Always choosing the largest validation crop would give 23.68% crop accuracy. [Crop confusion matrix](artifacts/runs/post20/crop_probe.csv)

Probabilities across differently conditioned passes are not calibrated for crop selection. This test rules out recommending this heuristic. It does not rule out visual crop learning. For future work, predict crop from RGB before selecting a reference, compare a frozen visual embedding classifier with a dedicated crop head, and measure top-1, per-crop recall, abstentions, unseen crops and downstream errors on source- and farm-separated examples. Keep an operator override. Multiple leaves require a separate localization step.

## ONNX conversion

The existing exporter rejects v4, so an isolated audit script loaded the exact selected file and exported self-contained FP32 opset 18 graphs. Both passed ONNX structural checking. The network takes normalized images and 78-value vectors. Decoding, reference computation and gates remain external. Historical graphs were left unchanged.

The same inputs went to CPU PyTorch and ONNX Runtime. Probes covered the first eligible validation image of every class in batches of four, 14 of them repeated singly, and seeded synthetic batches of two and one. All three classification heads agreed on every argmax. The latter two and the health score are untrained and useful only for checking conversion.

| Output | Max absolute error, 70 real presentations | Max absolute error, 3 synthetic |
|---|---:|---:|
| Disease | 0.00034833 | 0.00029421 |
| Cause | 0.00005174 | 0.00003499 |
| Severity | 0.00007242 | 0.00007692 |
| Health | 0.00001025 | 0.00000465 |

**Strict numerical equivalence failed.** At rtol 1e−4 and atol 1e−5, 512 of 3,920 real disease logits and 24 of 168 synthetic disease logits exceeded tolerance. Maximum real disease probability difference was 0.00002104. Disabling exporter and runtime graph optimizations did not resolve the discrepancy. Its source remains undetermined. Agreement on this sample cannot guarantee borderline gate decisions. Keep both graphs diagnostic-only. Compare intermediate layer outputs and CPU kernels before requalification. [Optimized probe](artifacts/runs/post20/epoch18-diagnostic-only.onnx.json) · [Unoptimized probe](artifacts/runs/post20/epoch18-unoptimized-diagnostic-only.onnx.json)

## Single-image performance and Pi 5 readiness

The actual PyTorch pipeline ran on an Intel i5-1145G7 x86-64 CPU with 7 GiB visible memory, Python 3.12.14 and Torch 2.14.0+cpu. Separate Linux processes used one OpenCV thread and either one or four Torch threads. Each sampled the same 100 quality-passing validation images in seeded random order, skipping 3 early rejections. A preflight hook verified exactly one forward per image and exact equality to loader image tensors and feature vectors. The timed pass followed preflight and 10 additional warm-ups.

| Threads | Load ms | Network median / p95 ms | Pipeline median / p95 ms | Peak process RSS MiB |
|---|---:|---:|---:|---:|
| [1](artifacts/runs/post20/benchmark-1.json) | 71.6 | 35.06 / 49.84 | 46.26 / 63.00 | 350.4 |
| [4](artifacts/runs/post20/benchmark-4.json) | 77.1 | 23.05 / 39.05 | 34.25 / 51.66 | 346.0 |

At four threads, median decode was 0.40 ms, quality and preprocessing 1.28 ms, feature extraction 9.30 ms and postprocessing 0.13 ms. Medians need not add. Wall time begins with encoded bytes in memory and ends with the returned dictionary. Disk, capture, HTTP, UI and startup imports are excluded. Peak RSS uses Linux getrusage and includes imports, validation metadata and sample buffers. RSS after imports was about 253 MiB and after model loading about 301 MiB. The checkpoint occupies 21.38 MiB. Measurements are short-run and workload specific. The laptop package sensor reached 94°C during the audit.

**Pi 5 status — suitable for bench testing only.** The host footprint makes a single worker worth testing on the intended 8 GB board. No ARM64 execution, dependency installation, Pi latency, power, thermal, camera or sustained reliability measurement is established. The CPU lock contains a specific Torch build. The ONNX graph alone cannot replace the Torch-dependent preprocessing and serving path.

1. On the actual 64-bit Pi, resolve and record compatible Python, Torch, NumPy, OpenCV and scikit-image builds. Verify the checkpoint digest offline. Compare tensors, logits, accepted labels and unknown responses against the laptop on the same stored fixtures.
2. Benchmark cold start, warm median and p95, peak RSS, temperature, throttling and dropped captures with 1, 2 and 4 threads. Run the complete camera workflow for at least the intended demo duration. Test bad frames, disconnection, restart and disk pressure.
3. Use bounded queues and small single-leaf regions. A 64 MP RGB buffer alone is about 192 MB, and the pipeline rejects decoded images above 4096² pixels. The API caps uploads at 10 MiB. Check focus and lesion detail at the intended distance. Keep inference independent of flight control.

## December 22–23 operating plan

**December 21 rehearsal.** Copy the verified checkpoint and sample fixtures to independent storage. Use a fresh terminal on the tested laptop, keep the existing dashboard files unchanged and start only when ready. The environment setting applies to this process. Without an explicit selection the default can load the legacy model.

```bash
AGRIGLIDE_CHECKPOINT="$PWD/artifacts/runs/post20/epoch18.pth" \
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 \
.venv/bin/python -m uvicorn server.app:app --host 127.0.0.1 --port 8000
```

Confirm the page says rgb-known-v4 and Epoch 18, the status endpoint reports 56 classes and the picker offers 15 crops. Check a clear leaf, an unknown result, missing crop and an unsupported crop. Use the archived epoch 10 file from PROJECT_CONTEXT section 40 only as a labelled fallback. No running service was repointed.

**At the stand.** Present a known single leaf and select the actual crop. Use validation examples with documented labels, including a rejection and a failure, and identify any live examples as unverified. Do not use the reserved test set as a demo gallery. Explain that the model can confuse similar disease patterns even with high confidence. A direct handler check accepted apple scab as black rot and rejected another scab image at 0.35 confidence. Keep a printed confusion matrix and offline examples available. Show the aircraft and computer vision capabilities separately. Avoid claims about field diagnosis, autonomous crop detection, severity, health percentages, causes, treatments or onboard speed.

**After the exhibition.** Review wheat and tomato errors with domain experts, collect same-label data from independent farms and cameras, evaluate missing and wrong crops, and compare matched ablations before further claims. Freeze future selection criteria and preserve both accuracy and macro F1 winners. Resolve numerical drift before quantization.

## Verification record

The non-training suite passed 46 tests with 3 weight-update tests deselected and one ONNX shared-axis warning. The suite's separate export fixture does not certify this checkpoint. The direct epoch 18 handler check exercised load, missing and unsupported crop responses, acceptance and rejection. It did not test a live browser. One PNG emitted an ICC profile warning. All eligible samples decoded and matched their recorded hashes. Independent recomputation from the saved tables reproduced the class, aggregate and binary results and the test confusion matrix matched saved logits.

[Local reproduction notes](artifacts/runs/post20/README.md) · [Validation script](scripts/post20_validation.py) · [Locked test evaluator](scripts/post20_test.py) · [Conversion probe](scripts/post20_export.py) · [Benchmark](scripts/post20_benchmark.py)

Only audit tooling, evidence, this report and project context were added or updated. No additional training, original checkpoint replacement, dashboard edit, deployment or GitHub push occurred.
