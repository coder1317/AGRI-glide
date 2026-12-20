# CropNet controlled comparison · December 20, 2026

**Recommend C, epoch 12, for a supervised laptop demonstration on December 22–23.** It identified 11,531 of 11,615 validation crops and gave the best downstream disease results among the three automatic approaches. Its extra median crop inference cost over B was 5.80 ms. Keep the existing manual picker available and ask the operator to confirm the suggestion. The dashboard has not been connected or changed.

**The 99.28% result measures crop identity.** With those predicted crops, AGRINet epoch 18 got 8,593 disease labels correct (73.98%). Correct supplied crops gave 8,655 (74.52%). The difference was 62 correct diagnoses, or 0.53 percentage points using unrounded scores.

[Selected C checkpoint](artifacts/runs/cropnet-comparison/C/epoch12.pth) · [Resource and integrity checks](artifacts/runs/cropnet-comparison/checks.json) · [Paired intervals](artifacts/runs/cropnet-comparison/intervals.json)

## Selection and validation

All comparisons use the **first highest validation macro F1** within each experiment. Ties do not reset patience. All completed epochs are preserved. B and C stopped after five consecutive completed epochs without a higher macro F1. The accuracy winner is retained separately. Percentages are image-weighted for accuracy and class-weighted equally for macro metrics.

| Experiment | Selected / completed | Accuracy | Macro precision | Macro recall | Macro F1 | Errors | Peak accuracy (epoch) |
|---|---:|---:|---:|---:|---:|---:|---:|
| A · Small linear | 5 / 5 | 97.43% | 96.94% | 97.31% | 97.10% | 299 | 97.61% (3) |
| B · Small MLP | 13 / 18 | 98.09% | 97.50% | 98.07% | 97.77% | 222 | 98.09% (13) |
| C · Large MLP | 12 / 17 | **99.28%** | **99.27%** | **99.04%** | **99.16%** | **84** | 99.30% (14) |

C epoch 14 had three more correct crop labels than epoch 12 but slightly lower macro F1 (99.14%). The selection rule favors balanced performance. C eliminated 138 net crop errors relative to B. A paired bootstrap of 6,337 validation groups (2,000 resamples, seed 42) puts C minus B at +0.83 to +1.55 percentage points of accuracy, +0.84 to +1.96 points of macro F1 and +0.31 to +0.91 points of downstream disease accuracy. B minus A also favored B for all three metrics. These descriptive intervals condition on selected checkpoints and this dataset. They omit selection bias, acquisition shifts and across-seed variation.

### Crop precision and recall

Each cell gives precision / recall in percent. All fifteen classes use identical ordering and labels across experiments. The full CSVs include support, prediction counts, correct counts and F1.

| Crop | Validation n | A P/R | B P/R | C P/R |
|---|---:|---:|---:|---:|
| Apple | 1164 | 96.42 / 97.08 | 98.59 / 96.13 | 99.48 / 98.45 |
| Blueberry | 272 | 92.39 / 98.16 | 95.42 / 99.63 | 99.63 / 99.63 |
| Cherry | 527 | 100.00 / 96.58 | 99.43 / 99.62 | 99.81 / 99.43 |
| Corn | 1097 | 99.18 / 99.45 | 99.19 / 99.91 | 99.91 / 100.00 |
| Cotton | 240 | 90.72 / 89.58 | 90.36 / 93.75 | 97.45 / 95.42 |
| Grape | 1083 | 99.17 / 99.35 | 96.42 / 99.54 | 99.72 / 99.91 |
| Mango | 599 | 100.00 / 99.00 | 99.50 / 99.67 | 100.00 / 99.83 |
| Peach | 535 | 96.39 / 99.81 | 96.21 / 99.63 | 97.44 / 99.63 |
| Bell pepper | 585 | 95.27 / 96.41 | 94.88 / 98.12 | 99.31 / 98.80 |
| Potato | 857 | 91.35 / 98.60 | 98.33 / 96.27 | 99.53 / 98.95 |
| Raspberry | 268 | 98.88 / 99.25 | 100.00 / 98.88 | 100.00 / 98.88 |
| Soybean | 303 | 99.66 / 97.03 | 96.79 / 99.67 | 99.67 / 99.01 |
| Strawberry | 540 | 99.24 / 97.22 | 99.62 / 95.93 | 100.00 / 99.07 |
| Tomato | 2751 | 98.80 / 96.15 | 99.05 / 98.22 | 98.99 / 99.53 |
| Wheat | 794 | 96.58 / 95.97 | 98.71 / 96.10 | 98.13 / 99.12 |

[Per-crop A](artifacts/runs/cropnet-comparison/eval-A/crop_classes.csv) · [B](artifacts/runs/cropnet-comparison/eval-B/crop_classes.csv) · [C](artifacts/runs/cropnet-comparison/eval-C/crop_classes.csv)<br>
[Count matrix A](artifacts/runs/cropnet-comparison/eval-A/crop_matrix.csv) · [B](artifacts/runs/cropnet-comparison/eval-B/crop_matrix.csv) · [C](artifacts/runs/cropnet-comparison/eval-C/crop_matrix.csv)

![Actual crop rows and predicted crop columns for each of the three models](artifacts/runs/cropnet-comparison/confusion.png)

A confused 55 tomatoes for potatoes. B's largest directional error was wheat → cotton (21). C confused cotton → wheat and apple → peach 11 times each, and potato → tomato eight times. All 11 cotton misses went to wheat. Cotton had C's lowest recall, 95.42% on 240 images. Maize had no missed examples in this validation set.

### Does visible disease affect crop identification?

| Actual leaf status | Images | Supported crops | A accuracy / F1 | B accuracy / F1 | C accuracy / F1 |
|---|---:|---:|---:|---:|---:|
| Healthy | 3,626 | 15 | 97.93 / 98.03 | 98.57 / 98.65 | 99.28 / 99.39 |
| Diseased | 7,989 | 12 | 97.20 / 96.51 | 97.87 / 97.11 | 99.27 / 98.88 |

These are crop percentages within each group, with macro F1 averaged over crops present as targets. Guesses outside that set still count as errors. Blueberry, raspberry and soybean have only healthy examples. Different crop mixes prevent a causal interpretation of the healthy/diseased gap. No health, severity or cause head was trained.

## Confidence and operator confirmation

| Model | Mean top score | Top-label ECE | NLL | Multiclass Brier | Coverage at 0.99 | Accuracy above cutoff |
|---|---:|---:|---:|---:|---:|---:|
| A | 97.20% | 0.34 pp | 0.0821 | 0.0391 | 75.29% | 99.87% |
| B | 98.85% | 0.87 pp | 0.0890 | 0.0304 | 92.99% | 99.60% |
| C | 99.61% | 0.45 pp | 0.0454 | 0.0124 | 97.62% | 99.70% |

Scores are uncalibrated softmax outputs. Expected calibration error uses 15 equal-width bins weighted by count. NLL is mean negative log probability in nats. Brier sums squared probability errors over 15 classes per image before averaging. Lower is better on all three measures. A has the lowest binned ECE. C scores best on NLL and Brier, yet its mean confidence exceeds accuracy. Aggregate calibration can conceal crop-specific errors.

The cutoff is a sensitivity analysis before AGRINet gates. At 0.99, C would auto-select 11,339 leaves, ask for 276 confirmations and still make 34 high-score crop mistakes. Exact disease accuracy on the accepted subset was 74.46% versus 74.70% with correct metadata on the same subset. Assuming perfect manual correction below the threshold yields 74.28% overall. Even at 0.999, 22 wrong crops remain. These numbers do not establish a safe operating threshold. Confirm all crop suggestions at the stand. Before autonomous use, fit calibration on separate groups, check a predefined acceptable error rate per crop on independent groups, and evaluate unfamiliar crops, non-leaves and field images.

[Cutoff sweep A](artifacts/runs/cropnet-comparison/eval-A/coverage.csv) · [B](artifacts/runs/cropnet-comparison/eval-B/coverage.csv) · [C](artifacts/runs/cropnet-comparison/eval-C/coverage.csv) · [C reliability bins](artifacts/runs/cropnet-comparison/eval-C/reliability.csv)

## End-to-end comparison with AGRINet epoch 18

| Crop supplied to AGRINet | Exact hits | Accuracy | Macro F1 | Healthy/diseased accuracy | Gate coverage | Accuracy if accepted | Wrong crop inputs accepted |
|---|---:|---:|---:|---:|---:|---:|---:|
| Known reference | 8,655 | 74.52% | 66.32% | 95.38% | 73.30% | 85.53% | 0 |
| A | 8,468 | 72.91% | 64.67% | 94.88% | 73.88% | 83.31% | 234 / 299 |
| B | 8,521 | 73.36% | 65.21% | 95.17% | 73.54% | 84.00% | 166 / 222 |
| C | 8,593 | 73.98% | 65.76% | 95.14% | 73.28% | 84.95% | 55 / 84 |

The first four result columns include all 11,615 images. Disease targets are 56 joint crop-condition labels. Binary status comes from collapsing those labels. The final columns simulate unchanged image quality/green checks, crop agreement and the 0.45 disease score gate. No CropNet rejection or manual correction was applied here. With C the gates accepted 8,512 cases including 7,231 correct, versus 8,514 including 7,282 correct with known crops. **A mistaken crop can pass both stages.** The deviation reference itself influences the reported disease crop.

The replay verified the hashes of the archived validation tensors and epoch 18 weights, aligned row paths and target indices, reused only the crop-independent visual embedding and raw RGB measurements, cleared the four derived slots, and rebuilt all crop-dependent inputs with each predicted crop. It ran the frozen numerical branch and fusion heads again. Correct metadata reproduced all baseline top labels. In the [direct RGB checks](artifacts/runs/cropnet-comparison/replay_check.json), 35 calls per model included all crops, 15 wrong predictions and five quality failures. The original pipeline agreed on gate decisions and on labels where run. Maximum disease probability difference was below 0.000002. These are internal validation results, without browser or camera testing.

[Full metrics A](artifacts/runs/cropnet-comparison/eval-A/summary.json) · [B](artifacts/runs/cropnet-comparison/eval-B/summary.json) · [C](artifacts/runs/cropnet-comparison/eval-C/summary.json) · [Known disease matrix](artifacts/runs/cropnet-comparison/eval-C/known/confusion.csv) · [C disease matrix](artifacts/runs/cropnet-comparison/eval-C/predicted/confusion.csv)

## CPU, memory and disk

Intel Core i5-1145G7, Linux x86-64, CPU FP32. Sequential jobs were restricted to four logical CPUs, four Torch threads, one OpenCV thread, one OpenBLAS thread and zero loader workers. Times include interpreter startup and thermal pauses to approximately half a second. Inference used separate processes and the same 220 validation leaves per model. All single-image top labels matched the batch predictions. The first 20 calls warmed up the models. Timed calls include RGB resizing, normalization, network and probability decoding. They exclude file reads, JPEG decoding, quality checks, AGRINet and the UI.

| Measure | A | B | C |
|---|---:|---:|---:|
| Parameters | 935,663 | 1,109,551 | 3,252,799 |
| State dict / training checkpoint MiB | 3.69 / 3.77 | 4.36 / 5.76 | 12.60 / 14.76 |
| Single image median / p95 ms | 4.91 / 8.36 | 4.99 / 8.13 | 10.79 / 18.46 |
| Inference process peak RSS MiB | 402 | 404 | 438 |
| Training process peak RSS MiB | 761 | 706 | 1,175 |
| Training wall time | 7m 03s | 3m 03s | 19m 59s |
| Highest sampled package temperature | 97°C | 91°C | 93°C |
| Cooling pauses, seconds | 37.6 | 1.5 | 12.5 |

The three successful training jobs took about **30m 05s** combined. A includes creating the Small caches. B reuses them and spent 179 seconds on its head and saves. Running B from scratch would require the Small extraction too. The first B launch stopped before optimization because a cache check assumed a linear head. Its log was retained. The corrected reader validates A's byte digests, partition, plan, row identity, dimensions through fresh tensor comparisons, finite values and targets. No A cache was regenerated.

Before C, a [512-training-image pilot](artifacts/runs/cropnet-comparison/pilot.json) processed 60.64 images/s with 585 MiB peak RSS and a zero embedding discrepancy. C's actual setup and independent extraction took 1,013 seconds, followed by 184 seconds of head training and saves. The two cache pairs occupy about 145 MiB (shared A/B) and 241 MiB (C). At least 18.5 GiB disk and 3.2 GiB RAM remained available in the sampled training logs. RSS includes imported libraries and the benchmark harness, not just the model.

The monitor sampled the CPU package about every 0.5 seconds. It paused jobs at or above 90°C and resumed at or below 81°C. Peaks exceeded 90°C, particularly in A, but no consecutive training samples were at or above 90°C. Shorter excursions between samples cannot be ruled out. Improve cooling before longer training. Timings include any cooling delay inside a measured call. [A log](artifacts/runs/cropnet-comparison/A.csv) · [B log](artifacts/runs/cropnet-comparison/B.csv) · [C log](artifacts/runs/cropnet-comparison/C.csv)

**Pi 5 assessment.** C is the accuracy choice for the laptop. B is the first Pi benchmark candidate because it roughly halves measured laptop crop latency and uses about one third of C's weight storage. A is smallest and had slightly better calibration by ECE. None has been run on ARM64 here. Test both B and C alongside AGRINet on the actual Pi with a bounded queue, measured capture-to-result latency, CPU temperature, power, throttling, memory and restart behavior before claiming deployment readiness.

## Controls, provenance and handoff

- Same pinned reconstructed 54,167 train / 11,615 validation images. Split membership follows the v1 manifests. No reserved images were read. Train and validation had no intersection in recorded group, family, near, exact, file or pixel hashes. Source backgrounds and related views can still make internal recognition easier. In particular wheat, cotton and mango each have a dedicated image source. No claim about unknown crops or independent farms follows.
- All use seed 42, batch eight, AdamW at 0.001 with 0.01 weight decay, ordinary cross entropy and deterministic CPU operations. Only classification heads trained. The 40 epoch snapshots retained identical pretrained backbone parameters and buffers, including batch normalization. Checkpoint histories, AdamW steps, links, class order and confusion counts were verified. Eight focused tests passed. The prior synthetic optimizer update test was excluded.
- A uses the existing 576 → 15 head and B uses 576 → 256 → 128 → 15. Both use Small ImageNet V1, 176 short side, 160 center crop. C uses Large ImageNet V2, 232 short side, 224 center crop, OpenCV bilinear resize, and 960 → 256 → 128 → 15. Both hidden layers in B and C have ReLU and 0.3 dropout. The comparisons change training budget between A and B, and backbone, pretraining recipe and resolution between B and C. They do not isolate resolution alone.
- A's complete train and validation caches were reloaded and hashed. B reused those exact files. C wrote independent caches and verified disk round trips. Fresh embeddings for one image per crop plus the last row on each split matched exactly. [Cache checks](artifacts/runs/cropnet-comparison/verified.json)
- Commands were run from the repository root with AGRIGLIDE_DATA_DIR pointing to the original combined directory. The monitor ran cropnet.train --start for A, then cropnet.experiments with actions verify, B, pilot and C in order, followed by cropnet.compare and its --latency option for each winner. The comparison root is artifacts/runs/cropnet-comparison. Keep all existing results intact. A new reproduction requires a fresh root, the new A stdout in A.log and the verified Large weight file large.pth. The driver checks its SHA-256. No changes were made to AGRINet, the existing manual fallback or the dashboard.

### Local checkpoint use

| Model | Selected weights | SHA-256 |
|---|---|---|
| A | [epoch 5](artifacts/runs/cropnet-v1-cvp2regu/epoch05.pth) | `12349574adfa0590f33b3bd8b06f844b18c64c0271bfa77aef4c579b150d64e3` |
| B | [epoch 13](artifacts/runs/cropnet-comparison/B/epoch13.pth) | `28a89ef8bc76f0fd6167d44337a9b9c881c18e6808be078fdb517499cdd55285` |
| C | [epoch 12](artifacts/runs/cropnet-comparison/C/epoch12.pth) | `432c4ea8bd78107c16f57ed0862d71c384987736283e6836c8df789eecfcd2e5` |

For a separate rehearsal with one clear leaf, use the comparison loader for B and C. The original linear-only loader is for A. The following example returns a suggestion for review. The RGB array is the only model input.

```python
from pathlib import Path
import cv2
from cropnet.experiments import load
from cropnet.train import setup

setup()
model = load("C", Path("artifacts/runs/cropnet-comparison/C/epoch12.pth"))
rgb = cv2.cvtColor(cv2.imread("leaf.jpg"), cv2.COLOR_BGR2RGB)
print(model.predict(rgb))
```

At the exhibition, keep the original image for AGRINet and select the confirmed crop in the existing interface. If the leaf is unsupported or the operator cannot confirm it, show unknown. Keep the verified manual epoch 18 workflow available without CropNet. Do not use a closed-set score as proof that an unfamiliar species is supported.
