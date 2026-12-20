# AGRI-GLIDE — Complete Project Context and Development Roadmap

> This document provides persistent project context for Codex CLI.
> Read this document completely before modifying the project.
> Verify findings against the current repository before implementing fixes.

---

# 1. Project Identity

Project Name: AGRI-GLIDE
AI Model Name: AGRINet
Project Type: Precision Agriculture and Autonomous Agricultural Monitoring
Development Stage: Functional drone prototype and initial AI development
Repository: https://github.com/coder1317/AGRI-glide
Previously audited commit: bea7363
Primary Development Assistant: Codex CLI
Previous Development Assistant: OpenCode

AGRI-GLIDE is a student-developed agricultural monitoring system combining
a custom-built drone, onboard edge computing, computer vision, deep learning
and ground-based environmental sensing.

The project is being developed as a college engineering project, with plans
to apply for institutional funding for further development.

The development team has experience building drones from scratch.

The primary concern is software reliability, model validity and successful
deployment on embedded hardware.

Approximately 70% of the project's practical functionality depends on
the successful operation of its software and AI pipeline.

The project owner wants to avoid unnecessary rewrites and preserve existing
engineering work wherever practical.

---

# 2. Core Project Objectives

The system is intended to:

1. Capture high-resolution agricultural imagery.
2. Identify crops and individual leaves.
3. Detect visible plant diseases.
4. Estimate disease severity.
5. Identify potential disease causes.
6. Calculate crop health indicators.
7. Identify abnormal vegetation characteristics.
8. Process agricultural imagery onboard the drone.
9. Minimize dependence on internet connectivity.
10. Integrate environmental measurements in future development.
11. Generate useful agricultural monitoring reports.
12. Provide explainable agricultural observations.
13. Operate reliably under real agricultural field conditions.

These are intended capabilities. Their implementation and accuracy must
be verified individually.

---

# 3. Overall System Architecture

The project consists of two primary physical blocks.

## Block A — Drone and Onboard Edge Computing

Responsible for:

- Flight operations
- Aerial image acquisition
- Image processing
- Leaf detection
- Disease classification
- Deviation analysis
- Local data storage
- AI inference
- Agricultural reporting

## Block B — Ground Sensor Node

Responsible for:

- Soil moisture monitoring
- Soil pH monitoring
- Ambient temperature monitoring
- Relative humidity monitoring
- Environmental data collection
- Future agricultural decision support

The ground sensor node is a planned extension.

The immediate development priority is Block A, particularly AGRINet
and its deployment pipeline.

Do not introduce unnecessary dependencies on Block B during the current
development phase.

---

# 4. Drone Hardware Configuration

| Component | Specification |
|---|---|
| Frame | ZD550 |
| Configuration | Quadcopter |
| Motors | 5010 series, 750 KV |
| Propellers | Approximately 13 inches |
| Battery | 6S 8000 mAh LiPo |
| Flight Controller | Pixhawk 2.4.8 |
| Edge Computer | Raspberry Pi 5 |
| RAM | 8 GB |
| Camera | Arducam Hawkeye 64 MP Autofocus |
| All-Up Weight | Approximately 2.2 kg |
| Construction | Fully custom-built |
| Flight Status | Built and undergoing testing |

Exact propeller pitch, ESC specifications, power distribution,
camera interface and electrical compatibility require confirmation.

Do not assume propulsion compatibility from the listed specifications.

The project team also has access to two older 6S 16000 mAh batteries
from its college drone laboratory. They are separate inventory items
and are not established as approved flight batteries for this project.

## Important Safety Requirement

The experimental AI and image processing software must remain isolated
from safety-critical flight control.

A failure of the Raspberry Pi, camera, inference process or communication
system must not compromise the flight controller's independent operation.

Do not modify Pixhawk firmware, flight parameters, arming behaviour,
flight modes or autonomous flight actions without explicit authorization.

---

# 5. Ground Sensor Node Architecture

Planned hardware:

| Component | Purpose |
|---|---|
| ESP32 | Main microcontroller |
| Capacitive soil moisture sensor | Soil moisture measurement |
| Soil pH sensor | Soil acidity measurement |
| DHT sensor | Temperature and humidity |
| LoRa module | Proposed long-range communication |

LoRa is under consideration and has not been finalized.

The ground node will initially use rule-based decision-making.

A machine learning model may be developed after sufficient real-world,
time-aligned environmental data has been collected.

Potential future decisions include:

- Crop growth feasibility
- Irrigation recommendations
- Environmental stress identification
- Harvest readiness assessment
- Spoilage risk assessment
- Disease-favouring environmental condition identification

These decisions require agricultural validation.

Do not directly integrate unverified environmental measurements into the
current AGRINet model.

Keep ground sensor functionality modular.

---

# 6. Original Agricultural Monitoring Concept

The original project used RGB image processing and HSV segmentation
to calculate a vegetation coverage indicator.

Original formula:

VHI = (Number of Green Pixels / Total Pixels) × 100

This metric measures green pixel coverage.

It should be described as a green vegetation coverage indicator unless
validated as a broader measure of vegetation health.

It is not equivalent to NDVI, and it should not be confused with
established satellite-based Vegetation Health Index methods.

The project has subsequently evolved into a more advanced hybrid AI
architecture called AGRINet.

Traditional image processing remains relevant as an interpretable
supporting component.

---

# 7. AGRINet — Core AI Architecture

AGRINet is intended to be a custom hybrid neural network combining:

- Convolutional Neural Networks
- Depthwise separable convolutions
- Channel attention
- Spatial attention
- Transformer-based feature processing
- Numerical leaf feature extraction
- Crop-specific healthy baselines
- Deviation analysis
- Multi-task learning

The original design intends to train the architecture from scratch
without pretrained weights.

Do not replace the architecture with an unrelated pretrained classifier
without discussing the engineering and research implications with
the project owner.

Pretrained architectures may be evaluated separately as comparative
baselines.

## 7.1 Architecture Overview

```text
                 Agricultural Image
                         |
                         v
              Leaf Detection / Cropping
                         |
                         v
                 224 × 224 RGB Image
                         |
             +-----------+-----------+
             |                       |
             v                       v
       Visual Branch           Numerical Branch
             |                       |
       Custom CNN              26 Raw Features
             |                       |
       SE Attention            Healthy Baseline
             |                       |
       CBAM Attention          Deviation Engine
             |                       |
       Transformer             78-Dimensional Vector
             |                       |
       256-D Embedding         64-D Embedding
             |                       |
             +-----------+-----------+
                         |
                         v
                  Feature Fusion
                         |
                         v
                Multi-Task Prediction
                         |
        +----------+-----+------+----------+
        |          |            |          |
     Disease     Cause       Severity    Health
```

Some stages in this diagram remain planned functionality.

Verify the actual implementation before claiming end-to-end support.

---

# 8. Visual Branch

The visual branch is intended to extract:

- Leaf colour characteristics
- Disease lesions
- Texture differences
- Discolouration
- Spatial abnormalities
- Necrotic regions
- Disease-related visual patterns
- Relationships between distant image regions

Existing architecture includes:

- Depthwise separable convolutions
- DFBlocks
- Squeeze-and-Excitation mechanisms
- CBAM attention
- Multihead attention
- Transformer block
- Feature embedding

Primary implementation:

models/hybrid.py

Expected image input:

[B, 3, 224, 224]

Expected visual embedding:

[B, 256]

The branch is intended to learn useful visual features during training.

---

# 9. Numerical Branch and Deviation Engine

The deviation engine is a central research component of AGRINet.

Its purpose is to provide the neural network with explicit, interpretable
information about how a leaf differs from a healthy reference.

Primary implementation:

models/deviation.py

The engine extracts 26 numerical parameters.

## 9.1 Current Feature List

| Index | Parameter |
|---:|---|
| 0 | Mean Hue |
| 1 | Hue Standard Deviation |
| 2 | Mean Saturation |
| 3 | Mean Value |
| 4 | Hue Peak |
| 5 | Saturation Drop |
| 6 | Lightness L* |
| 7 | Green-Red a* |
| 8 | Blue-Yellow b* |
| 9 | a* Deviation |
| 10 | b* Deviation |
| 11 | Excess Green |
| 12 | Excess Green Deviation |
| 13 | Normalized Difference Index |
| 14 | Red-Green Ratio |
| 15 | Disease CDI |
| 16 | GLCM Contrast |
| 17 | GLCM Correlation |
| 18 | GLCM Energy |
| 19 | GLCM Homogeneity |
| 20 | GLCM Entropy |
| 21 | LBP Uniform Ratio |
| 22 | LBP Entropy |
| 23 | Lesion Coverage |
| 24 | Lesion Count |
| 25 | Mean Lesion Size |

The extractor uses RGB imagery.

Do not describe RGB-based indices as near-infrared vegetation indices.

## 9.2 Feature Vector

The numerical branch receives:

26 current measurements
+ 26 healthy baseline values
+ 26 deviation values

Total = 78 features.

Expected input tensor:

[B, 78]

Original proposed dense architecture:

78 → 256 → 128 → 64

Verify actual dimensions against models/hybrid.py.

## 9.3 Deviation Calculation

The original design documentation proposed:

D_i = (X_i - B_i) / (B_i + epsilon)

Where:

- X_i represents the current measurement.
- B_i represents the healthy reference.
- epsilon prevents division by zero.

The audited implementation primarily uses clipped absolute differences:

D_i = clip(X_i - B_i, -1, 1)

Some derived features use relative differences separately.

This discrepancy must be reviewed scientifically.

Do not blindly replace one formula with the other.

Evaluate:

- Numerical stability
- Zero-valued baselines
- Negative-valued features
- Feature distributions
- Sensitivity to lighting
- Crop-specific variation
- Consistent training and inference
- Effects on existing checkpoints

Any alteration of feature semantics requires a versioned preprocessing
contract and appropriate retraining or compatibility evaluation.

## 9.4 Healthy Baselines

Healthy baselines should be generated using healthy samples from the
training partition only.

Never use validation or test samples to calculate training baselines.

Store baseline metadata including:

- Crop type
- Dataset source
- Number of healthy samples
- Feature extraction version
- Baseline calculation method
- Creation date
- Training split identifier
- Statistical dispersion where available
- Missing feature policy

Avoid silently substituting zero vectors for missing baselines.

---

# 10. Current Model Outputs

The audited implementation contains four prediction heads.

| Head | Output |
|---|---|
| Disease | 61 classes |
| Cause | 5 categories |
| Severity | 4 categories |
| Health Score | Continuous value between 0 and 1 |

## Cause Categories

- Fungal
- Bacterial
- Viral
- Pest
- Environmental

Audit whether healthy samples require a separate healthy or
not-applicable cause category.

## Severity Categories

- Healthy
- Mild
- Moderate
- Severe

## Health Score

Currently intended to be represented as:

Health Percentage = Model Output × 100

The current training target contains a confirmed defect.

Do not present health scores as validated agricultural measurements.

---

# 11. Previous Architecture Documents

The project owner previously created the following documents:

1. Precision_Drone_Agricultural_Monitoring (1).pptx
2. AGRIGLIDE_Complete_Custom_Model.md
3. AGRINet_Consolidated_Architecture_and_Build_Guide.docx

There are differences between the original architectural specifications.

The Markdown specification describes:

- Disease classification
- Cause classification
- Severity classification
- Health regression

The consolidated Word specification describes:

- Disease classification
- Continuous severity estimation
- Deviation reconstruction

The audited GitHub implementation follows the four-output approach.

Do not silently merge conflicting design specifications.

Maintain the current four-head structure unless an alternative is
supported by experimental evidence and agreed with the project owner.

Unsupported heads may be disabled during initial training.

---

# 12. Dataset and Training Background

The original project specification described approximately:

- 83,000–85,000 images
- 61 disease classes
- Multiple crop types

The original documentation referred to 14 crop types.

The audited repository's label and baseline mappings indicate additional
crop categories.

Determine actual dataset statistics programmatically.

The dataset is not included in the reviewed GitHub repository.

The existing configuration supports:

AGRIGLIDE_DATA_DIR

The previous configuration contained an absolute Linux dataset path
specific to the project owner's computer.

Replace hardcoded machine-specific assumptions with portable configuration
where appropriate.

Before training:

1. Locate the actual dataset.
2. Verify folder structure.
3. Count samples per class.
4. Verify label mapping.
5. Inspect corrupted files.
6. Check duplicate images.
7. Check overlap between splits.
8. Verify source datasets.
9. Verify healthy baseline generation.
10. Establish reproducible training seeds.

---

# 13. Historical Training Results

The project owner reported approximately 83.5% accuracy after initial
two-phase training.

The GitHub artifacts from commit bea7363 recorded:

| Metric | Result |
|---|---:|
| Best validation accuracy | 83.0868% |
| Test accuracy | 82.7631% |
| Macro recall | 81.8303% |
| Test images | 13,007 |
| Disease classes | 61 |
| Recorded training device | CPU |

Training history available in the audited repository:

| Phase | Epoch | Validation Accuracy |
|---|---:|---:|
| 1 | 1 | 64.01% |
| 1 | 2 | 76.71% |
| 1 | 3 | 80.20% |
| 1 | 4 | 82.42% |
| 1 | 5 | 83.09% |
| 2 | 1 | 79.97% |
| 2 | 2 | 80.80% |
| 2 | 3 | 81.14% |

The owner recalled five epochs in each phase.

The reviewed repository contains five Phase 1 entries and three Phase 2
entries. Check whether additional local training logs exist.

These historical results must be treated as provisional.

They have not been independently reproduced using the original dataset.

Important defects affecting their interpretation are documented below.

---

# 14. Previous Technical Audit

A previous Codex session reviewed commit:

bea7363cfcb6a958540f48554e45f6c0f25d9576

The audit included:

- Source code inspection
- Repository structure inspection
- PyTorch checkpoint loading
- Numerical feature extraction
- Training log inspection
- Parameter initialization comparison
- ONNX Runtime execution
- Synthetic prediction comparisons
- Automated test execution
- Inference instrumentation

The full dataset was unavailable.

No actual Raspberry Pi execution was performed.

No drone camera testing was performed.

No GitHub repository modifications were made during the audit.

Reproduce these findings against the current code before applying fixes.

---

# 15. CRITICAL ISSUE 1 — Frozen Random Visual Branch

Priority: P0

Affected file:

training/train.py

The current Phase 1 training implementation freezes the visual branch.

```python
for p in model.cnn_branch.parameters():
    p.requires_grad = False
```

The model is initialized from scratch.

There are no established pretrained visual weights.

Freezing a randomly initialized visual branch prevents its learnable
parameters from being optimized during Phase 1.

Batch normalization running statistics may still change.

## Confirmed Experimental Finding

A fresh model was initialized with:

```python
torch.manual_seed(42)
```

Its parameters were compared with:

artifacts/models/best_model.pth

Results:

| Branch | Identical Parameter Tensors |
|---|---:|
| CNN, Attention and Transformer | 98/98 |
| Numerical Branch | 0/10 |
| Classification Heads | 0/14 |

The saved checkpoint retained the original learnable visual parameters.

Phase 2 enabled visual training, but its recorded validation accuracy did
not exceed the Phase 1 checkpoint.

Consequently, the saved best checkpoint retained the frozen visual branch.

## Required Investigation and Fix

- Confirm the checkpoint comparison locally.
- Review the two-phase training strategy.
- Ensure the visual branch receives gradients during from-scratch training.
- Verify all intended trainable parameters are in the optimizer.
- Monitor branch-specific gradient norms.
- Measure parameter updates after optimizer steps.
- Save separate best checkpoints per phase.
- Save the latest checkpoint independently.
- Preserve the original checkpoint.
- Compare visual-only and numerical-only performance.

Do not claim the current historical accuracy establishes learned visual
disease recognition.

---

# 16. CRITICAL ISSUE 2 — Crop Baseline Label Leakage

Priority: P0

Affected files:

- data/dataset.py
- inference/pipeline.py
- models/deviation.py

During training and evaluation, crop type is obtained from the correct
disease class.

```python
crop = cls_name.split('___')[0].lower()
```

The crop-specific healthy baseline is then selected.

During live inference:

```python
vec, health, sig = self.engine.process(img_rgb, "unknown")
```

The engine falls back to a zero vector for an unknown crop.

This creates a major training-inference distribution mismatch.

The evaluation pipeline receives crop identity derived from the target
label, while normal deployment does not.

This can indirectly reveal information about the disease label.

## Confirmed Synthetic Experiment

Identical synthetic input imagery was evaluated using different baselines.

| Baseline | Predicted Disease | Engine Health |
|---|---|---:|
| Tomato | Tomato mosaic virus | 81.7% |
| Unknown | Rice bacterial blight | 0% |

This experiment demonstrates sensitivity to baseline selection.

It does not measure real agricultural accuracy.

## Missing Crop Baselines

The audited repository lacked matching baselines for:

- Rice
- Orange
- Squash

## Required Fix

Choose and document an explicit deployment-compatible strategy.

Possible approaches:

1. Field crop type supplied as independently known metadata.
2. Independent crop identification model.
3. Carefully validated two-stage crop and disease classification.
4. Global training-only baseline with explicit missingness representation.
5. Image-only fallback model when crop identity is unavailable.

For an early prototype, explicitly supplied field crop metadata may be
the simplest solution when the field is known to contain one crop.

Do not derive deployment crop identity from ground-truth disease labels.

Evaluate known-crop and unknown-crop scenarios separately.

Never silently use an invalid zero baseline as a healthy reference.

---

# 17. CRITICAL ISSUE 3 — Broken Health Score Targets

Priority: P0

Affected files:

- models/deviation.py
- data/dataset.py
- training/losses.py

The extractor returns a temporary zero at feature index 15.

The deviation builder creates a copy of the raw array and calculates
the derived Disease CDI on that copy.

The dataset subsequently reads the unchanged original array:

```python
cdi = float(raw[15])
health = max(0.0, 1.0 - cdi)
```

Because raw[15] remains zero, every training sample receives a health
target of 1.0.

## Confirmed Experimental Finding

Three different synthetic images each produced a training target of:

1.0

The saved network typically returned approximately 99–100% health on
those samples.

## Required Fix

- Trace feature calculations and ownership.
- Establish a single authoritative calculation of derived features.
- Prevent stale values from being used.
- Add regression tests using multiple controlled inputs.
- Establish whether the health target represents a heuristic or a
  genuinely annotated agricultural measurement.

A corrected CDI-derived target remains a heuristic.

Training the network to reproduce a formula already present in its input
does not establish independent crop health estimation.

Consider initially disabling health regression while validating disease
classification.

---

# 18. CRITICAL ISSUE 4 — ONNX and PyTorch Disagreement

Priority: P0

Affected artifacts:

- artifacts/models/best_model.pth
- artifacts/models/agriglide.onnx
- artifacts/models/agriglide.onnx.data

Affected source:

export/export_onnx.py

The previous audit loaded PyTorch and ONNX Runtime and compared both
models using identical input tensors.

Audit environment included:

- PyTorch 2.8.0 CPU
- ONNX Runtime 1.32.0
- Python 3.12
- NumPy
- OpenCV

## Confirmed Experimental Results

| Output | Maximum Absolute Difference |
|---|---:|
| Disease logits | 5.059817 |
| Cause logits | 2.856990 |
| Severity logits | 2.431468 |
| Health output | 0.496619 |

Across six controlled input combinations, disease predictions disagreed
every time.

Example:

PyTorch:
Tomato mosaic virus

ONNX:
Rice brown spot

The output names were verified as:

- disease
- cause
- severity
- health_score

Possible causes include:

- Stale ONNX model
- Incorrect checkpoint used during export
- Incorrect external tensor data
- Export incompatibility
- Model version disagreement
- Unsupported operations
- Incorrect export configuration

The exact cause has not been established.

## Required Fix

- Preserve the old ONNX artifacts.
- Load the verified PyTorch checkpoint.
- Explicitly set evaluation mode.
- Export to a new versioned directory.
- Validate ONNX structure.
- Verify external tensor data.
- Compare all outputs using identical inputs.
- Compare predicted class IDs.
- Test multiple batch sizes when supported.
- Test real sample images and synthetic inputs.
- Record numerical tolerances.
- Reject exports that fail equivalence tests.

Suggested initial FP32 comparison:

```python
np.testing.assert_allclose(
    pytorch_output,
    onnx_output,
    rtol=1e-4,
    atol=1e-5
)
```

Adjust tolerances only with numerical justification.

Do not deploy the currently audited ONNX artifact as a verified
replacement for PyTorch.

---

# 19. CRITICAL ISSUE 5 — Severity Supervision

Priority: P0/P1

Current severity labels are derived from disease class mappings.

This means different images with the same disease may receive the same
severity label regardless of their visible severity.

This does not establish genuine per-image severity estimation.

## Required Investigation

- Inspect severity_map.json.
- Determine the source of each severity annotation.
- Determine if real per-image severity annotations exist.
- Identify whether severity is merely a disease-class attribute.
- Disable unsupported severity supervision where necessary.

Potential future approaches:

- Expert-labelled severity categories
- Lesion segmentation
- Diseased-area percentage
- Ordinal severity estimation
- Crop-specific severity calibration

Do not fabricate severity labels.

---

# 20. PERFORMANCE ISSUE — Duplicate Forward Pass

Priority: P1

Affected file:

inference/pipeline.py

The audited implementation executes:

```python
d, c, s, sc = self.model(img_t, feat_t)
```

It then executes:

```python
res = self.model.predict(
    img_t,
    feat_t,
    self.label_map,
    self.cause_map,
    self.severity_map
)
```

The model.predict method performs another forward pass.

Instrumentation confirmed two network forward executions for a single
prediction request.

## Required Fix

Perform one forward pass.

Separate:

1. Model execution
2. Output decoding
3. Confidence calculation
4. Gate evaluation
5. Result formatting

Measure:

- Image decoding time
- Image preprocessing time
- Feature extraction time
- Neural network time
- Postprocessing time
- Total application latency

Do not report neural network latency as total application latency.

---

# 21. TEST SUITE STATUS

Previous audit results:

14 passed
1 failed

Failing test:

tests/test_gate.py::test_leaf_accept

The test supplies a uniformly green image.

The image quality system rejects this image because it has practically
no texture and fails the blur/quality check.

Determine whether the test input or intended gate specification requires
correction.

Do not weaken image quality checks purely to make a test pass.

Additional tests are required for:

- Frozen parameter detection
- Numerical feature consistency
- Training-inference preprocessing parity
- Missing baseline behaviour
- Label leakage
- Nonconstant health targets
- Severity supervision validity
- Single-pass inference
- ONNX equivalence
- Corrupted image handling
- Empty image handling
- Invalid numerical inputs
- NaN and infinity rejection
- Checkpoint compatibility
- Model initialization failures
- Extreme image resolution
- Unknown crops
- Unknown diseases
- Out-of-distribution images

---

# 22. Additional Code Review Concerns

Review the following areas before production deployment.

## Data Loader

The existing dataset loader can substitute blank images for unreadable
files.

This may silently introduce misleading training samples.

Prefer explicit dataset validation, reporting and controlled exclusion
of corrupted samples.

## Class Balancing

The implementation uses weighted sampling and class-weighted loss.

Investigate whether the combined weighting overcompensates for minority
classes.

Compare:

- Unweighted baseline
- Weighted sampler only
- Weighted loss only
- Combined weighting

## Feature Extraction

Review:

- Excessive clipping
- Division by small values
- Sensitivity to lighting
- Inconsistent colour spaces
- Feature saturation
- Missing leaf masks
- Background contamination
- Green-only segmentation bias

The current segmentation fallback may treat an entire image as leaf
when insufficient green pixels are detected.

Investigate its effect on severely diseased leaves and non-leaf images.

## Cause Mapping

Verify whether cause categories are scientifically appropriate.

Healthy leaves should not automatically be assigned a disease cause.

Determine whether cause prediction adds information beyond disease
classification.

## Knowledge Base

Verify:

- Correct mapping between disease classes and knowledge base entries
- Missing entries
- Unsupported treatment claims
- Handling of uncertain predictions
- Prevention of misleading agricultural recommendations

Do not present uncertain disease classifications as definitive diagnoses.

---

# 23. Real-World Generalization

The existing training data appears primarily designed for leaf-level
classification.

The actual deployment environment involves aerial agricultural imagery.

These are different input distributions.

Potential differences include:

- Multiple leaves in one frame
- Overlapping vegetation
- Soil backgrounds
- Variable sunlight
- Shadows
- Motion blur
- Camera vibration
- Autofocus failures
- Different crop varieties
- Different leaf ages
- Small disease lesions
- Weather-related colour variation

High accuracy on controlled leaf datasets does not establish reliable
aerial disease recognition.

A separate field evaluation dataset is essential.

---

# 24. Proposed Three-Stage Vision Pipeline

The original project design proposed three stages.

## Stage 1 — Leaf or Plant Detection

Input:

Full-resolution agricultural image.

Output:

- Candidate leaf regions
- Bounding boxes or masks
- Crop identity where supported
- Detection confidence

A YOLO-based detector was originally considered.

The exact detector architecture is not finalized.

This functionality was not implemented in the previously audited
inference pipeline.

## Stage 2 — AGRINet Classification

Input:

- Individual leaf crop
- Valid numerical feature vector
- Independently available crop metadata where applicable

Output:

- Disease prediction
- Confidence
- Validated auxiliary outputs
- Deviation information

## Stage 3 — Affected Region Localization

Possible techniques:

- Grad-CAM
- Segmentation model
- Lesion segmentation head
- Disease area estimation

Grad-CAM is an attribution method and should not automatically be treated
as accurate lesion segmentation.

Localization was not implemented in the reviewed inference pipeline.

Do not claim all three stages are operational until independently tested.

---

# 25. Raspberry Pi 5 Deployment

Target:

Raspberry Pi 5 with 8 GB RAM.

The software has primarily been developed and tested on a computer.

Actual Raspberry Pi execution has not yet been established.

Do not assume that x86 compatibility guarantees ARM compatibility.

## Deployment Requirements

- 64-bit compatible operating system
- Compatible Python version
- ARM64-compatible dependencies
- Reproducible environment
- Controlled CPU thread usage
- Memory monitoring
- Temperature monitoring
- Active cooling where necessary
- Reliable power supply
- Graceful process recovery
- Offline inference support

## Deployment Formats to Compare

1. PyTorch FP32
2. ONNX Runtime FP32
3. ONNX quantized inference
4. TensorFlow Lite or LiteRT FP32
5. TensorFlow Lite or LiteRT INT8

The original target was INT8 TFLite deployment.

Do not assume it is the best runtime before benchmarking.

Transformer and attention operations may create export or runtime
compatibility challenges.

Prioritize correct FP32 results before optimization.

---

# 26. Arducam Hawkeye 64 MP Camera Integration

Camera:

Arducam Hawkeye 64 MP Autofocus.

Verify the exact camera model, driver support, kernel compatibility,
camera software stack and supported capture modes on the actual Pi.

Do not assume that every Raspberry Pi camera library supports the
specific sensor and autofocus implementation.

## Memory Considerations

Approximately 64 million pixels.

An uncompressed RGB uint8 image requires approximately:

64,000,000 × 3 = 192 MB

A float32 RGB representation requires approximately:

64,000,000 × 3 × 4 = 768 MB

This excludes additional intermediate buffers.

Operations such as LAB conversion, connected components, feature
extraction and floating-point processing may allocate substantial
additional memory.

## Required Design

- Keep full-resolution capture separate from inference.
- Use appropriately sized preview or detection images.
- Preserve high-resolution details for selected regions.
- Extract leaf regions before classification.
- Avoid full-resolution float32 copies when unnecessary.
- Avoid unbounded frame queues.
- Reuse buffers where practical.
- Monitor peak memory consumption.
- Retain original captures for later evaluation when appropriate.

Do not resize an entire 64 MP aerial scene directly to 224 × 224 and
assume individual disease lesions remain detectable.

Determine whether disease-level imaging is physically achievable from
the intended capture conditions using actual camera samples.

---

# 27. Recommended Software Architecture

Keep the existing repository understandable and maintainable.

The previous project became unnecessarily complicated, leading to a
rebuild through OpenCode.

The project owner explicitly wants to avoid a repeat of that situation.

Suggested logical separation:

```text
AGRI-GLIDE/
│
├── config/
├── models/
│   ├── hybrid.py
│   └── deviation.py
│
├── data/
│   ├── dataset.py
│   └── transforms.py
│
├── training/
│   ├── train.py
│   └── losses.py
│
├── inference/
│   ├── pipeline.py
│   └── gate.py
│
├── export/
│   └── export_onnx.py
│
├── server/
├── scripts/
├── tests/
├── artifacts/
├── knowledge_base/
└── PROJECT_CONTEXT.md
```

This represents the existing high-level structure.

Add modules only when they solve a real engineering problem.

Avoid introducing unnecessary frameworks, abstraction layers,
duplicate implementations, dashboards or documentation generators.

---

# 28. Fault Tolerance Requirements

The project owner is especially concerned about software failure
interrupting the entire project.

Design the system so individual components can fail independently.

## Camera Failure

- Report the error.
- Preserve previously captured images.
- Retry using bounded recovery logic.
- Avoid infinite restart loops.

## Model Failure

- Continue saving valid captured images where possible.
- Record failed inference requests.
- Preserve inputs for later processing.
- Return an explicit error or unknown result.

## Missing Baseline

- Do not silently invent healthy references.
- Return a meaningful status.
- Use a validated fallback only when available.

## Invalid Input

- Reject unreadable images.
- Reject invalid tensor shapes.
- Reject nonfinite numerical features.
- Avoid generating misleading predictions.

## Resource Exhaustion

- Bound image queues.
- Monitor available memory.
- Clean up temporary resources.
- Handle storage exhaustion.
- Avoid uncontrolled parallel inference.

## Flight Independence

The image processing application must remain independent of flight
stabilization and safety-critical control.

---

# 29. Required Experimental Studies

The project has research and funding objectives.

The effectiveness of the custom architecture must be demonstrated
through controlled experiments.

## Ablation Study

| Experiment | Architecture |
|---|---|
| A | CNN only |
| B | CNN + Attention |
| C | CNN + Attention + Transformer |
| D | Numerical branch only |
| E | CNN + Attention + Transformer + Deviation Engine |
| F | Full model without crop-specific baseline |

Keep comparison conditions consistent:

- Dataset split
- Training budget
- Image preprocessing
- Evaluation metrics
- Random seeds
- Hardware
- Augmentation policy

Measure:

- Accuracy
- Macro F1
- Balanced accuracy
- Per-class recall
- Per-class precision
- Confusion matrix
- Calibration
- Parameter count
- Model size
- Inference latency
- Peak RAM usage
- Field generalization
- Failure and rejection rates

Do not claim that the deviation engine improves performance until
comparative evidence exists.

---

# 30. Historical Low-Recall Classes

The audited evaluation summary identified several weak classes.

Examples:

| Class | Recall |
|---|---:|
| Apple Scab | 43.89% |
| Rice Leaf Smut | 52.97% |
| Tomato Early Blight | 40.62% |
| Tomato Late Blight | 53.24% |
| Wheat Common Root Rot | 46.24% |

Inspect the complete evaluation summary for additional classes.

Investigate:

- Class imbalance
- Incorrect labels
- Similar disease appearances
- Dataset source differences
- Duplicate samples
- Poor-quality images
- Background shortcuts
- Missing crop baselines

Do not perform repeated model selection using the final test set.

Reserve independent testing data for final evaluation.

---

# 31. Development Roadmap

## Phase 0 — Preserve Existing Work

- Inspect git status.
- Check current branch and latest commit.
- Identify uncommitted local modifications.
- Preserve existing checkpoints.
- Preserve ONNX artifacts.
- Preserve training logs.
- Preserve label mappings.
- Preserve healthy baselines.
- Create a separate stabilization branch when appropriate.

Recommended branch:

agrinet-stabilization

Do not overwrite main.

## Phase 1 — Reproduce Existing Bugs

- Run existing automated tests.
- Reproduce the frozen visual branch finding.
- Reproduce the health target defect.
- Reproduce crop baseline mismatch.
- Reproduce ONNX disagreement.
- Reproduce duplicate inference.
- Record results.

## Phase 2 — Correct Data and Training Logic

- Standardize feature extraction.
- Fix baseline selection.
- Prevent target-derived crop leakage.
- Correct health supervision.
- Validate severity supervision.
- Fix from-scratch visual training.
- Establish proper checkpoint selection.
- Improve dataset validation.
- Improve reproducibility.

## Phase 3 — Verify the Corrected Training Pipeline

- Run small CPU smoke tests.
- Confirm gradient flow.
- Confirm parameter changes.
- Overfit a small controlled dataset.
- Verify loss behaviour.
- Verify preprocessing consistency.
- Verify reproducible training.
- Check memory consumption.

## Phase 4 — Controlled Retraining

Begin full retraining only after the data and training pipeline passes
verification.

- Establish a disease-classification baseline.
- Compare image-only and numerical-only models.
- Train the hybrid architecture.
- Record independent metrics.
- Save best and latest checkpoints.
- Evaluate model calibration.
- Evaluate per-class performance.

Full training requires access to the local dataset and sufficient
compute resources.

Avoid starting long or expensive training runs without informing
the project owner.

## Phase 5 — Export and Runtime Validation

- Export the verified checkpoint.
- Validate ONNX numerical equivalence.
- Test quantization independently.
- Compare model outputs.
- Measure latency.
- Create a reproducible deployment package.

## Phase 6 — Raspberry Pi Validation

- Verify Python and dependency compatibility.
- Test using stored sample images.
- Compare PC and Pi predictions.
- Measure memory, temperature and latency.
- Test sustained operation.
- Verify graceful shutdown and recovery.

## Phase 7 — Camera Integration

- Verify camera driver compatibility.
- Test image capture independently.
- Verify autofocus.
- Evaluate image quality.
- Test appropriate processing resolutions.
- Integrate capture and inference.
- Preserve images even when inference fails.

## Phase 8 — Field Evaluation

- Collect real agricultural images.
- Obtain reliable ground-truth annotations.
- Compare field and laboratory performance.
- Measure generalization.
- Determine practical detection limitations.
- Improve the dataset using real-world observations.

## Phase 9 — Ground Sensor Extension

- Develop ESP32 sensor acquisition.
- Calibrate environmental sensors.
- Establish communication protocol.
- Implement rule-based decision support.
- Collect synchronized agricultural data.
- Develop a future data-driven decision model if justified.

---

# 32. Definition of Done

The software is not considered deployment-ready solely because training
accuracy is high.

The following conditions should be satisfied.

## Training

- Visual branch updates verified.
- Training and inference use compatible preprocessing.
- Crop identity usage is explicitly documented.
- Data leakage checks pass.
- Missing baselines are handled.
- Health targets are valid or disabled.
- Severity supervision is valid or disabled.
- Training is reproducible.

## Inference

- One network execution per prediction.
- Invalid images are rejected appropriately.
- Unknown inputs receive appropriate responses.
- Feature vectors are finite.
- Output dimensions are verified.
- Confidence handling is tested.
- Model and class mappings are compatible.

## Export

- Exported artifacts match the intended checkpoint.
- Numerical equivalence tests pass.
- Runtime dependencies are documented.
- Model versions are recorded.

## Raspberry Pi

- Actual ARM64 execution is demonstrated.
- Memory consumption is measured.
- Thermal behaviour is measured.
- Camera operation is demonstrated.
- Sustained operation is tested.
- Failure recovery is tested.

## Agricultural Validation

- Real field imagery is evaluated.
- Per-class performance is reported.
- Limitations are documented.
- Agricultural claims are supported by evidence.

---

# 33. Instructions for Codex CLI

You are assisting with an existing engineering research project.

The project owner wants a reliable, maintainable system and wants to
understand the engineering decisions being made.

## General Development Rules

1. Read the existing source code before modifying it.
2. Verify this document against the current repository.
3. Preserve existing architecture wherever practical.
4. Do not unnecessarily rewrite the complete project.
5. Do not introduce unrelated features.
6. Do not silently change model architecture.
7. Do not silently change feature definitions.
8. Do not fabricate training results.
9. Do not claim tests passed unless actually executed.
10. Clearly distinguish verified facts from hypotheses.
11. Keep changes small and logically separated.
12. Add regression tests for confirmed bugs.
13. Prefer simple, maintainable implementations.
14. Explain important changes in understandable language.
15. Preserve the original model artifacts.
16. Avoid deleting user data or uncommitted work.
17. Never expose credentials or personal secrets.
18. Do not automatically publish private datasets.
19. Keep flight control independent of AI development.
20. Check Raspberry Pi compatibility before introducing dependencies.
21. Do not generate unnecessary reports, presentations or duplicate files.
22. Maintain backward compatibility where practical.
23. Document unavoidable breaking changes.
24. Never manipulate evaluation procedures to inflate accuracy.
25. Prioritize scientific validity and operational reliability.

## Git Workflow

- Inspect the working tree before starting.
- Respect existing user modifications.
- Work on a dedicated development branch.
- Preserve the original main branch.
- Use meaningful commits.
- Do not force-push.
- Do not delete old checkpoints.
- Do not merge into main without the project owner's authorization.
- Do not overwrite deployment artifacts without versioning.

## Reporting Format

After each development milestone, provide:

1. What was investigated.
2. What problems were confirmed.
3. What files were modified.
4. Why each change was necessary.
5. What tests were executed.
6. Exact test results.
7. Remaining issues.
8. Recommended next step.

Do not overwhelm the project owner with unnecessary boilerplate.

---

# 34. First Task for Codex CLI

Start with the existing repository.

Do not begin a full rewrite or expensive training run.

Execute the following initial tasks:

1. Read PROJECT_CONTEXT.md.
2. Inspect the repository and current Git state.
3. Inspect local hardware and Python environment.
4. Determine whether the original dataset is accessible.
5. Identify existing model checkpoints and training logs.
6. Locate existing project dependencies.
7. Check whether the repository differs from commit bea7363.
8. Establish a safe development branch.
9. Run existing automated tests.
10. Reproduce the previously identified critical defects.
11. Create regression tests for confirmed defects.
12. Prepare a prioritized implementation plan.
13. Begin correcting confirmed defects incrementally.
14. Preserve existing checkpoints and historical results.

The first development milestone is a scientifically valid and
reproducible training and inference pipeline.

The second milestone is reliable Raspberry Pi deployment.

The third milestone is real agricultural field validation.

Do not prioritize achieving an impressive accuracy percentage at the
expense of valid methodology.

---

# 35. Long-Term Project Vision

AGRI-GLIDE aims to become an affordable, offline-capable, intelligent
agricultural monitoring platform combining embedded systems, aerial
imaging, explainable AI and environmental sensing.

The key research question is whether combining learned visual features
with crop-specific numerical deviation information improves agricultural
disease recognition and interpretability.

The system should ultimately help agricultural users identify areas
requiring attention and support informed agricultural decisions.

The project owner intends to pursue college funding and potentially
further research and development.

Reliability, reproducibility and real-world usefulness are the primary
priorities.

---

# 36. Stabilization milestone 2026-12-17

The earlier sections describe the historical implementation. These findings
and changes apply to agrinet-stabilization from 091fa6c. Only documentation
changed between bea7363 and that starting point. All ten original artifacts
passed SHA-256 preservation checks. The rebuilt log has five plus three
epochs. The older project's separate 30-epoch CSV has a different schema
and a different checkpoint size. Do not combine those histories.

## Independent reproduction

- Intel i5-1145G7, x86_64, 7 GiB visible, CPU. System Python 3.14.4 lacked
  the ML stack. Used temporary CPython 3.12.14 with local Torch 2.14.0+cpu,
  NumPy 2.5.2, OpenCV 5.1.0, scikit-image 0.26.0, ONNX 1.22.0 and
  ONNX Runtime 1.30.0. Temporary test dependencies included pytest 9.2.0
  and httpx2 2.18.1. No Pi, camera or flight controller was tested.
- Original tests had 14 passes and one failure on uniform green. The gate
  correctly flagged blur. The revised tests cover both flat and textured green.
- Seed 42 matched 98/98 visual parameters, 0/10 numerical and 0/14 head
  tensors. Numerical layers are 78 → 256 → 256 → 128 → 64.
- Three seeded 128-square RGB noise samples with green offsets 50, 80, 110
  produced old training health targets of 1 despite derived CDI values
  0.1131, 0.1507, 0.1822. Each request ran two forwards. Changing tomato
  to unknown changed all three disease IDs. Rice, orange and squash lack
  healthy references. Severity is class-level. Healthy cause labels map to
  environmental. No independent per-image severity targets were identified.
- Old ONNX disagreed on 5/6 paired cases. Maximum absolute errors for disease,
  cause, severity and score were 4.43446, 2.48472, 2.02059 and 0.50432.
  Even the named disease classifier weights and bias differed. The source
  of those weights remains unknown. A new isolated FP32 export from the
  preserved checkpoint passed rtol 1e-4, atol 1e-5 and class comparisons
  on synthetic batches of 1 and 2 and a real tomato training image.
  Maximum error across heads was 4.74e-6. This verifies conversion only.

## Data integrity and next steps

The local combined splits contain 86,540 image files across 61 classes
and 18 crop prefixes. The label map matches. All decoded with OpenCV.
Train, validation and test have 60,555 / 12,978 / 13,007 files respectively,
with 59,711 / 12,939 / 12,972 unique SHA-256 hashes within each split.
Pairwise intersections contain 395 train-validation, 373 train-test and
82 validation-test hashes. Intersections can overlap. Of 111 hashes with
conflicting classes, 102 pair wheat black rust and brown rust.
The old evaluation is provisional. No new test accuracy was measured.

1. Run python -m scripts.audit_dataset with AGRIGLIDE_DATA_DIR set. Review
   conflicts against source records. Quarantine unresolved groups in a new
   manifest. Establish parent image and augmentation groups, verify sources
   and build disjoint splits without changing originals. Exact hashes alone
   cannot establish independence. Reserve a fresh field test set.
2. Verify overfitting on a small clean subset and compare visual-only,
   measured-only and hybrid variants under matched budgets. Only then
   consider full training. Validate train-only healthy baselines separately.
3. Benchmark a validated checkpoint on actual ARM64 hardware before camera
   integration. Test memory, latency, thermal load and recovery.

## Current engineering decisions

Training now uses unweighted disease cross-entropy with label smoothing.
This removes overlapping class weighting and test-derived upweighting.
Auxiliary heads remain structurally compatible and receive no supervision.
The rgb-measured-v2 contract uses the existing 26 extraction slots including
zero placeholders 9, 10, 12, 15 and pads the remaining 52 positions with
zeros for shape compatibility. No baseline or deviation is calculated for
this experiment. Never feed this contract to the historical checkpoint.
Legacy inference requires independent exact crop metadata and a stored
reference. Baseline provenance is unverified. The API suppresses auxiliary
scores and treatment recommendations. Only accepted requests show a class.

Full training checks split integrity first. Quick tests bypass that check,
are isolated from normal runs and cannot be served or exported. Both phases
train both branches. Each run saves best overall, best per phase, latest
weights and a log separately. The trainer no longer scores test data by
default. Two seed-42 CPU smoke runs (32 train, 32 validation, batch 4,
zero workers, one epoch per phase) had identical loss and accuracy metrics.
These runs establish code execution only. Regression tests checked parameter
updates for both phases. Final suite passed 25 tests with two dependency
warnings (Starlette alias and ONNX shared batch axis).

---

# 37. Dataset integrity and reconstruction milestone 2026-12-17

Continue on agrinet-stabilization. The [v1 audit and runbook](dataset_manifests/v1/README.md)
supersedes the proposed split work in section 36. No original files were
moved or removed. All 13 previously present artifacts passed checksum checks.

- 86,540 original rows. 59,202 training, 12,693 validation and 12,681 reserved
  test examples remain across 46,058 split groups. All 61 labels are represented.
- 1,665 same-label copies excluded. All 111 conflicting hashes (237 rows)
  and 62 further related rows quarantined in 132 wheat groups. Keep them
  out of model development until authoritative labels are obtained.
- No verified overlap between active partitions. This is internal validation
  only. Check the rice BLAST naming discrepancy, wheat labels and provenance
  with source owners. More crop-independent field data is needed, especially
  where very few capture groups remain. The five local sources have disjoint
  class coverage, preventing a valid same-label whole-source holdout.

## Paired preprocessing and feature audit

Use --manifest dataset_manifests/v1 for rgb-paired-v3. The image and numeric
branches share a single RGB crop and any train-only flips. The image tensor
is normalized with training-only RGB moments carried by the checkpoint and
export metadata. The numeric branch sees unnormalized uint8 RGB pixels
from that same crop. At inference v2 and historical checkpoints retain
their own contracts. Do not interchange feature versions.

The measured vector remains [B,78] → 256 → 256 → 128 → 64. Indices 0–8
measure HSV and LAB color, 11 is excess green, 13–14 are RGB green/red
indices, 16–20 are GLCM texture, 21–22 are LBP texture and 23–25 describe
thresholded low-excess-green regions. These are heuristic lesion proxies.
Indices 9, 10, 12 and 15 are disabled. Slots 26–77 are padding. In total
22 measurements vary and 56 slots are constant zero. No healthy reference,
missingness flag, CDI or baseline deviation is used. No baseline was fitted.
The original crop-specific deviation engine remains separate.

On 1,952 training images all features were finite. Correlations included
value/lightness 0.995, average/peak hue 0.948 and RGB NDI/red-green ratio
−0.926. The count proxy saturated at one on 460 images. Review redundancy,
clipping, foreground masking and lighting effects before interpreting them.
No benefit from the numerical branch has yet been established.

## Engineering verification

- Local .venv and .python-runtime use Python 3.12.14 with 48 locked packages.
  CPU PyTorch 2.14.0, oneDNN available. Intel i5-1145G7, four cores and eight
  threads, 7 GiB visible RAM, Iris Xe graphics, no CUDA or XPU acceleration.
- All original 25 tests passed before integration. Final suite passed 37
  tests with one ONNX axis-name warning. No ARM64 or camera test performed.
- Two-thread CPU repeats diverged after the first optimizer update despite
  identical inputs. Smoke mode now uses deterministic operations, one thread,
  batch four and zero workers. Two repeats of 32 training and 32 validation
  examples per phase matched exactly in metrics and measured weight changes.
  Both branches had nonzero gradients and unchanged validation weights.
  All four checkpoint files loaded in each run. Only temporary smoke weights
  were generated. No full model training or final test scoring occurred.
- Short-run projection at these settings is about 3.3 hours per epoch with
  validation, roughly 99 hours for 30 epochs before early stopping. This
  estimate excludes setup, sustained thermal effects and checkpoint I/O.
  Other batch sizes, workers, hardware and thread counts require benchmarking.

Next review label provenance and augmentation families, then verify a tiny
clean-subset overfit and design matched ablations before full retraining.

---

# 38. Known-crop deviation mode and CPU preparation, 2026-12-18

The v1 split is unchanged. No full training or model evaluation on the reserved
test partition was performed. Use training.overnight for this experiment.
training.train remains the earlier comparison workflow.

## Reproduction and expo operation

From the project root, the following command explicitly starts five epochs.
It initializes the original hybrid model from scratch with 56 eligible outputs.

```bash
export AGRIGLIDE_DATA_DIR="/path/to/dataset/combined"
.venv/bin/python -m training.overnight --start
```

Save the printed run directory. Ctrl+C requests a stop after the current
batch. Resume with the same dataset environment variable and the actual path.

```bash
.venv/bin/python -m training.overnight --resume artifacts/runs/known-v4-RUN_ID
```

Recovery uses latest.pth with AdamW state, epoch permutation offset, partial
loss, Torch RNG and history. Atomic saves occur every 2,000 training images,
at a requested stop and around validation. Interrupted validation restarts.
Do not run concurrent writers on one directory. best.pth is chosen by
validation macro F1. history.json and training.png track training loss,
validation accuracy and macro F1 before inference gating. Multithreaded
execution can diverge numerically on this host.

Once trained, set AGRIGLIDE_CHECKPOINT to that run's best.pth before server
startup or pass it to InferencePipeline. The bundled checkpoint still uses
the historical contract. Pass an independently selected crop to predict.
Missing metadata or references fail explicitly. A prediction for a different
crop is rejected. No disease ID is passed as an inference input. The same
crop argument can later receive an independently verified detector output.
There is no YOLO or dashboard change. Existing ONNX export does not accept v4.

## Reference and numerical contract

config/healthy-v4.json contains population mean, standard deviation, median
and unscaled median absolute deviation for every feature of 15 crops.
Regenerate to a fresh file with python -m scripts.healthy_references OUTPUT.
All 16,903 healthy examples came from train.csv only, before augmentation,
using v1 paired RGB crops. These are sample-weighted references. Related
training views may weight a leaf more than once. Validation and inference
use the same frozen statistics. The RGB normalization retains v1 train-only
moments. No validation or test samples were used for either fit.

- 0–5 are hue mean, spread and peak plus saturation, brightness and the
  low-saturation fraction. Hue is linear and can wrap. Lighting matters.
- 6–8 are normalized LAB channels. 9 and 10 are absolute a and b differences
  from the crop median. 11 is within-image scaled excess green. 12 is its
  absolute departure from the healthy median. This avoids a small denominator.
- 13 and 14 are the RGB green/red index and red-green ratio. They are strongly
  correlated. 15 averages 9, 10 and 12 as an experimental color deviation.
  The legacy CDI field name is retained. It is not a validated disease score.
- 16–20 describe GLCM contrast, correlation, energy, homogeneity and entropy.
  21–22 describe uniform LBP and entropy. Texture can capture background.
- 23–25 are low-excess-green area, capped component count and mean component
  size. Mask fallback and saturation can distort these lesion proxies.

First fit the primitive medians. Then derive 9, 10, 12 and 15 for each healthy
sample and fit their actual distributions. Concatenate 26 current values,
26 healthy medians and 26 signed departures. For each difference d, use
d / (abs(d) + max(1.4826 × MAD, 0.01)). The floor is a scale guard for
normalized measurements. 22 of 390 crop-feature MADs were zero. v3 retains
the earlier 22-feature comparison. The v4 engine is used in both the loader
and inference. Never mix checkpoints across versions.

## Eligibility and provenance

54,167 training and 11,615 validation images remain. Each comes from a
v1 class with a measured healthy crop reference. The v1 crop column comes
from dataset organization and simulates perfect crop metadata. It cannot
validate an autonomous crop detector. Healthy-only crops can make disease
metrics look better. Individual diagnoses still lack independent verification.

Rice, Orange and Squash have no healthy training samples. No reference was
imputed and their five classes are excluded. A direct comparison with
[Sethy's Rice Leaf Disease Image Samples v2](https://data.mendeley.com/datasets/fwcj7stb8r/2)
found all 1,460 original local Leafsmut files by SHA-256 under Blast.
1,440 matched by filename too. The downloaded 7z matched the repository's
published SHA-256 b2d5fbef5a8ef6adefa04a83be7ee5150091f412d40162ecdf9fd2b1b5e24aaf.
This resolves provenance only. No files or labels were changed.

## Verification

CPU FP32 channels-last, AdamW at 0.0003, disease cross-entropy only.
Short training trials in images/s with zero loader workers follow.

| Batch | 1 thread | 2 | 4 | 8 |
|---|---:|---:|---:|---:|
| 4 | 6.44 | 8.95 | 10.66 | 1.89 |
| 8 | 6.65 | 9.21 | 10.27 | 3.54 |
| 16 | 7.00 | 9.11 | 10.57 | 7.45 |

With batch four and four threads, 128-image trials measured 11.77 with no
workers, 12.33–13.12 with one and 12.66–12.67 with two. Two workers were
selected for consistency. Validation measured 28.31 images/s cold and
47.08 warm. Only validation vectors are cached. Training applies deterministic
epoch-specific flips before both branches. Estimated five-epoch compute
time is 6.3 hours. Allow longer for heat, disk and other workloads. CPU
package readings reached 94°C during engineering work. Overnight stability
is untested. Reproduce with python -m training.cpu_check and --sustained.

python -m training.memorize used 16 different groups per apple class, 64
images total, fixed views, dropout disabled, full 56-way model and batch
eight. Same-sample evaluation reached 64/64 on pass 11, loss 4.1164 → 0.1104.
52 inputs varied and the 26 apple reference slots were constant as expected.
First-step parameter change norms were 0.01470 stem, 0.00959 SE, 0.01025
CBAM, 0.26482 Transformer attention and 0.03419 numerical. This checks
capacity, not generalization or the incremental value of deviations.

41 tests passed with one existing ONNX axis warning. A separate 12-train,
8-validation recovery check resumed after four samples, generated the graph
and loaded a temporary best checkpoint through v4 inference. These temporary
weights were discarded. No production v4 checkpoint has been trained.

---

# 39. First five known-crop epochs and continuation, 2026-12-19

The local run under artifacts/runs/known-v4-ofhxijio completed five epochs.
Keep that directory unchanged. Its sibling with suffix -audit holds separate
read-only copies epoch4.pth (best, inference) and epoch5.pth (latest, resume).
Verify both against the original from the repository root with
`sha256sum -c artifacts/runs/known-v4-ofhxijio-audit/SHA256SUMS`.
All three run directories are local and ignored by Git.

The epoch 5 state has zero partial loss and offset. AdamW has 67,710 steps
on each of 116 active parameter tensors, finite moments, LR 0.0003,
betas (0.9, 0.999), epsilon 1e-8 and weight decay 0.0001. No scheduler
is configured. From epoch 4 to 5 all 98 visual, 10 numerical, 6 fusion
and 2 disease tensors changed, including SE, CBAM and Transformer.
The six auxiliary tensors remained unchanged as intended.

The old CLI always targeted five epochs. The new --epochs counts completed
epochs too. The -to10 directory was seeded with independent copies of
best, latest and history. Use this command only when ready to train.
Reuse it after interruption. The epoch 4 best persists until beaten on
macro F1. Allow about seven hours based on the original run timestamps.

```bash
export AGRIGLIDE_DATA_DIR="/path/to/dataset/combined"
.venv/bin/python -m training.overnight --resume artifacts/runs/known-v4-ofhxijio-to10 --epochs 10
```

Resume assigns saved weights before binding AdamW and restores optimizer
state and Torch RNG. Keep the original rgb-known-v4 contract, batch four,
two training workers, zero validation workers and four Torch threads.
The reserved test partition remains untouched.

## Validation only

With the same data environment, reproduce the validation cache and reports.

```bash
a=artifacts/runs/known-v4-ofhxijio-audit
.venv/bin/python -m scripts.known_validation "$a"
.venv/bin/python -m scripts.known_report "$a"
```

Both checkpoints exactly reproduced the saved results on 11,615 validation
images. The epoch4 and epoch5 folders contain count matrices (actual rows),
class metrics (undefined ratios set to zero), exact accuracy by crop,
directional confusions and binary metrics collapsed from disease labels.
These are ungated predictions. No auxiliary health output was used.

| Epoch | Accuracy | Macro F1 | Binary accuracy | Diseased recall |
|---|---:|---:|---:|---:|
| 4 | 62.26% | 50.90% | 93.60% | 96.66% |
| 5 | 63.94% | 49.59% | 94.53% | 95.38% |

The 28 classes with 31–262 validation images lost 88 correct predictions
and 5.94 points of mean F1. The 28 with 264–303 gained 283 and 3.32 points.
All 76 mango gall midge and 75 mango powdery mildew images went to sooty
mould at epoch 5. Cotton curl virus also fell to zero recall. Corn confusion
reversed direction between northern leaf blight and gray leaf spot.
The paired 95% bootstrap interval for macro F1 change spans −2.55 to +1.18
points (2,000 resamples of 6,337 v1 groups, seed 42). This describes sample
uncertainty only. One decline does not establish overfitting.

Choosing the most frequent training class per supplied crop scored 32.19%.
Holding the image fixed and recomputing v4 for all 14 incorrect references
per image changed 97.09% / 97.94% of predictions at epochs 4 / 5. At epoch 5,
83.49% followed the incorrect crop and 33.57% switched binary status.
Even restricting both predictions to true-crop classes, epoch 5 accuracy
fell from 65.68% to 48.01%. This diagnostic uses oracle crop information.
It measures sensitivity to metadata errors, not field accuracy or the
benefit of deviations. Require independently reliable crop selection.

# 40. Epoch 10 and December 21 expo preparation, 2026-12-19

The -to10 run finished at epoch 10. Its best and latest weights match
exactly. The -epoch10 sibling holds independent read-only epoch10.pth
for inference and epoch10-resume.pth for recovery. Check SHA256SUMS from
the project root. The -to15 sibling contains independent copies of the
completed run's best, latest and history. These files are local only.
All 116 active tensors changed since epoch 5 including SE, CBAM, Transformer
and the numerical weights for all 78 inputs. AdamW restored 135,420 steps,
moments and RNG without a training step. The v4 calculation remains fixed.

## Expo commands

Run from the project root. Replace the image path and supply the actual crop.
Use the same environment variable to pin the local dashboard to epoch 10.

```bash
export AGRIGLIDE_CHECKPOINT="$PWD/artifacts/runs/known-v4-ofhxijio-epoch10/epoch10.pth"
.venv/bin/python -m inference.leaf /path/to/leaf.jpg --crop tomato
.venv/bin/python -m uvicorn server.app:app --host 127.0.0.1 --port 8000
```

At http://127.0.0.1:8000 select the crop before upload. Use a clear image
of one leaf. Low confidence, poor image quality or crop mismatch can produce
an unknown result. Confidence is an uncalibrated model score. The API and
CLI were checked on a validation leaf. External field performance is unknown.

## Continuation

The current constant LR of 0.0003 produced five consecutive macro F1 gains
after epoch 5. Epoch 10 gained only 0.27 points over epoch 9, but there
is no sustained plateau. Retain the current rate and revisit 0.0001 if
macro F1 stalls for several epochs. No lower-rate run was performed.
The following command starts training explicitly. Budget about seven hours.

```bash
export AGRIGLIDE_DATA_DIR="/path/to/dataset/combined"
.venv/bin/python -m training.overnight --resume artifacts/runs/known-v4-ofhxijio-to15 --epochs 15
```

## Epoch 10 validation

On the same 11,615 validation images and identical 78-value vectors as epoch 5,
accuracy rose from 63.94% to 69.94%, macro F1 from 49.59% to 58.31% and
weighted F1 from 59.15% to 66.21%. Binary accuracy was 95.51% when
collapsing disease classes. These results precede inference gates. Seven
classes had zero recall including tomato early blight and leaf mold. Wheat
accuracy was 40.18%. Of 2,435 examples with softmax at least 90%, 12 were
incorrect across six groups. Do not use these results as field guarantees.
The independent final test set remains reserved.

The -epoch10 directory includes validation-report.zip, graphs and CSVs.
To reproduce with the data environment above and the original validation
cache from section 39, run the following commands.

```bash
base=artifacts/runs/known-v4-ofhxijio
.venv/bin/python -m scripts.known_validation "$base-epoch10" --epochs 10
.venv/bin/python -m scripts.compare_known "$base-audit" "$base-epoch10"
```

# 41. Overnight continuation prepared 2026-12-19

The expo moved to December 22–23. The separate -to20 directory supersedes
the -to15 launch plan. Both start from verified epoch 10. Keep the expo
dashboard pinned to the independent epoch 10 inference file in section 40.
Launch or resume the overnight run with the same command from the project root.

```bash
export AGRIGLIDE_DATA_DIR="/path/to/dataset/combined"
.venv/bin/python -m training.overnight --resume artifacts/runs/known-v4-ofhxijio-to20 --epochs 20 --patience 4
```

Epoch 20 is the inclusive maximum. Four consecutive completed validations
without a strictly higher macro F1 stop the run. Ties count. Recovery
reconstructs patience from saved history including the epoch 10 best.
Stopping at epoch 14 is possible. If validation finishes at epoch 15,
epoch15.pth and epoch15-resume.pth capture inference and recovery state
independently of best.pth and latest.pth. History and training.png refresh
after each completed epoch. Use one writer per run. Ctrl+C requests a
checkpoint after the current batch. Interrupted validation reruns.

Preflight restored the epoch 10 weights, 116 AdamW states at step 135,420
and Torch RNG with constant LR 0.0003. Batch four, four CPU threads,
two training workers and in-process cached validation remain unchanged.
The paired development loaders produced all 78 numerical inputs. Control
flow was simulated with no optimization. No new epoch was run at setup.

# 42. Epoch 10 milestone archive, 2026-12-19

The v0.2.0-epoch10 snapshot stores aggregate validation reports, history and
graphs in artifacts/epoch10. SHA256SUMS covers the published artifacts, CPU
lock file and v4 references. CHECKPOINTS.sha256 identifies the two local
read-only files in section 40. Run sha256sum -c on each from the project root.
The original run folders, weights and per-image caches stay local.

Recomputing accuracy, macro F1, weighted F1 and binary accuracy from both
confusion matrices matched the archived summaries. The non-training suite
passed 46 tests with one ONNX axis warning. Three optimizer-update cases
were excluded. No new training or reserved test evaluation was performed.

# 43. Completed epoch 20 audit, 2026-12-20

See the [December 22–23 audit](AGRINET_POST20_AUDIT.md) for the decision,
evidence, commands and limitations. The -to20 run completed all 20 epochs.
Local read-only copies, hashes and reports live in artifacts/runs/post20.
Weights survive for 4, 5, 10, 15, 18 and 20. Resume states survive for 5,
10, 15 and 20. Epoch 19 led validation accuracy (75.19%) but has no saved
weights. The existing macro F1 rule selected epoch 18 (66.32% F1, 74.52%
accuracy). Epochs 18 and 20 reproduced their logged results exactly.

**The reserved v1 test set has now been scored.** Do not reuse it to tune or
select models. Only epoch 18 was evaluated. With correct crop metadata on
11,604 eligible images, ungated exact accuracy was 74.41%, macro F1 65.34%
and collapsed binary accuracy 95.19%. Estimated gate coverage was 72.26%
with 85.78% accuracy among accepted predictions. Three wheat classes had
zero recall. No field or auxiliary-head validation is established.

Zeroing signed differences on validation reduced macro F1 to 24.17%.
This measures dependence in a fixed model. Matched training comparisons
remain open. A label-free 15-reference sweep achieved 22.81% crop accuracy.
Use manual crop selection. Epoch 18 PyTorch is the recommended laptop demo
candidate after rehearsal. The original dashboard and deployment were not
changed. Pin artifacts/runs/post20/epoch18.pth explicitly. The isolated
ONNX graphs matched sampled top classes but failed strict FP32 tolerances.
Keep them diagnostic-only. Pi 5 and Arducam performance remain unverified.

# 44. CropNet preparation, 2026-12-20

[CropNet preparation and runbook](CROPNET_PREPARATION.md) describes the
separate 15-way RGB classifier. It uses a frozen ImageNet MobileNetV3-Small
backbone, a 160-square center crop, partition-specific pooled features and
a trainable linear head. The development loader accepts only v1 training
and validation manifests filtered to the v4 vocabulary. No reserved images
were used for CropNet. The structural audit included all split assignments.

Three bounded CPU smoke runs (512 train, 128 validation, two epochs) matched
in history. The five-epoch runtime projection is about 5½–7 minutes. The
non-AGRINet-training regression suite passed 51 tests with one warning.
No full CropNet training was started. Await explicit instruction. There is
no production CropNet checkpoint, calibrated rejection policy or integrated
dashboard. Keep epoch 18 and independent manual selection for the exhibition.

# 45. Controlled CropNet experiments, December 20, 2026

The [CropNet comparison](CROPNET_COMPARISON.md) supersedes section 44's
pre-training status. A completed five epochs. B and C stopped after 18 and
17 respectively with patience five on validation macro F1. All 40 completed
epochs, both accuracy and F1 winners, and final states remain local. B reused
A's verified Small embeddings. C used a separate Large 224-square cache.
No backbone or batch normalization changes occurred. No reserved images
were accessed in this comparison. All results are internal validation.

Recommend artifacts/runs/cropnet-comparison/C/epoch12.pth for supervised
laptop crop suggestions using cropnet.experiments.load("C", path). Its
accuracy was 99.28% and macro F1 99.16%. Forced predicted crops gave
73.98% exact AGRINet validation accuracy versus 74.52% with known crops.
55 of 84 wrong crops survived the existing gates. Keep operator confirmation
and the manual epoch 18 fallback. No automatic handoff, dashboard changes,
calibrated operating threshold, Pi execution or field verification occurred.

# 46. Phase 1 image-first laptop inference, 2026-12-20

From AGRI_GLIDE_REBUILT run
`.venv/bin/python -m uvicorn server.app:app --host 127.0.0.1 --port 8000`.
The server pins the two audited SHA-256 digests in inference/automatic.py,
superseding the server checkpoint environment override. Startup requires
both local files. Standalone InferencePipeline still accepts a checkpoint.
Use one process with four Torch threads and serialized CPU inference.

GET /health reports versions. POST /api/identify accepts multipart file.
The dashboard asks the operator to check the suggestion and resubmits
the same file with crop to POST /api/analyze. Omitting crop on that route
selects automatically. The legacy /api/predict requires crop. GET
/api/predictions/{prediction_id} returns one of the last 64 analysis
results held in memory. No image is retained in that cache.

CropNet scores are closed-set suggestions. No crop threshold was calibrated.
Only accepted disease labels determine healthy or diseased status. Treat
top3 on UNKNOWN responses as diagnostic candidates only. Observed values,
training medians and signed deviations follow the 78-value v4 contract.
Timing starts at encoded bytes and excludes HTTP and queue time. The cropnet
stage includes its RGB transform and ranking. Network is AGRINet forward.

20 focused tests passed. Sandbox socket restrictions required an external
selector polling wrapper for TestClient. In-process API testing on 56 warm
256-square v1 validation inputs measured 51.6 ms median and 68.3 ms p95
pipeline time, 506 MiB peak process RSS. A separate mixed-resolution
60-image validation smoke run peaked at 677 MiB, with 57 reaching both
models, two quality rejections and one pixel-limit refusal. These are
laptop smoke measurements. Live browser, field and Pi verification remain open.

# 47. Ground telemetry backend, 2026-12-20

See [the sensor API contract](SENSOR_API.md) for ESP32 and Mitti OS.
FastAPI now serves /api/v1/sensors with a local SQLite WAL store, optional
per-node credentials and 30-day default reading retention. Device cadence
is five seconds. Node timestamps persist after readings expire. Measurements
remain separate from AGRINet. The standalone loopback simulator uses a
temporary database and reserved SIM_ identifiers.

39 focused API and regression tests passed with the sandbox selector
polling wrapper. Simulator interval measured 5.002 seconds. Physical ESP32,
Wi-Fi transport and Pi deployment remain unverified. No dashboard changes
were made in this phase.


# 48. Pi 5 camera integration, 2026-12-20

On ARM64 Trixie, Python 3.13.5 imported Torch 2.8.0+cpu, torchvision
0.23.0, OpenCV 5.1.0 and scikit-image 0.26.0. pip check passed.
See DEPLOYMENT.md for single-worker startup and authenticated loopback
camera requests. A private socket pair links FastAPI to the isolated
system Python Hawkeye worker. Camera confirmation reuses a bounded cache
of JPEGs and shares the upload inference lock and gates.
Physical MJPEG preview and autofocus capture worked. A temporary HTTP
test without model startup returned 503 at inference. The private bundle
was absent. 29 focused tests passed, two failed and seven had setup errors
due to missing epoch18.pth. Model loading and Pi inference remain unverified.

# 49. Pi 5 inference and Ethernet verification, 2026-12-20

The private bundle is now restored. Both pinned models loaded on CPU.
All 15 v4 training reference medians and scales matched the checkpoint
(16,903 healthy samples). 42 focused tests passed including deviation and
camera tests. DEPLOYMENT.md documents the transient user service. One
worker serves loopback and 10.42.5.2. Camera authorization stays local.
Dashboard, health and four sensor reads returned 200 on the Pi Ethernet
address. Missing sensor credentials returned 401. Physical ESP32 and
laptop browser access remain unverified.

50 serial warm requests after three warmups on assets/hackathon/hero_leaf.jpg
measured 213.5/233.8 ms pipeline median/p95 and 259.7/279.8 ms HTTP on Pi.
Sampled temperature peaked at 39.7 C, throttled 0x0 before and after.
Process RSS high water marks after testing were 485.5 MiB API and 96.1 MiB
camera. This short run does not establish sustained thermal performance.
A live 640x360 MJPEG frame submitted to /api/analyze traversed both models
and deviation extraction and returned low-confidence UNKNOWN. Two 1080p
autofocused captures returned blurry UNKNOWN before CropNet. A confirmed
still-image field test remains open. No gate or camera settings changed.

# 50. Exhibition networking prepared, 2026-12-20

The tested system service agriglide-api replaces the transient user unit
on this Pi. The Ethernet address can bind before link-up. An NM dispatcher
manages dedicated DHCP and restarts the API for exhibition profile changes.
The extra listener is conditional on the wlan0 profile UUID. See DEPLOYMENT.md.
Isolated veth tests on 10.42.0.1 verified DHCP, SSH handshake, dashboard,
authenticated sensor insertion, unauthenticated denial, camera denial and
offline dual-model inference. 42 focused tests passed. Physical hotspot,
client association and cold boot still require an operator test.

# 51. Exhibition dashboard, 2026-12-20

The exhibition-dashboard branch started at 7c62228. See
DEPLOYMENT.md for laptop, Ethernet, private hotspot and SSH tunnel startup.
FastAPI serves the seven-section dashboard from server/templates and
server/static. No frontend build or network assets are required. The Pi
launcher accepts AGRIGLIDE_LINK_ADDRESS for a standalone private interface.
The camera still route reads the same four-entry JPEG cache under existing
loopback and key restrictions. The browser requests operator confirmation
before analysis, stores up to 40 reports per origin without images or keys,
and polls telemetry every five seconds. The comparison view uses the
pipeline's v4 signed values and compares normalized pairs within each feature.

52 focused tests passed across dashboard, camera, server, automatic,
sensors, known, deviation and gate modules. Chromium checks included
1920×1080 and 390×844, both themes, uploads, real inference, rejection,
correction, comparison and export. Isolated camera and sensor fixtures
covered MJPEG, capture reuse, retake, denial, unavailability, node selection,
missing channels and connectivity states. No physical Pi, hotspot or ESP32
verification in this dashboard session. Two v1 validation examples showed
accepted errors (apple scab as black rot and healthy apple as scab). Another
healthy apple was accepted as healthy. These are workflow checks only.
Keep predictions experimental. No model or gate changes.

# 52. Exhibition dashboard and Pi integration, 2026-12-21

The merge combines dashboard 994030d and deployment ec059ac. Keep the
persistent agriglide-api service on the exhibition Pi. Its default sockets
are loopback and Ethernet with IP_FREEBIND. The extra Wi-Fi socket requires
the configured wlan0 profile. Leave AGRIGLIDE_LINK_ADDRESS unset there.
Standalone overrides cannot select the managed AP address. See DEPLOYMENT.md
for SSH camera access, startup and the effect of a service restart.

93 laptop regression tests passed with four optimizer-update cases excluded.
Both pinned checkpoint hashes matched. The staged checkout started through
scripts/start_pi.sh with the private bundle and isolated test credentials.
Systemd unit and dnsmasq validation passed. An isolated loopback substitute
for the AP exercised static files, authenticated sensor writes, reads,
camera denial and shutdown. Chromium verified desktop and mobile layouts,
themes, upload, correction, reports and deviation plots. Camera success and
sensor transitions used fixtures.

Over direct Ethernet, Chromium loaded the staged frontend into the Pi page
and used the running Pi's real APIs. Model metadata matched, sensor reads
were empty, and the repository leaf photo reached both models and returned
UNKNOWN with all 78 numerical inputs. The Pi denied unauthenticated camera
access. This check did not install the redesign on the Pi, switch its Wi-Fi
profile or restart its service. Physical hotspot association, cold boot,
ESP32 delivery and a new live camera rehearsal remain unverified here.

END OF PROJECT CONTEXT
