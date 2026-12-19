# AGRI-GLIDE 🌱

### Drone-Assisted Precision Agriculture with Onboard Edge AI

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep_Learning-EE4C2C?logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer_Vision-5C3EE8?logo=opencv&logoColor=white)
![Raspberry Pi](https://img.shields.io/badge/Raspberry_Pi_5-Edge_AI-A22846?logo=raspberrypi&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)
![Status](https://img.shields.io/badge/Status-Under_Development-orange)

**AGRI-GLIDE** is an intelligent agricultural monitoring platform that
combines a custom-built aerial vehicle, onboard edge computing, computer
vision, deep learning and environmental sensing to support precision
agriculture.

At its core is **AGRINet**, a custom hybrid neural network that combines
visual intelligence with quantitative leaf analysis to investigate plant
diseases and vegetation abnormalities.

The project aims to make intelligent agricultural monitoring affordable,
accessible and capable of operating in environments with limited internet
connectivity.

---

**[AGRINet epoch 10](#experimental-results)** · Known-crop validation reached
69.94% accuracy and 58.31% macro F1. This milestone includes the implementation
and evaluation reports. The epoch 10 weights are kept separately.

## Table of Contents

- [Project Overview](#project-overview)
- [Key Features](#key-features)
- [System Architecture](#system-architecture)
- [AGRINet](#agrinet)
- [Deviation Engine](#deviation-engine)
- [Hardware Specifications](#hardware-specifications)
- [Ground Sensor Node](#ground-sensor-node)
- [Technology Stack](#technology-stack)
- [Experimental Results](#experimental-results)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Running the Application](#running-the-application)
- [API Endpoints](#api-endpoints)
- [Edge Deployment](#edge-deployment)
- [Development Roadmap](#development-roadmap)
- [Research Objectives](#research-objectives)
- [Limitations](#limitations)
- [Contributing](#contributing)

---

## Project Overview

Traditional agricultural monitoring relies heavily on manual field
inspection, making large-scale crop assessment time-consuming and
susceptible to inconsistent observations.

AGRI-GLIDE explores an integrated approach to agricultural monitoring
through autonomous aerial platforms and intelligent image analysis.

The system is designed around two interconnected subsystems.

### Aerial Intelligence System

A custom-built quadcopter equipped with a high-resolution camera and
Raspberry Pi 5 for local image acquisition and AI inference.

### Ground Intelligence System

An ESP32-based environmental monitoring node designed to collect soil
and atmospheric measurements for future agricultural decision support.

Together, these systems aim to provide a comprehensive understanding
of crop conditions through visual and environmental information.

---

## Key Features

### Computer Vision and Artificial Intelligence

- Custom hybrid CNN–Transformer architecture
- Channel and spatial attention mechanisms
- Handcrafted numerical feature extraction
- Crop-specific healthy reference baselines
- Hybrid visual and numerical feature fusion
- Multi-task neural network architecture
- 56-class known-crop classifier at epoch 10 (61 classes in the original model)
- Image quality and confidence-based filtering
- Interpretable deviation analysis

### Drone and Embedded Systems

- Custom-built quadcopter platform
- Pixhawk-based flight control
- Raspberry Pi 5 edge computing target
- Arducam Hawkeye 64 MP autofocus camera
- Offline-first processing design
- Modular hardware architecture

### Software

- FastAPI inference backend
- Web-based image upload interface
- PyTorch model training pipeline
- ONNX export functionality
- Automated testing framework
- Disease knowledge base
- Training and evaluation logging

### Planned Extensions

- Individual leaf detection from aerial imagery
- Disease region localization
- Environmental sensor integration
- LoRa-based communication
- Agricultural decision support
- Georeferenced crop health mapping

---

## System Architecture

```mermaid
flowchart TD
    A[AGRI-GLIDE] --> B[Drone Platform]
    A --> C[Ground Sensor Node]

    B --> D[Pixhawk 2.4.8]
    B --> E[Raspberry Pi 5]
    E --> F[Arducam Hawkeye 64MP]
    F --> G[Image Acquisition]
    G --> H[Leaf Detection]
    H --> I[AGRINet]

    I --> J[Visual Feature Extraction]
    I --> K[Deviation Engine]

    J --> L[Feature Fusion]
    K --> L

    L --> M[Agricultural Predictions]

    C --> N[ESP32]
    N --> O[Soil Moisture]
    N --> P[Soil pH]
    N --> Q[Temperature]
    N --> R[Humidity]

    O --> S[Environmental Analysis]
    P --> S
    Q --> S
    R --> S

    M --> T[Decision Support]
    S --> T

    T --> U[Agricultural Insights]
```

The diagram represents the intended complete system architecture.
Several components remain under development.

---

# AGRINet

## Custom Hybrid Agricultural Neural Network

AGRINet is the primary AI research component of AGRI-GLIDE.

Its architecture combines learned visual representations with
numerical measurements derived from plant imagery.

The numerical branch provides explicit information about colour,
texture, vegetation characteristics and deviation from healthy
reference samples.

The visual branch is designed to learn complex spatial and visual
patterns associated with agricultural diseases.

## Model Architecture

```text
                    Input Leaf Image
                       224 × 224
                           │
             ┌─────────────┴─────────────┐
             │                           │
             ▼                           ▼
       VISUAL BRANCH              NUMERICAL BRANCH
             │                           │
       Convolutional Stem         Feature Extraction
             │                           │
       Depthwise Separable          26 Parameters
       Convolutions                      │
             │                    Healthy Baseline
       Squeeze-Excitation               │
             │                    Deviation Engine
       CBAM Attention                    │
             │                    78-D Feature Vector
       Transformer Encoder              │
             │                    Dense Neural Network
             │                           │
       256-D Embedding             64-D Embedding
             │                           │
             └─────────────┬─────────────┘
                           │
                     Feature Fusion
                           │
                    Shared Representation
                           │
          ┌──────────┬─────┴─────┬──────────┐
          ▼          ▼           ▼          ▼
       Disease     Cause      Severity    Health
       56 Classes  5 Classes  4 Classes   Score
```

## Architecture Components

| Component | Purpose |
|---|---|
| Depthwise Separable CNN | Computationally efficient visual feature extraction |
| DFBlocks | Hierarchical feature processing |
| Squeeze-and-Excitation | Channel-wise feature recalibration |
| CBAM | Channel and spatial attention |
| Transformer Encoder | Global spatial relationship modelling |
| Deviation Engine | Quantitative leaf abnormality analysis |
| Dense Network | Numerical feature representation |
| Feature Fusion | Integration of visual and numerical information |
| Multi-Task Heads | Generation of multiple prediction outputs |

## Model Specifications

| Parameter | Configuration |
|---|---|
| Image Input | 224 × 224 × 3 |
| Numerical Input | 78 features |
| Visual Embedding | 256 dimensions |
| Numerical Embedding | 64 dimensions |
| Fusion Input | 320 dimensions |
| Disease Classes | 56 at epoch 10, 61 in the historical model |
| Cause Categories | 5 |
| Severity Categories | 4 |
| Health Output | Continuous regression |
| Framework | PyTorch |
| Training Strategy | Custom architecture from scratch |
| Deployment Target | Raspberry Pi 5 |

The auxiliary prediction heads are experimental and require further
supervision and validation.

---

# Deviation Engine

The deviation engine is a central research feature of AGRINet.

It compares measurable leaf characteristics against healthy reference
samples belonging to the corresponding crop.

This enables the model to receive explicit information about the
current leaf, healthy reference conditions and observed abnormalities.

## Extracted Features

The current implementation contains 26 numerical parameters.

| No. | Parameter |
|---:|---|
| 1 | Mean Hue |
| 2 | Hue Standard Deviation |
| 3 | Mean Saturation |
| 4 | Mean Value |
| 5 | Hue Peak |
| 6 | Saturation Drop |
| 7 | Lightness L* |
| 8 | Green-Red a* |
| 9 | Blue-Yellow b* |
| 10 | a* Deviation |
| 11 | b* Deviation |
| 12 | Excess Green |
| 13 | Excess Green Deviation |
| 14 | Normalized Difference Index |
| 15 | Red-Green Ratio |
| 16 | Disease CDI |
| 17 | GLCM Contrast |
| 18 | GLCM Correlation |
| 19 | GLCM Energy |
| 20 | GLCM Homogeneity |
| 21 | GLCM Entropy |
| 22 | LBP Uniform Ratio |
| 23 | LBP Entropy |
| 24 | Lesion Coverage |
| 25 | Lesion Count |
| 26 | Mean Lesion Size |

## Feature Extraction Techniques

- RGB colour analysis
- HSV colour space analysis
- CIELAB colour analysis
- Excess Green Index
- Gray-Level Co-occurrence Matrix (GLCM)
- Local Binary Patterns (LBP)
- Histogram analysis
- Connected component analysis
- Morphological and mask-based measurements

## Numerical Feature Fusion

The numerical input consists of three 26-dimensional vectors.

$$
F = [X, B, D]
$$

Where:

- $X$ represents the extracted leaf features.
- $B$ represents the healthy reference baseline.
- $D$ represents the calculated deviations.

$$
26 + 26 + 26 = 78
$$

For `rgb-known-v4`, each baseline is a crop-specific median fitted on
healthy training images. For a signed difference $d = X_i - B_i$, the
deviation is $d / (|d| + \max(1.4826 \times MAD_i, 0.01))$, where MAD is
the median absolute deviation. See the [frozen references](config/healthy-v4.json).

---

## Prediction Outputs

### Disease Classification

Epoch 10 predicts 56 disease and healthy classes across 15 crops.
The checkpoint carries its own label mapping. The original
[61-class mapping](artifacts/models/label_map.json) also includes Rice,
Orange and Squash. Those crops lack healthy training references and are
excluded from v4. Only the disease head received supervision at epoch 10.
The following auxiliary heads are experimental and disabled for reporting.

### Cause Classification

The model contains five cause categories.

- Fungal
- Bacterial
- Viral
- Pest
- Environmental

### Severity Estimation

The experimental severity head contains four categories.

| Level | Category |
|---:|---|
| 0 | Healthy |
| 1 | Mild |
| 2 | Moderate |
| 3 | Severe |

### Health Score

The experimental health regression head produces a normalized output
between 0 and 1, represented as a percentage.

$$
Health\ Score = Prediction \times 100
$$

Health and severity outputs require corrected supervision and
independent agricultural validation before practical use.

---

# Hardware Specifications

## Aerial Platform

The drone has been built from scratch using a modular quadcopter
architecture.

| Component | Specification |
|---|---|
| Frame | ZD550 |
| Motor Configuration | Quadrotor |
| Motors | 5010 Series – 750 KV |
| Propellers | Approximately 13-inch |
| Battery | 6S 8000 mAh LiPo |
| Flight Controller | Pixhawk 2.4.8 |
| Companion Computer | Raspberry Pi 5 |
| Memory | 8 GB RAM |
| Camera | Arducam Hawkeye 64 MP Autofocus |
| Estimated All-Up Weight | 2.2 kg |
| Construction | Custom-built |

## Edge Computing Platform

The Raspberry Pi 5 serves as the intended onboard AI processing unit.

Its responsibilities include:

- Camera management
- Image acquisition
- Image preprocessing
- Feature extraction
- Neural network inference
- Data storage
- Agricultural analysis
- Communication management

Flight stabilization remains the responsibility of the dedicated
flight controller.

The AI application is designed to remain independent of safety-critical
flight operations.

---

# Ground Sensor Node

The ground sensor node is a planned extension designed to provide
environmental context for agricultural observations.

| Hardware | Measurement |
|---|---|
| ESP32 | Data acquisition and processing |
| Capacitive Moisture Sensor | Soil moisture |
| Soil pH Sensor | Soil acidity |
| DHT Sensor | Ambient temperature |
| DHT Sensor | Relative humidity |
| LoRa Module | Proposed wireless communication |

## Proposed Decision Support

| Input Parameters | Intended Agricultural Insight |
|---|---|
| Soil moisture + Temperature | Irrigation requirements |
| Soil pH + Moisture + Temperature | Crop growth suitability |
| Humidity + Disease observations | Potential disease risk |
| Vegetation trends + Crop maturity | Harvest assessment |
| Environmental and visual anomalies | Crop stress identification |

The initial implementation will use rule-based decision-making.

Future development may introduce machine learning after sufficient
real-world environmental and agricultural data has been collected.

---

# Technology Stack

| Domain | Technologies |
|---|---|
| Programming | Python |
| Deep Learning | PyTorch |
| Computer Vision | OpenCV |
| Numerical Computing | NumPy |
| Image Analysis | Scikit-image |
| Machine Learning Evaluation | Scikit-learn |
| Model Interoperability | ONNX |
| Inference Runtime | ONNX Runtime |
| Web Backend | FastAPI |
| API Server | Uvicorn |
| Testing | Pytest |
| Embedded Computing | Raspberry Pi 5 |
| Flight Control | Pixhawk |
| IoT | ESP32 |
| Communication | LoRa (proposed) |
| Version Control | Git and GitHub |

---

# Experimental Results

## Epoch 10 known-crop validation

The CPU run trained on 54,167 images. Both rows use the same 11,615
validation images with correct crop metadata supplied from the manifest.
Scores precede image quality, confidence and crop mismatch checks.
The reserved test split remains unscored for this experiment.

| Epoch | Correct | Accuracy | Macro F1 | Weighted F1 | Healthy vs diseased accuracy |
|---|---:|---:|---:|---:|---:|
| 5 | 7,427 | 63.94% | 49.59% | 59.15% | 94.53% |
| 10 | 8,123 | 69.94% | 58.31% | 66.21% | 95.51% |

The binary score groups predictions by healthy or diseased status.
It can count a wrong disease diagnosis as correct. Seven classes had zero
recall, including tomato early blight and leaf mold. Wheat accuracy was
40.18%. Of 2,435 predictions scoring at least 90%, 12 were wrong.
Scores are uncalibrated and incorrect crop selection can change predictions.

![Training loss, validation accuracy and macro F1 over ten epochs](artifacts/epoch10/training.png)

[Summary](artifacts/epoch10/summary.json) · [Class metrics](artifacts/epoch10/epoch10/classes.csv) ·
[Confusion matrix](artifacts/epoch10/epoch10/confusion.csv) · [Crop metrics](artifacts/epoch10/epoch10/crops.csv) ·
[Loss graph](artifacts/epoch10/loss.png) · [Validation graph](artifacts/epoch10/validation.png)

Verify the published files from the repository root. The second command
requires the local inference and recovery checkpoints in their original paths.

```bash
sha256sum -c artifacts/epoch10/SHA256SUMS
sha256sum -c artifacts/epoch10/CHECKPOINTS.sha256
```

## Historical Training Performance

The original run used a different split, 61 classes and a frozen random
visual branch in its best checkpoint. Its results cannot be compared
directly with the known-crop run.

The initial experimental training pipeline produced the following
recorded results.

| Metric | Recorded Result |
|---|---:|
| Best Validation Accuracy | 83.09% |
| Test Accuracy | 82.76% |
| Macro Recall | 81.83% |
| Test Samples | 13,007 |
| Classification Classes | 61 |
| Training Device | CPU |

### Validation Accuracy by Epoch

| Phase | Epoch | Validation Accuracy |
|---|---:|---:|
| Phase 1 | 1 | 64.01% |
| Phase 1 | 2 | 76.71% |
| Phase 1 | 3 | 80.20% |
| Phase 1 | 4 | 82.42% |
| Phase 1 | 5 | 83.09% |
| Phase 2 | 1 | 79.97% |
| Phase 2 | 2 | 80.80% |
| Phase 2 | 3 | 81.14% |

### Evaluation Artifacts

- [Training Summary](artifacts/train_summary.json)
- [Evaluation Summary](artifacts/eval_summary.json)
- [Training History](artifacts/training_log.csv)

> [!IMPORTANT]
> These are historical experimental results from an earlier training
> pipeline. A subsequent technical audit identified issues involving
> frozen visual parameters, crop baseline selection and auxiliary
> target generation. The recorded results are provisional and do not
> establish real-world disease detection accuracy or edge deployment
> performance.

---

# Repository Structure

```text
AGRI-glide/
│
├── artifacts/
│   ├── models/
│   │   ├── best_model.pth
│   │   ├── agriglide.onnx
│   │   ├── agriglide.onnx.data
│   │   ├── baselines.json
│   │   ├── label_map.json
│   │   ├── cause_map.json
│   │   └── severity_map.json
│   │
│   ├── train_summary.json
│   ├── eval_summary.json
│   └── training_log.csv
│
├── config/
│   └── __init__.py
│
├── data/
│   ├── dataset.py
│   └── transforms.py
│
├── models/
│   ├── hybrid.py
│   └── deviation.py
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
│   ├── app.py
│   └── templates/
│       └── index.html
│
├── knowledge_base/
├── scripts/
├── tests/
├── utils.py
└── README.md
```

---

# Installation

## 1. Clone the Repository

```bash
git clone --branch v0.2.0-epoch10 https://github.com/coder1317/AGRI-glide.git
cd AGRI-glide
```

## 2. Create a Virtual Environment

```bash
python -m venv .venv
```

### Linux / macOS

```bash
source .venv/bin/activate
```

### Windows PowerShell

```powershell
.venv\Scripts\Activate.ps1
```

## 3. Install Dependencies

The reference CPU environment used Python 3.12 and
[these locked versions](requirements-cpu.lock). For a compatible Linux CPU host
use `python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-cpu.lock`.
For platform-specific installation follow the steps below.

```bash
python -m pip install --upgrade pip
```

Install PyTorch using the appropriate package for your operating system
and compute platform.

[Official PyTorch Installation Guide](https://pytorch.org/get-started/locally/)

Example CPU installation for Linux or Windows:

```bash
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

Install the remaining development dependencies.

```bash
python -m pip install numpy opencv-python-headless scikit-image scikit-learn
```

```bash
python -m pip install fastapi uvicorn python-multipart pillow tqdm
```

```bash
python -m pip install pytest httpx httpx2 onnx onnxruntime onnxscript
```

Dependency availability and compatibility may vary across desktop
and ARM64 platforms.

---

# Running the Application

## Start the Inference Server

For epoch 10, supply the separately stored inference checkpoint. Without
this setting the server defaults to the historical model. Select the
actual crop and upload a single leaf.

```bash
export AGRIGLIDE_CHECKPOINT="$PWD/artifacts/runs/known-v4-ofhxijio-epoch10/epoch10.pth"
python -m uvicorn server.app:app --host 127.0.0.1 --port 8000
```

Open the web interface:

```text
http://127.0.0.1:8000
```

Interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

## Run Automated Tests

```bash
python -m pytest tests -v
```

## Verify Model Availability

```bash
curl http://127.0.0.1:8000/health
```

## Submit an Image

```bash
curl -X POST \
  http://127.0.0.1:8000/api/predict \
  -F "file=@sample_leaf.jpg" -F "crop=tomato"
```

Supply the independently known field crop.
Use tomato only for a known tomato sample. Missing or unsupported crops return
an error. Treat predictions as experimental. Use a single leaf region smaller
than 16 megapixels. The API does not detect individual leaves in aerial frames.

The current API accepts image uploads up to 10 MB.

---

# API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Web interface |
| GET | `/health` | Server and model loading status |
| POST | `/api/predict` | Image classification |
| GET | `/docs` | Interactive API documentation |

The inference response may include:

- Predicted disease
- Disease confidence
- Top-five predictions
- Image quality information
- Confidence gate status
- Knowledge base information
- Inference timing

All outputs must be interpreted according to the current model's
validation status.

---

# Dataset Configuration

Use the [v1 manifest, audit results and setup instructions](dataset_manifests/v1/README.md) for reconstructed splits and paired RGB preprocessing. The folder-based workflow below describes the older data layout.

The training pipeline supports a directory-based dataset structure.

```text
dataset/
└── combined/
    ├── train/
    │   ├── Apple___Apple_scab/
    │   ├── Apple___healthy/
    │   ├── Tomato___Early_blight/
    │   └── ...
    │
    ├── val/
    │   └── ...
    │
    └── test/
        └── ...
```

Configure the dataset path using an environment variable.

### Linux / macOS

```bash
export AGRIGLIDE_DATA_DIR="/path/to/dataset/combined"
```

### Windows PowerShell

```powershell
$env:AGRIGLIDE_DATA_DIR="D:\dataset\combined"
```

The training dataset is maintained separately from this repository.

Run `python -m scripts.audit_dataset` after setting the path. It reports counts,
SHA-256 overlaps, conflicting labels and unreadable images. A nonzero exit
blocks ordinary training. Exact hashes cannot detect all augmented relatives.
Review source grouping separately. Do not edit the original split in place.

Folder-based runs use disease-only supervision and the crop-independent
`rgb-measured-v2` input described in PROJECT_CONTEXT.md. Each run gets
a fresh directory under `artifacts/runs`. The isolated `--quick_test` mode
bypasses the audit for debugging only. Its checkpoints cannot be served.
The bundled ONNX files disagree with PyTorch. Use `python -m export.export_onnx`
for a new parity-checked FP32 export under `artifacts/exports`.

---

# Edge Deployment

The primary deployment target is the Raspberry Pi 5 with 8 GB RAM.

The following inference formats are being investigated.

| Runtime | Purpose |
|---|---|
| PyTorch FP32 | Reference model |
| ONNX Runtime FP32 | Portable inference |
| Quantized ONNX | Optimized CPU execution |
| LiteRT / TFLite | Embedded inference evaluation |
| INT8 Quantization | Reduced model size and computational cost |

## Deployment Evaluation

The edge deployment process will evaluate:

- Numerical equivalence
- Classification consistency
- Inference latency
- Feature extraction latency
- Memory consumption
- CPU utilization
- Thermal behaviour
- Power consumption
- Sustained operation
- Failure recovery

The current ONNX artifact requires numerical equivalence correction
before deployment.

Actual Raspberry Pi performance remains to be established.

---

# Development Roadmap

## Phase 1 — Hardware Development

- [x] Custom drone assembly
- [x] Flight controller selection
- [x] Edge computer selection
- [x] High-resolution camera selection
- [x] Initial drone testing
- [ ] Complete integrated hardware validation

## Phase 2 — AGRINet Development

- [x] Custom CNN architecture
- [x] Attention mechanisms
- [x] Transformer integration
- [x] Deviation engine implementation
- [x] Numerical feature fusion
- [x] Multi-task prediction architecture
- [x] Initial experimental training
- [x] Initial software audit

## Phase 3 — Model Stabilization

- [ ] Correct visual branch training
- [ ] Eliminate crop baseline information leakage
- [ ] Correct health score target generation
- [ ] Validate severity supervision
- [ ] Improve dataset integrity checks
- [ ] Remove duplicate inference execution
- [ ] Establish reproducible training
- [ ] Complete regression testing
- [ ] Conduct controlled ablation studies

## Phase 4 — Edge Deployment

- [ ] Verify PyTorch and ONNX equivalence
- [ ] Evaluate model quantization
- [ ] Establish ARM64 compatibility
- [ ] Benchmark Raspberry Pi performance
- [ ] Integrate Arducam Hawkeye
- [ ] Implement failure recovery
- [ ] Validate sustained operation

## Phase 5 — Agricultural Field Validation

- [ ] Collect real agricultural imagery
- [ ] Develop individual leaf detection
- [ ] Implement disease region localization
- [ ] Evaluate real-world generalization
- [ ] Validate agricultural predictions
- [ ] Conduct integrated field trials

## Phase 6 — Ground Sensor Integration

- [ ] Obtain extension funding
- [ ] Develop ESP32 sensor node
- [ ] Calibrate environmental sensors
- [ ] Establish wireless communication
- [ ] Develop rule-based decision support
- [ ] Collect synchronized environmental data
- [ ] Investigate multimodal agricultural AI

---

# Research Objectives

AGRI-GLIDE investigates several engineering and machine learning
research questions.

### Hybrid Feature Learning

Can handcrafted agricultural measurements improve the performance
of learned visual representations?

### Deviation-Based Disease Detection

Can healthy crop references improve abnormality recognition and
prediction interpretability?

### Efficient Edge Intelligence

Can a custom CNN–Transformer architecture achieve useful agricultural
monitoring performance on resource-constrained embedded hardware?

### Multimodal Agricultural Monitoring

Can environmental observations complement visual crop analysis to
produce more reliable agricultural insights?

## Planned Ablation Studies

| Experiment | Architecture |
|---|---|
| A | CNN |
| B | CNN + Attention |
| C | CNN + Attention + Transformer |
| D | Numerical branch only |
| E | Complete AGRINet |
| F | AGRINet without crop-specific baselines |

The experiments will use consistent training and evaluation conditions
to establish the contribution of individual architectural components.

---

# Limitations

AGRI-GLIDE is currently a research and engineering prototype.

Known limitations include:

- Historical checkpoint retains randomly initialized visual parameters.
- Automatic crop identification and the benefit of deviations remain unverified.
- Health regression supervision requires correction.
- Severity estimation requires valid image-level annotations.
- The legacy ONNX files disagree with PyTorch. The exporter lacks v4 support.
- Real-world aerial disease recognition remains unverified.
- Individual leaf detection remains under development.
- Raspberry Pi performance has not yet been established.
- Environmental sensor integration remains a future extension.

The system should not be used as the sole basis for pesticide
application, disease treatment or other consequential agricultural
decisions.

---

# Contributing

Contributions and research collaborations are welcome.

Areas of interest include:

- Agricultural computer vision
- Embedded machine learning
- Explainable AI
- Model optimization
- Plant pathology
- Environmental sensing
- UAV-based agricultural monitoring
- Agricultural dataset development

When contributing:

1. Create a dedicated development branch.
2. Document significant architectural changes.
3. Preserve existing experimental artifacts.
4. Include relevant tests.
5. Report reproducible experimental results.
6. Submit changes through a pull request.

---

# Project Status

**Active Research and Development**

| Subsystem | Status |
|---|---|
| Drone Hardware | 🟡 Testing |
| AGRINet Architecture | 🟢 Implemented |
| Deviation Engine | 🟡 Validation in progress |
| Initial Model Training | 🟢 Completed |
| Model Stabilization | 🟡 Pending corrections |
| Web Application | 🟢 Implemented |
| Edge Deployment | 🟡 Pending validation |
| Camera Integration | ⚪ Planned |
| Ground Sensor Node | ⚪ Planned |
| Agricultural Field Trials | ⚪ Planned |

---

# Team

## Team AGRI-GLIDE

An interdisciplinary student engineering initiative exploring the
intersection of artificial intelligence, embedded systems, aerial
robotics and precision agriculture.

**Repository:** [AGRI-glide](https://github.com/coder1317/AGRI-glide)

---

# License

Licensing terms have not yet been specified.

Contact the project maintainers regarding reuse, redistribution,
research collaboration or commercial applications.

---

> **AGRI-GLIDE — Bringing intelligence closer to the field.**
