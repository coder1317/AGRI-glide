# AGRI-GLIDE — Comprehensive Project Document

**A drone-first crop-health intelligence system: from a leaf photo to a diagnosis, an honest confidence, and a next action.**

Team AGRI-GLIDE · Competition submission · Prepared 2026

> **One line.** AGRI-GLIDE turns a single leaf image into a crop identification, a condition assessment, and a calibrated confidence — telling a farmer *what* is wrong, *how sure* the system is, and *what to do next*.

![A leaf — the smallest unit that still carries a diagnosable signal](doc_images/hero_leaf.jpg)
*Figure 1. The leaf is the smallest unit of a crop that still carries a diagnosable signal.*

---

## How to read this document

Sections 1–3 define the problem and its scale. Section 4 explains how the problem *can* be solved, including the conventional precision-agriculture approach. Section 5 reviews what exists today and where it stops short. Sections 6–7 present AGRI-GLIDE and what makes it different.

A rule we hold ourselves to throughout: **we label every number as either measured or targeted.** Headline results come from a real held-out test set; anything we have not yet verified is marked as a target. We would rather show a real 82.8% and explain its limits than quote a number we cannot defend.

---

## 1. Problem statement

### 1.1 Disease is a timing problem

A fungal infection can move from invisible to yield-destroying in days. Early blight, late blight, rust, and blast are all far cheaper to treat at first appearance than after a canopy is infected. Detection today depends on scarce human expertise: a farmer must recognise a symptom in time, or wait for an agronomist who may cover hundreds of farms. By the time symptoms are obvious to the naked eye, yield is already lost.

### 1.2 The expertise gap is structural, not incidental

- Roughly **570 million farms** exist worldwide, and about **85% are under two hectares** (FAO, *The State of Food and Agriculture 2025*). These farms rarely have a resident agronomist.
- Around **500 million smallholders** produce much of the world's food with the least access to diagnostic support.
- Extension services are stretched thin. Diagnosis is often delayed, inconsistent, or unavailable in local languages.
- Misdiagnosis cuts both ways: untreated disease destroys yield, while over-treatment wastes money, drives pesticide resistance, and pollutes.

![Farmer in the field](doc_images/farmer.jpg)
*Figure 2. The structural expertise gap: most farms have no resident agronomist.*

### 1.3 New hardware has created a new bottleneck

RGB and multispectral agricultural drones are now cheap enough for cooperatives and mid-size farms. One flight can generate more imagery than a human can review. But raw imagery is not a diagnosis. Existing pipelines can tell that a field is *stressed*; they cannot reliably tell *which pathogen* is causing it, *how severe* it is, or *what intervention* is appropriate. The bottleneck has moved from data capture to decision-making.

### 1.4 The gap AGRI-GLIDE fills

A crop-health system that is **crop-first, confidence-aware, explainable, and edge-deployable** — built from the start for the distance, motion, and connectivity constraints of drone monitoring, rather than retrofitted from a clean lab dataset. It is designed to say *"I don't know"* when the evidence is thin, instead of guessing.

---

## 2. The damage

### 2.1 Damage to yield and livelihoods

Plant diseases do not just reduce a harvest; they arrive before the farmer can react. The consequence chain is short and brutal:

```
Disease onset  →  Delayed detection  →  Unchecked spread  →  Yield loss  →  Income loss
```

- Up to **40% of global crop production** is lost to pests and diseases every year (FAO).
- Trade losses exceed **USD 220 billion annually**, with invasive insects adding at least **USD 70 billion** (FAO).
- Even in high-income systems, losses on staple crops are severe: wheat ~21.5%, rice ~30%, maize ~22.5%, potato ~17.2%, soybean ~21.4% (Savary et al., *Nature Ecology & Evolution*, 2019).

For a smallholder, a 20–40% loss is not a margin adjustment — it is a season's income and food security.

### 2.2 Damage from the wrong response

The damage does not stop at under-detection. Systems that produce a single confident disease label, with no confidence and no explanation, cause a second kind of harm:

- **Over-treatment.** Farmers spray against a disease that is not present, paying for chemicals and exposing themselves and the environment unnecessarily.
- **Resistance and pollution.** Repeated unnecessary pesticide application accelerates resistance and contaminates soil and water.
- **Erosion of trust.** A tool that is confidently wrong once is abandoned — and the farmer returns to unaided inspection, which is where the problem started.

### 2.3 Damage from systems that cannot abstain

A classifier that always returns a label will label anything: a hand, a face, a soil patch, a blurry leaf. In a field tool this is not a minor error — it is the difference between a decision aid and a liability. Any credible system must be able to reject inputs it cannot interpret.

### 2.4 The strategic damage

Global food production must rise by roughly **50% by 2050** (FAO). Closing the loss gap is as important as growing more. Every percentage point of avoidable post-infection loss is production we do not need to create from new land, water, and fertiliser.

---

## 3. Statistics

### 3.1 The scale of the problem (published figures)

| Figure | Value | Source |
|---|---|---|
| Global crop production lost to pests and diseases | up to **40% per year** | FAO |
| Annual trade losses | **> USD 220 billion** | FAO |
| Additional losses from invasive insects | **≥ USD 70 billion** | FAO |
| Farms worldwide | **~570 million** | FAO, SOFA 2025 |
| Farms under 2 hectares | **~85%** | FAO, SOFA 2025 |
| Smallholders | **~500 million** | FAO, SOFA 2025 |
| Required increase in food production by 2050 | **~50%** | FAO |
| Staple-crop yield losses | wheat 21.5%, rice 30%, maize 22.5%, potato 17.2%, soybean 21.4% | Savary et al., 2019 |

### 3.2 What the current AGRI-GLIDE prototype has actually measured

These are results from a real, held-out evaluation — not targets.

| Metric | Value | Scope |
|---|---|---|
| Total images | **86,540** | RGB leaf images |
| Crop-condition classes | **61** | fine-grained |
| Crops represented | **18** | apple, blueberry, cherry, corn, cotton, grape, mango, orange, peach, pepper, potato, raspberry, rice, soybean, squash, strawberry, tomato, wheat |
| Train / validation / test split | 60,555 / 12,978 / 13,007 | held-out test set |
| **Test accuracy** | **82.76%** | 13,007 unseen images, 61 classes |
| **Macro recall** | **81.83%** | equal weight per class |
| Best validation accuracy | 83.09% | model-selection split |
| Inference latency | **~239 ms** | single image, CPU |
| Model size | **~5.6M parameters** | custom CNN, GPU-ready |
| Selected checkpoint | epoch 5 | phase-1 weights; later fine-tuning did not improve |

![Dataset composition](doc_images/fig_dataset.png)
*Figure 3. Dataset composition: 86,540 images, 61 crop-condition classes, 18 crops.*

![Measured results](doc_images/fig_metrics.png)
*Figure 4. Held-out accuracy, macro recall, and measured CPU inference latency.*

**Honest reading.** 82.8% across 61 fine-grained classes is a credible baseline, but it is not the finish line. Per-class recall exposes the hard cases: Wheat Aphid 36.8%, Tomato Early Blight 40.6%, Apple Scab 43.9%, Tomato Leaf Mold 47.0%, Wheat Brown Rust 47.1%. These are precisely the classes where visual similarity and class imbalance bite. We publish them because a system that only looks good in aggregate is not ready for a field.

### 3.3 What is verified today vs. what is still a target

- ✅ End-to-end upload → prediction → JSON response works.
- ✅ Non-leaf and low-quality inputs are gated to `unknown` rather than forced into a disease class.
- ✅ Multi-task outputs (condition, cause, severity, health) are produced and returned.
- ✅ Model, label map, baselines, and thresholds load together at serving time.
- ✅ ONNX export path exists for portable, edge-friendly inference.
- ⏳ Drone-frame accuracy: **not yet validated** — needs field capture at target distance.
- ⏳ Independent severity labels: **not yet available** — severity is currently class-level, and we say so.

---

## 4. How the problem can be solved

The solution space has three layers. Each layer answers a progressively more useful question.

### 4.1 Layer 1 — Sense and observe (the precision-agriculture baseline)

The conventional engineering answer is an integrated monitoring system: ground sensors and an aerial platform feed a decision module. A representative design — the *Drone-Assisted Agricultural Field Monitoring System* reviewed for this document — has three nodes:

- **Ground Sensor Node ("the feelers")** — an ESP32 microcontroller collects soil moisture (capacitive probe), soil pH, air temperature, and humidity at regular intervals.
- **Drone Imaging System ("the eyes")** — a quadcopter with a flight controller, GPS module, and high-resolution RGB camera, engineered for stable flight so downstream image processing gets high-fidelity data.
- **Data Processing & Decision Module ("the brain")** — aggregates the streams into decisions.

Its image-processing strategy is a linear pipeline: **raw RGB → HSV colour space → green-region isolation**. The core metric is the Vegetation Health Index:

```
VHI = (number of green pixels / total pixels) × 100
```

Low VHI is read as stress or damage; high VHI as healthy, dense vegetation. A logic matrix then combines inputs:

| Inputs | Output |
|---|---|
| Soil pH + moisture + temperature | Crop growth feasibility |
| VHI trends + crop maturity | Harvest recommendation |
| High humidity + low VHI | Spoilage risk detection |

This is a legitimate, well-engineered answer to the question *"Is the crop healthy overall, and is it ready to harvest?"* It shifts farming from subjective observation to digital precision, and it demonstrates real interdisciplinary integration of embedded systems, control systems, signal processing, and system integration.

![Precision-agriculture monitoring ecosystem](doc_images/precision_ecosystem.png)
*Figure 5. Conventional precision-agriculture architecture reviewed for this document: ground sensor node, drone imaging system, and data-processing/decision module (source: academic project explanation).*

![Vegetation Health Index](doc_images/precision_vhi.png)
*Figure 6. The Vegetation Health Index maps green-pixel ratio to a stress score — a useful signal, but a measure of greenness, not a pathogen diagnosis.*

**But it answers the wrong question for disease control.** VHI measures *how much green* is present. It cannot identify *which pathogen* is attacking, *which crop* a leaf belongs to, *how severe* an infection is, or *what treatment* to apply. A field can be green and still be harbouring early blight. Greenness is a stress indicator, not a diagnosis.

### 4.2 Layer 2 — Classify the image

The next step is a vision model trained on labelled leaf images that returns a disease name. This answers *"what disease is this?"* and is the basis of most plant-disease apps. It is necessary, but on its own it has three weaknesses:

- **It always answers.** A single classifier forced to choose among N classes will label a hand or a soil patch as "diseased" with some confidence.
- **It is opaque.** A label with a confidence bar gives the farmer no reason to trust or act on it.
- **It is brittle at distance.** Drone frames contain small, overlapping, motion-blurred leaves — unlike the clean close-ups most models were trained on.

### 4.3 Layer 3 — Decide with evidence and abstention

A field-ready system must combine the image with an independent source of evidence, know when the two agree, and refuse to decide when they do not. It must:

1. Gate input quality and reject non-leaf images.
2. Identify the crop.
3. Assess condition against healthy and diseased reference profiles.
4. Fuse image evidence and measured evidence, with an explicit option to abstain.
5. Explain the decision in plain language and attach an actionable recommendation.
6. Run on the hardware the drone or field tablet already carries, without cloud connectivity.

This third layer is what AGRI-GLIDE is built to deliver.

---

## 5. Existing solutions

### 5.1 The landscape

| Approach | What it does | Where it stops |
|---|---|---|
| **Manual scouting / agronomist visit** | Human visual inspection and experience | Slow, expensive, scarce, inconsistent; cannot scale to large fields |
| **Generic drone monitoring systems** (e.g. the VHI-based design in §4.1) | Sense environment, capture aerial imagery, quantify greenness, recommend harvest | Measures vegetation *stress*, not *pathogen identity*; no crop/condition/treatment output |
| **Single-label plant-disease apps** | Return one disease name + confidence from a leaf photo | Forced labels on non-leaves; no explanation; no crop-first reasoning; usually cloud-dependent |
| **Cloud AI platforms** | Centralised image analysis with heavy pretrained models | Need connectivity the field often lacks; opaque; not tuned for drone-distance imagery |

### 5.2 The common gaps

Across all of these, five gaps recur:

1. **No abstention.** They must always produce an answer, so they mislabel non-leaves and uncertain cases.
2. **No explanation.** A confidence bar is not a reason; farmers cannot calibrate trust.
3. **No crop/condition separation.** A flat disease classifier cannot say *"this is a tomato, but I cannot tell the condition."*
4. **No edge-first design.** Cloud dependence fails exactly where connectivity is weakest.
5. **No drone-distance validation.** Clean lab images do not represent aerial captures.

### 5.3 The opportunity

No existing approach combines **specific disease diagnosis** with **calibrated honesty** and **explainable evidence** on **edge hardware**. That combination is the space AGRI-GLIDE occupies.

---

## 6. Our solution

### 6.1 What the user does

Upload or capture a leaf photo. That is the entire input — **no crop name required**.

### 6.2 What they get back

Three outcomes, by design:

| Status | Meaning | What the user sees |
|---|---|---|
| `accepted` | Crop and condition both supported | Diagnosis + confidence + treatment guidance |
| `partial` | Crop known, condition unresolved | "This is a tomato. The condition is unclear — take a closer photo of the affected leaf." |
| `unknown` | Not enough evidence, or not a leaf | A reason and a next action. **No raw disease guesses.** |

![Three decision states](doc_images/fig_states.png)
*Figure 7. The three designed outcomes: accepted, partial, and unknown.*

![Example outputs](doc_images/fig_montage.png)
*Figure 8. Example leaf images and system outputs.*

The `partial` and `unknown` states are the product, not an edge case. A tool that says *"I'm not sure, here's what to do"* is more useful — and more trustworthy — than one that is confidently wrong.

The full journey: **capture → quality gate → crop identification → condition assessment → fusion → explanation → action**, with pathogen, treatment, and prevention guidance drawn from a built-in knowledge base of 61 diseases.

### 6.3 How it works: two experts who must agree

**Expert 1 — the eyes (AGRI-Net).** A custom convolutional neural network, trained from scratch on leaf data, looks at the image and proposes a disease and ranked alternatives. It is fast and strong at pattern recognition, but — like any single model — can be overconfident.

**Expert 2 — the measurer (deviation engine).** Instead of viewing the whole picture, it measures 26 specific leaf properties: HSV/Lab colour balance, Excess Green and NDI vegetation indices, GLCM and LBP texture, and lesion coverage, count, and size. It compares those measurements to **reference profiles** — what a healthy leaf of that crop typically measures, and what a diseased leaf typically measures. The result is a **78-dimensional vector**:

| Indices | Length | Meaning |
|---|---|---|
| 0–25 | 26 | Raw measurements from the leaf |
| 26–51 | 26 | Healthy baseline for the matching crop |
| 52–77 | 26 | Deviation from that baseline |

**The decision.** If both experts agree, the system accepts the answer. If the measurer finds strong evidence for a different condition, it can revise the eyes' guess. If the evidence is thin — a blurry photo, a crop with no reference profile, a leaf that could be two diseases — the system says so instead of guessing.

**Why two experts beat one.** The eyes can be fooled by background, lighting, or a similar-looking disease. The measurer is grounded in physical properties of the leaf. When they disagree, that disagreement is itself information — and it is exactly where a single model would have been silently wrong. Unlike the VHI approach in §4.1, which only counts green pixels, the deviation engine measures *how far a specific leaf has drifted from healthy* across colour, texture, and lesion shape.

### 6.4 Architecture

```
                 ┌─────────────────────────────┐
  Leaf image ───▶│  Quality & leaf-likeness gate│──▶ reject (reason)
                 └──────────────┬──────────────┘
                                │
                 ┌──────────────▼──────────────┐
                 │  AGRI-Net CNN (image branch) │──▶ crop / disease candidates
                 └──────────────┬──────────────┘
                                │
        ┌───────────────────────▼────────────────────────┐
        │  Deviation engine: 26 measurements → 78-dim     │
        │  vector compared to healthy & diseased profiles │
        └───────────────────────┬────────────────────────┘
                                │
                 ┌──────────────▼──────────────┐
                 │  Fusion: confirm / revise /  │
                 │  abstain                     │
                 └──────────────┬──────────────┘
                                │
                 ┌──────────────▼──────────────┐
                 │  Response: crop, condition,  │
                 │  confidence, explanation     │
                 └─────────────────────────────┘
```

![End-to-end pipeline](doc_images/fig_pipeline.png)
*Figure 9. End-to-end AGRI-GLIDE pipeline: quality gate, AGRI-Net, deviation engine, fusion, and response.*

- **AGRI-Net image branch:** stem → depthwise DFBlock stages with SE → CBAM attention → transformer encoder → 256-dim embedding.
- **Numeric branch:** 78-dim deviation vector → MLP → 64-dim embedding.
- **Fusion:** concatenated into multi-task heads for disease (61), cause (5), severity (4), and a health score.
- **No pretrained weights.** AGRI-Net is trained from scratch on plant-leaf data — a deliberate design and IP choice that avoids inheriting a pretrained model's bias toward non-leaf cues.

![AGRI-Net overall architecture](doc_images/agrinet_overall.png)
*Figure 10. AGRI-Net: the custom from-scratch architecture.*

![DFBlock with attention](doc_images/agrinet_dfblock.png)
*Figure 11. Depthwise DFBlock with SE and CBAM attention.*

![Fusion and outputs](doc_images/agrinet_fusion.png)
*Figure 12. Feature fusion and the four multi-task output heads.*

### 6.5 Stack and deployment

- **Modelling:** PyTorch (CPU-trained prototype; GPU-ready), ~5.6M parameters.
- **Vision features:** OpenCV + scikit-image.
- **Serving:** FastAPI — `/health`, `/api/status`, `/api/predict`, with CORS and proper 400/503/500 responses.
- **Interface:** lightweight browser uploader with retry handling.
- **Export:** ONNX for portable, edge-friendly inference.
- **Target hardware:** Raspberry Pi 5 (8 GB) class; drone payload in the next phase. INT8 TFLite conversion is the deployment target (**not yet completed** — stated as a target, not an achieved result).

### 6.6 Honest limitations (what we are fixing)

We consider these part of the engineering record, not fine print:

1. **Train/serve feature parity.** During training the deviation vector used the true crop's baseline; at serving the crop is predicted, and a neutral fallback was passed instead. Fixing this mismatch is the top priority for v2 and is expected to improve real-world accuracy.
2. **Health score.** The health parameter is currently derived from a placeholder rather than a fully learned target, so the health output should not be treated as validated.
3. **Severity labels.** Severity is class-level, not independently labelled per image. We hold back strong severity claims until independent ground truth exists.
4. **Drone-frame validation.** All measured numbers are on close-up leaf images. Accuracy at drone distance is untested.
5. **Coverage gaps.** Healthy baselines exist for 15 of the 18 crops (orange, rice, and squash lack them), and a small number of cause-map entries need correction.
6. **Engineering debt.** A few modules need cleanup (a duplicated model forward pass, and tests written in pytest style that a `unittest` discovery run does not collect). None of these affect the published headline numbers, but they are on the list.

The v2 contract — a formal `accepted` / `partial` / `unknown` API, per-crop × condition reference profiles, and a trained deviation scorer — is specified but **not yet implemented** in the current prototype. We distinguish the working v1 system from the v2 target explicitly.

---

## 7. Differentiation

### 7.1 Head-to-head

| Dimension | Manual / VHI drone monitoring | Typical disease app | **AGRI-GLIDE** |
|---|---|---|---|
| Question answered | Is the crop stressed / ready to harvest? | Which disease is this? | Which crop, which condition, how sure, what next |
| Output | Vegetation index, harvest/risk flags | One label + confidence bar | Crop + condition independently + calibrated status + explanation |
| Uncertainty | None | Confidence bar only | Explicit `accepted` / `partial` / `unknown` |
| Non-leaf input | Not applicable | Forced into a disease class | Rejected with a reason |
| Reasoning | Green-pixel ratio | Black box | Deviation signature in plain language |
| Crop identification | Not from imagery | User usually supplies it | Inferred automatically |
| Evidence | Single measurement (greenness) | Single model | Image evidence + 26 physical measurements fused |
| Deployment | Embedded ground node + drone | Usually cloud | Designed for edge / drone hardware, ONNX export path |
| Crop-first decomposition | No | No | Yes — a diseased leaf can still support the correct crop |

### 7.2 Our defensible position

1. **Custom architecture.** AGRI-Net is built from scratch — depthwise DFBlocks, SE, CBAM attention, and a transformer stage — not a fine-tuned ImageNet model. This is a deliberate design and patentability choice.
2. **Dual-evidence decision layer.** The confirm / revise / abstain logic, and the reference profiles it depends on, are the hard part to copy. Anyone can train a classifier; calibrating *when to trust it* is the moat.
3. **Crop-first decomposition.** Separating "which crop" from "which condition" means a diseased leaf can still yield the correct crop — a failure mode flat 61-class classifiers handle badly.
4. **Explainability grounded in measurement.** The deviation signature is computed from real leaf properties, so the system can explain *why* it reached a conclusion in terms a farmer or agronomist can check.
5. **Built for the field, not the lab.** Quality gating, abstention, and edge targets are architectural, not afterthoughts.

### 7.3 Why this matters to a judge

Most entrants will show a classifier with a higher number on a clean dataset. AGRI-GLIDE shows something harder and more valuable: a system that knows the limits of its own answer, explains its reasoning, and is designed for the conditions a field actually presents. The 82.8% is real. The honesty about what it cannot yet do is real too. That combination — **accuracy plus calibrated honesty plus explainability** — is what turns a demo into a tool a farmer can trust.

---

## 8. Evidence and verification (summary)

- Test accuracy **82.76%** on **13,007** held-out images across **61** classes; macro recall **81.83%**.
- **~239 ms** measured CPU inference for a single image; **~5.6M** parameters.
- End-to-end upload → prediction → JSON verified; non-leaf inputs gated to `unknown`.
- Model, label map, baselines, and thresholds load together at serving time; ONNX export path verified.
- Published per-class weaknesses (§3.2) and known engineering gaps (§6.6) are disclosed rather than hidden.

**Not yet claimed:** drone-distance accuracy, INT8 edge latency, independent severity validation, health-score validity. Each is a labelled next milestone, not a current result.

---

## 9. Roadmap and ask

| Phase | Milestone | Status |
|---|---|---|
| Now | Working prototype: 61 classes, upload workflow, API, web UI, 82.8% test accuracy | Done (measured) |
| Next (0–3 mo) | Fix train/inference feature parity; retrain; re-evaluate | In progress |
| | Reference profiles per crop × condition; trained deviation scorer | Planned |
| | Formal `accepted` / `partial` / `unknown` API contract | Planned |
| 3–6 mo | Field pilot with partner farms; close-up field images | Planned |
| | Calibrate thresholds on validation data; publish evaluation | Planned |
| 6–12 mo | Drone-frame pipeline: detection → per-leaf classification | Planned |
| | Raspberry Pi 5 / INT8 deployment; latency and memory benchmarks | Planned |
| | Independent severity labels; validate health score | Planned |

![Roadmap](doc_images/fig_roadmap.png)
*Figure 13. Roadmap from the working prototype to a field-ready system.*

**We are looking for:** pilot access to 2–3 farms or cooperatives for field-image collection and ground truth; mentorship on agronomy validation; compute and drone hardware for the field pilot; and introductions to drone platforms and agri-input companies.

**Success in 12 months:** a validated, edge-deployable crop-health system a cooperative can use in the field, with published evidence that it beats a CNN-only baseline on real decisions — and knows when to abstain.

---

## 10. Sources

- FAO, *Plant Production and Protection* — up to 40% of global crop production lost to pests and diseases; > USD 220 billion in trade losses; ≥ USD 70 billion from invasive insects.
- FAO, *The State of Food and Agriculture 2025* — ~570 million farms; ~85% under 2 ha; ~500 million smallholders.
- Savary et al., *Nature Ecology & Evolution* (2019) — global yield losses: wheat 21.5%, rice 30%, maize 22.5%, potato 17.2%, soybean 21.4%.
- FAO — global food production must rise ~50% by 2050.
- *Drone-Assisted Agricultural Field Monitoring System: An Integrated Approach to Embedded Systems and Aerial Imaging* — academic project explanation reviewed for §4.1 (ESP32 ground sensing, quadcopter imaging, RGB→HSV green-region isolation, VHI, decision matrix).
- AGRI-GLIDE internal artifacts — `eval_summary.json`, `train_summary.json`, label maps, baselines, model checkpoints (measured results in §3.2).

---

*All technical claims are scoped to the current prototype. Targets are labelled as targets.*
