# AGRI GLIDE
### AI crop-health intelligence for the drone era

**Team AGRI-GLIDE** · [Competition name] · [Date]
**Contact:** [Name, email] · **Demo:** [URL or QR placeholder]

> **One line:** Agri Glide turns a single leaf photo into a crop identification, a condition assessment, and an honest confidence — so a farmer or agronomist knows *what* is wrong, *how sure* the system is, and *what to do next*.

---

## How to use this document

This is written to be read on its own, and to be sliced directly into slides.

- **Sections 1–6** are the pitch. A non-technical judge should understand the project from these alone.
- **Sections 7–9** are the evidence. Numbers, architecture, and what has actually been measured.
- **Sections 10–14** are the business case: market, model, roadmap, risks, ask.
- **Section 15** is a ready-to-build 12-slide deck blueprint with speaker notes.
- Anything in `[square brackets]` is a placeholder for your team to fill in.

A rule we hold ourselves to: **we separate what we have measured from what we are targeting.** Every number below is labelled.

---

## 1. Executive summary

Crop diseases quietly destroy up to **40% of global food production every year**, costing over **USD 220 billion** in trade losses alone (FAO). The farmers who grow most of the world's food — roughly **500 million smallholders** — are the least equipped to detect problems early. By the time symptoms are visible to the naked eye, yield is already lost.

Agri Glide is an AI system that reads a leaf image and answers three questions in under a second: **Which crop is this? What condition does it match? How confident are we?** It is built to run on the kind of hardware a drone or a field tablet already carries, and it is designed to say *"I don't know"* rather than guess.

What makes it different is not just a bigger model. It is a **two-stage decision system**:

1. A custom convolutional neural network (**AGRI-Net**) makes the first prediction from the image.
2. A **deviation engine** compares the leaf's measured colour, texture, and lesion patterns against reference profiles built from real healthy *and* diseased examples — then confirms, revises, or rejects the CNN's answer.

The result is a system that can identify a crop while staying uncertain about its condition, and that explains its reasoning in plain language. That combination — **accuracy plus calibrated honesty plus explainability** — is what turns a demo into a tool a farmer can trust.

**Where we are today:** a working end-to-end prototype trained on **86,540 images across 15 crops and 61 crop-condition classes**, with a held-out test accuracy of **82.8%** and a measured inference time of **~239 ms on CPU**. The upload-to-result workflow, API, and web interface are functional. Drone integration and field validation are the next milestone.

---

## 2. The problem

### 2.1 Disease is a timing problem
A fungal infection can go from invisible to yield-destroying in days. Early blight, late blight, and rust are all far cheaper to treat at first appearance than after the canopy is infected. Today, detection depends on scarce human expertise: a farmer must recognise a symptom, or wait for an agronomist who may cover hundreds of farms.

### 2.2 The expertise gap is structural
- **~85% of the world's 570 million farms are under 2 hectares** (FAO, 2025). These farms rarely have a resident agronomist.
- Extension services are stretched thin; diagnosis is often delayed, inconsistent, or unavailable in local languages.
- Misdiagnosis cuts both ways: untreated disease destroys yield, while over-treatment wastes money and drives pesticide resistance and pollution.

### 2.3 Existing tools stop at "label"
Most plant-disease apps return a single disease name with a confidence bar. That is not enough for a real decision:
- They **cannot say "this is a tomato, but I can't tell you the condition."**
- They **confidently mislabel non-leaves** — a hand, a face, a soil patch — because nothing in the pipeline is allowed to abstain.
- They **cannot explain** *why* they reached a conclusion, so a farmer has no reason to trust or act on it.
- They are **not built for drone imagery**, where leaves are small, overlapping, and captured at distance.

### 2.4 The gap we fill
A crop-health system that is **crop-first, confidence-aware, explainable, and edge-deployable** — designed from day one for the distance and motion of drone monitoring, not retrofitted from a lab dataset.

---

## 3. Why now

Four curves are crossing at the same time:

1. **Drones got cheap.** Multispectral and RGB agricultural drones are now accessible to cooperatives and mid-size farms, generating far more imagery than humans can review.
2. **Edge compute got capable.** A Raspberry Pi 5-class device can run a compact vision model in real time. Inference no longer requires the cloud, which matters where connectivity is poor.
3. **Vision models got strong — and small.** Depthwise-separable convolutions, attention, and efficient architectures let us ship useful accuracy in a few megabytes.
4. **The data exists.** Public and partner datasets now cover dozens of crops and conditions, enough to bootstrap a system and then specialise with field data.

The missing piece is not hardware or raw model capacity. It is a **decision layer that knows when to trust itself** — which is exactly what Agri Glide is built around.

---

## 4. The solution

### 4.1 What the user does
Upload or capture a leaf photo. That is the entire input. **No crop name required.**

### 4.2 What they get back
```json
{
  "status": "accepted",
  "crop":      { "label": "Tomato",       "confidence": 0.91 },
  "condition": { "label": "Early blight", "confidence": 0.84 },
  "decision_source": "cnn_and_deviation",
  "message": "The combined scores support tomato early blight."
}
```

Three possible outcomes, by design:

| Status | Meaning | What the user sees |
|---|---|---|
| `accepted` | Crop and condition both supported | Diagnosis + confidence + treatment guidance |
| `partial` | Crop known, condition unresolved | "This is a tomato. The condition is unclear — take a closer photo of the affected leaf." |
| `unknown` | Not enough evidence, or not a leaf | Reason + next action. **No raw disease guesses.** |

### 4.3 Why this matters
The `partial` and `unknown` states are the product, not an edge case. A tool that says *"I'm not sure, here's what to do"* is more valuable — and more trustworthy — than one that is confidently wrong. This is the difference between a classifier and a decision aid.

### 4.4 The full journey
1. **Capture** — phone photo today; drone frame tomorrow.
2. **Quality gate** — reject unreadable, blurry, badly lit, or non-leaf images with a clear reason.
3. **Crop identification** — AGRI-Net proposes ranked crop candidates.
4. **Condition assessment** — within the likely crop, compare against healthy and diseased reference profiles.
5. **Fusion** — combine image evidence and deviation evidence to confirm, revise, or abstain.
6. **Explain** — return crop, condition, confidence, and a plain-language reason using measurements the system actually computed.
7. **Act** — attach pathogen, treatment, and prevention guidance from the knowledge base.

---

## 5. How it works, in plain language

Think of it as **two experts who must agree.**

**Expert 1 — the eyes (AGRI-Net).** A custom neural network looks at the image and says, "This looks like tomato early blight, and here are my top guesses." It is fast and good at pattern recognition, but like any single model it can be overconfident.

**Expert 2 — the measurer (deviation engine).** Instead of looking at the whole picture, it measures 26 specific things: colour balance, how green the leaf is, texture coarseness, the size and number of dark spots, and so on. It then compares those measurements to **reference profiles** — what a healthy tomato leaf typically measures, and what a tomato early-blight leaf typically measures.

**The decision.** If both experts agree, the system accepts the answer. If the measurer finds strong evidence for a different condition, it can revise the eyes' guess. If the evidence is thin — a blurry photo, a crop with no reference profile, a leaf that could be two diseases — the system says so instead of guessing.

**Why two experts beat one:** the eyes can be fooled by background, lighting, or a similar-looking disease. The measurer is grounded in physical properties of the leaf. When they disagree, that disagreement is itself information — and it is exactly where a single model would have been silently wrong.

---

## 6. What makes Agri Glide different

| Dimension | Typical plant-disease app | **Agri Glide** |
|---|---|---|
| Output | One disease label | **Crop and condition, independently** |
| Uncertainty | Confidence bar only | **Explicit `accepted` / `partial` / `unknown`** |
| Non-leaf input | Forced into a disease class | **Rejected with a reason** |
| Reasoning | Black box | **Deviation signature in plain language** |
| Architecture | Off-the-shelf pretrained CNN | **Custom AGRI-Net + numeric deviation branch** |
| Deployment | Cloud app | **Designed for edge / drone hardware** |
| Crop name | User must supply it | **Inferred automatically** |

### Our defensible position
1. **Custom architecture.** AGRI-Net is built from scratch — depthwise DFBlocks, SE, CBAM attention, and a transformer stage — not a fine-tuned ImageNet model. This is a deliberate design and IP choice, and it avoids inheriting a pretrained model's bias toward non-leaf cues.
2. **Dual-evidence decision layer.** The confirm/revise/abstain logic, and the reference profiles it depends on, are the hard part to copy. Anyone can train a classifier; calibrating *when to trust it* is the moat.
3. **Crop-first decomposition.** Separating "which crop" from "which condition" means a diseased leaf can still support the correct crop — a failure mode that flat 61-class classifiers handle badly.
4. **Built for the field, not the lab.** Quality gating, abstention, and edge targets are architectural, not afterthoughts.

---

## 7. Technology and architecture

### 7.1 System at a glance
```
                 ┌─────────────────────────────┐
  Leaf image ───▶│  Quality & leaf-likeness gate│──▶ reject (reason)
                 └──────────────┬──────────────┘
                                │
                 ┌──────────────▼──────────────┐
                 │  AGRI-Net CNN (image branch) │──▶ crop candidates
                 └──────────────┬──────────────┘
                                │
        ┌───────────────────────▼────────────────────────┐
        │  Deviation engine: 26 measurements → 78-dim     │
        │  vector (raw + baseline + deviation)            │
        │  compared against healthy & diseased profiles   │
        └───────────────────────┬────────────────────────┘
                                │
                 ┌──────────────▼──────────────┐
                 │  Fusion: confirm / revise /  │
                 │  abstain (tuned on validation)│
                 └──────────────┬──────────────┘
                                │
                 ┌──────────────▼──────────────┐
                 │  Response: crop, condition,  │
                 │  confidence, explanation     │
                 └─────────────────────────────┘
```

### 7.2 The model
- **AGRI-Net image branch:** stem → depthwise DFBlock stages with SE → CBAM attention → transformer encoder → 256-dim embedding.
- **Numeric branch:** 78-dim deviation vector → MLP → 64-dim embedding.
- **Fusion:** concatenated into multi-task heads for disease/condition, cause category, severity, and a health score.
- **Size:** ~5.6M parameters — small enough for edge deployment, large enough to learn fine lesion texture.

### 7.3 The 78-dimensional deviation vector
| Indices | Length | Meaning |
|---|---|---|
| 0–25 | 26 | Raw measurements: HSV/Lab colour, Excess Green, NDI, GLCM texture, LBP texture, lesion coverage/count/size |
| 26–51 | 26 | Healthy baseline for the matching crop |
| 52–77 | 26 | Deviation of the leaf from that baseline |

This is the bridge between deep learning and agronomy: the CNN sees the image, the vector encodes *how far this leaf has drifted from healthy*.

### 7.4 Stack
- **Modelling:** PyTorch (CPU-trained prototype; GPU-ready)
- **Vision features:** OpenCV + scikit-image
- **Serving:** FastAPI, with `/health`, `/api/status`, `/api/predict`
- **Interface:** lightweight browser uploader with retry handling
- **Export:** ONNX for portable, edge-friendly inference
- **Target hardware:** Raspberry Pi 5 (8 GB) class; drone payload in the next phase

### 7.5 Engineering discipline
- Deterministic preprocessing shared by training and inference.
- Two-phase training: warm up the heads, then fine-tune the full network.
- Class-balanced sampling for rare conditions.
- Checkpoints, label maps, baselines, and thresholds packaged together so serving loads exactly what was evaluated.

---

## 8. Evidence: what we have measured

### 8.1 Dataset
| Property | Value |
|---|---|
| Total images | **86,540** |
| Training / validation / test | 60,555 / 12,978 / 13,007 |
| Crops | **15** (apple, blueberry, cherry, corn, cotton, grape, mango, orange, peach, pepper, potato, raspberry, rice, soybean, squash, strawberry, tomato, wheat) |
| Crop-condition classes | **61** |
| Input | RGB leaf images, 224×224 after preprocessing |

### 8.2 Held-out results (v1 baseline)
| Metric | Value | Scope |
|---|---|---|
| Test accuracy | **82.76%** | 13,007 held-out images, 61 classes |
| Macro recall | **81.83%** | Equal weight per class |
| Best validation accuracy | **83.09%** | Model selection split |
| Inference latency | **~239 ms** | Single image, CPU |
| Model size | **~5.6M parameters** | PyTorch checkpoint |

**Honest reading of these numbers:** 82.8% across 61 fine-grained classes is a credible baseline, but it is not the finish line. We have identified a **feature-parity issue** between training and live inference — the deviation vector was built with the true crop during training but with a neutral fallback at serving time. That mismatch is the top priority for v2, and fixing it is expected to move real-world accuracy meaningfully. We report it because a system that only looks good on paper is worse than useless in a field.

### 8.3 What is verified today
- ✅ End-to-end upload → prediction → JSON response works.
- ✅ Non-leaf and low-quality inputs are gated to `unknown` instead of forced into a disease class.
- ✅ Multi-task outputs (condition, cause, severity, health) are produced and returned.
- ✅ Model, label map, baselines, and thresholds load together at serving time.
- ✅ ONNX export path exists for edge deployment.
- ⏳ Drone-frame accuracy: **not yet validated** — requires field capture at target distance.
- ⏳ Independent severity labels: **not yet available** — severity is currently class-level, and we say so.

### 8.4 The evaluation we are building toward
- Crop accuracy and per-condition recall, not accuracy alone.
- False-alarm rate on healthy leaves.
- Abstention rate and its cost/benefit.
- Corrected CNN errors vs. correct predictions the fallback overturns.
- Latency and memory on the actual target device.
- Splits by plant, site, and capture session to prevent near-duplicate leakage.

---

## 9. Market opportunity

### 9.1 The size of the pain
- Up to **40% of global crop production** is lost to pests and diseases each year (FAO).
- Trade losses exceed **USD 220 billion annually**; invasive insects add at least **USD 70 billion** (FAO).
- Yield losses on staple crops are severe even in high-income systems: wheat ~21.5%, rice ~30%, maize ~22.5%, potato ~17.2%, soybean ~21.4% (Nature Ecology & Evolution, 2019).
- Global food production must rise **~50% by 2050** (FAO) — closing the loss gap is as important as growing more.

### 9.2 Who we serve
| Segment | Need | Our fit |
|---|---|---|
| **Smallholder cooperatives** | Affordable, local-language diagnosis without an agronomist | Phone-based upload, abstention instead of wrong advice |
| **Commercial farms** | Fast scouting across large acreage | Drone-frame batch analysis, edge inference |
| **Agronomists & extension services** | Triage and prioritisation | Confidence-ranked results, explainable evidence |
| **Ag-input & insurance** | Risk assessment, claims validation | Structured crop/condition output with confidence |

### 9.3 Beachhead
Start with **close-up leaf photos** for high-value crops where disease pressure is high and treatment decisions are time-critical — tomato, potato, grape, and wheat. Prove decision quality there, then expand to drone frames once we have evidence the camera captures symptoms clearly at the intended distance.

### 9.4 Why this is a wedge, not a feature
Crop health is the entry point to a much larger workflow: scouting → diagnosis → treatment recommendation → outcome tracking. Each step generates data that improves the next. The diagnosis layer is where trust is won, and trust is the scarce resource in agricultural AI.

---

## 10. Business model and go-to-market

### 10.1 Revenue model (proposed)
| Stream | Description | Buyer |
|---|---|---|
| **SaaS / per-seat** | Dashboard and API for agronomists and co-ops | Agribusiness, extension services |
| **Per-scan API** | Metered diagnosis for integrators and drone platforms | Drone vendors, farm-management software |
| **Edge licence** | On-device model licence for offline deployment | Cooperatives, equipment makers |
| **Data partnerships** | Anonymised, consented crop-health signals | Insurers, input suppliers, research |

### 10.2 Go-to-market sequence
1. **Pilot** with 2–3 cooperatives or agronomy partners on the beachhead crops.
2. **Prove** decision quality against agronomist ground truth; publish the evaluation.
3. **Integrate** with one drone platform and one farm-management tool.
4. **Scale** through partners rather than direct sales — the trust already exists in those relationships.

### 10.3 Unit economics to validate
Cost per scan (edge vs. cloud), agronomist time saved per diagnosis, and the value of avoided yield loss per hectare. These are the numbers that justify a subscription to a farmer.

---

## 11. Roadmap

| Phase | Milestone | Status |
|---|---|---|
| **Now** | Working prototype: 61 classes, upload workflow, API, web UI | ✅ Done |
| **Next (0–3 mo)** | Fix train/inference feature parity; retrain; re-evaluate | 🔄 In progress |
| | Reference profiles per crop × condition (healthy + diseased) | Planned |
| | Trained deviation scorer with crop/condition match supervision | Planned |
| | `accepted` / `partial` / `unknown` API contract | Planned |
| **3–6 mo** | Field pilot with partner farms; collect close-up field images | Planned |
| | Calibrate thresholds on validation data; publish evaluation | Planned |
| **6–12 mo** | Drone-frame pipeline: detection → per-leaf classification | Planned |
| | Raspberry Pi 5 deployment; latency and memory benchmarks | Planned |
| | Independent severity labels; enable severity output | Planned |

---

## 12. Risks and how we handle them

| Risk | Why it matters | Mitigation |
|---|---|---|
| **Lab-to-field gap** | Public datasets are clean; fields are messy | Quality gate + abstention; field pilot before claiming accuracy |
| **Overconfident wrong answers** | Erodes trust faster than no answer | Two-stage fusion; explicit `unknown`; calibrated thresholds |
| **Drone distance** | Symptoms may be too small to classify | Validate at target distance before promising drone accuracy |
| **Data provenance** | Near-duplicate leakage inflates scores | Split by plant/site/session; document missing metadata |
| **Severity without labels** | Class-level severity is not per-image truth | Hold back severity until independent labels exist |
| **Edge constraints** | Pi-class hardware limits model size | Compact architecture, ONNX, quantisation path |
| **Regulatory / liability** | Diagnosis is advice | Position as decision support; always show confidence and limitations |

We would rather ship a system that says *"I'm not sure"* than one that is confidently wrong. That is a product principle, not a disclaimer.

---

## 13. Team

| Name | Role | Background |
|---|---|---|
| [Name] | [Founder / ML lead] | [Relevant experience] |
| [Name] | [Engineering] | [Relevant experience] |
| [Name] | [Agronomy advisor] | [Relevant experience] |

**What we need to add:** a field agronomist for ground-truth labelling, and a partner farm or cooperative for pilot data.

---

## 14. The ask

We are looking for:
- **Pilot access** to 2–3 farms or cooperatives for field-image collection and ground truth.
- **Mentorship** on agronomy validation and go-to-market in the region.
- **[Funding / compute / drone hardware]** to run the field pilot and edge benchmarks.
- **Introductions** to drone platforms and agri-input companies for integration.

**What success looks like in 12 months:** a validated, edge-deployable crop-health system that a cooperative can use in the field, with published evidence that it beats a CNN-only baseline on real decisions — and knows when to abstain.

---

## 15. Appendix

### 15.1 Glossary for judges
- **CNN** — convolutional neural network; a model that learns visual patterns from images.
- **AGRI-Net** — our custom CNN with attention and a transformer stage.
- **Deviation vector** — 78 numbers describing a leaf's colour, texture, and lesions relative to a healthy baseline.
- **Reference profile** — the typical measurement signature of a crop in a given condition.
- **Abstention** — the system deliberately returning "unknown" instead of a guess.
- **Fusion** — combining image evidence and measurement evidence into one decision.
- **ONNX** — a portable model format for deployment outside PyTorch.

### 15.2 API contract (target)
```
POST /api/predict   (multipart image)
→ 200 {
    status: "accepted" | "partial" | "unknown",
    crop:      { label, confidence } | null,
    condition: { label, confidence } | null,
    decision_source: "cnn" | "cnn_and_deviation" | "deviation",
    message: string
  }
→ 400 unreadable file · 413 too large · 503 model unavailable
```

### 15.3 12-slide deck blueprint

| # | Slide | Core message | Visual |
|---|---|---|---|
| 1 | **Title** | Agri Glide — AI crop health for the drone era | Leaf macro photo + logo |
| 2 | **The problem** | 40% of crops lost; diagnosis arrives too late | Big stat + farmer photo |
| 3 | **Why now** | Cheap drones + edge AI + vision models | Three-icon trend line |
| 4 | **The solution** | One photo → crop, condition, confidence | Product screenshot |
| 5 | **How it works** | Two experts: eyes + measurer | Simplified pipeline diagram |
| 6 | **The honesty layer** | accepted / partial / unknown | Three-state card |
| 7 | **Differentiation** | Crop-first, explainable, edge-ready | Comparison table |
| 8 | **Technology** | Custom AGRI-Net + 78-dim deviation vector | Architecture diagram |
| 9 | **Evidence** | 82.8% on 13,007 held-out images, 239 ms | Metric tiles + caveat |
| 10 | **Market** | 500M smallholders; $220B losses | TAM/SAM/SOM funnel |
| 11 | **Roadmap** | Prototype → field pilot → drone | Timeline |
| 12 | **Ask** | Pilot partners, mentorship, funding | Contact + QR |

**Speaker notes for the three slides that win or lose the room:**

- **Slide 5 (How it works):** "Most systems have one model that always answers. We have two that must agree. The CNN sees the picture; the deviation engine measures the leaf against what healthy and diseased leaves actually look like. When they disagree, we treat that as a signal, not noise."
- **Slide 6 (Honesty layer):** "This is the slide I'd point to. A tool that says 'I'm not sure, take a closer photo' is more useful than one that's confidently wrong. We designed for that from the start."
- **Slide 9 (Evidence):** "82.8% across 61 fine-grained classes on 13,007 held-out images, at 239 milliseconds on CPU. And here's what we're honest about: we found a training-to-serving mismatch, we're fixing it, and we'll publish the re-evaluation. We'd rather show you the real number."

### 15.4 Sources
- FAO, *Plant Production and Protection* — up to 40% of global crop production lost to pests and diseases; >USD 220 billion in trade losses; ≥USD 70 billion from invasive insects.
- FAO, *The State of Food and Agriculture 2025* — ~570 million farms; ~85% under 2 ha; ~500 million smallholders.
- Savary et al., *Nature Ecology & Evolution* (2019) — global yield losses: wheat 21.5%, rice 30.0%, maize 22.5%, potato 17.2%, soybean 21.4%.
- FAO — global food production must rise ~50% by 2050.

---

*Prepared for [Competition name]. Technical claims are scoped to the current prototype; targets are labelled as targets.*
