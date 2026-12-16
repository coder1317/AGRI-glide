# AGRI-GLIDE — Presentation Build Guide

**How to create, populate, and update the 14-slide competition deck.**

Prepared from `AGRI_GLIDE_COMPREHENSIVE_DOCUMENT.md` and the finished `AGRI_GLIDE_Competition_Presentation.pptx`.

---

## 1. Purpose and how to use this guide

This guide is the production specification for the AGRI-GLIDE competition presentation. It records the exact slide structure, wording, numbers, images, coordinates, and speaker notes used in the delivered `.pptx`, so the deck can be rebuilt or edited without re-deriving decisions.

Read it in this order:

1. **Section 2** — the files you are working with.
2. **Sections 3–5** — the design system, image inventory, and data inventory.
3. **Section 6** — the 14-slide build sheet. This is the core: each slide lists its message, exact text, image placements, chart data, and speaker notes.
4. **Sections 7–9** — regeneration commands, quality checks, and the archify diagrams.

A rule carried over from the source document: **separate measured results from targets.** Every number in this deck is either from a real held-out evaluation or from a cited published source. Anything not yet achieved is labelled as a target on the slide itself.

---

## 2. Files and deliverables

| File | Role |
|---|---|
| `AGRI_GLIDE_COMPREHENSIVE_DOCUMENT.md` / `.docx` | Source narrative — the content the deck is sliced from |
| `AGRI_GLIDE_Competition_Presentation.pptx` | The finished 14-slide deck |
| `build_competition_ppt.py` | Generator script — regenerates the deck from scratch |
| `doc_images/` | All image assets used by the document and deck |
| `.archify/architecture-agriglide-edge-20261211-214452/` | Archify architecture diagram (HTML + receipts) |
| `.archify/workflow-agriglide-diagnosis-20261211-214452/` | Archify workflow diagram (HTML + receipts) |

The deck was generated with `python-pptx` and verified by rendering it to PDF with LibreOffice. It is 16:9, 14 slides, 2 charts, 4 tables, and 8 embedded images.

---

## 3. Design system

### 3.1 Canvas and layout grid

- **Slide size:** 13.333 × 7.5 inches (16:9).
- **Left margin:** 0.55 in. **Right margin:** 0.55 in (content ends at 12.75 in).
- **Title zone:** tag at (0.55, 0.32); main title at (0.55, 0.80), 27 pt; subtitle at (0.55, 1.38), 13 pt.
- **Divider:** a 0.025 in tall green rectangle at y = 1.88 in, spanning x = 0.55–12.75.
- **Slide number:** bottom-right at (12.2, 7.05), 10 pt, muted.
- **Body zone:** y = 2.15–6.9 in.

### 3.2 Colour palette

| Role | Hex | Used for |
|---|---|---|
| Dark green | `#0B3D2E` | Title and closing backgrounds, header fill, dark emphasis |
| Green | `#2E9E6B` | Primary accent, dividers, stat values, card titles |
| Light green | `#EAF5EF` | Card and stat backgrounds |
| Ink | `#1A2E28` | Body text |
| Muted | `#5A6E66` | Subtitles, captions, labels |
| Amber | `#F2A93B` | Warnings, caveats, secondary emphasis |
| White | `#FFFFFF` | Text on dark backgrounds, alternating table rows |
| Light gray | `#EDF1EF` | Alternating table rows |

### 3.3 Typography

- **Font:** Aptos throughout (Calibri-compatible fallback).
- **Slide title:** 27 pt bold, dark green.
- **Subtitle:** 13 pt, muted.
- **Card title:** 15 pt bold (12 pt in dense cards).
- **Body / card body:** 12–13 pt, ink.
- **Stat value:** 27 pt bold, centred.
- **Stat label:** 10.5 pt, muted, centred.
- **Title slide headline:** 46 pt; closing headline 36 pt.
- **Footer notes:** 9–11 pt, muted.

### 3.4 Component conventions

- **Cards:** rounded rectangles filled with light green, no border; title at top-left, body below.
- **Stat tiles:** rounded light-green rectangles; large centred value, small centred label beneath.
- **Tables:** dark green header row with white bold text; alternating white/gray body rows; 10.5–11 pt.
- **Charts:** clustered horizontal bars, no legend, no title, green bars for positive results and amber for weak results, data labels outside the end of each bar.
- **Header):** every content slide carries the `AGRI-GLIDE` tag top-left and a slide number bottom-right; the two bookend slides use a dark full-bleed background instead.

---

## 4. Image inventory and placement

Eight images are embedded in the deck. Five further images live in `doc_images/` for use in the document or future slides.

### 4.1 Images used in the deck

| # | File | Shows | Slide | Placement box (in) |
|---|---|---|---|---|
| 1 | `hero_leaf.jpg` | Close-up leaf — the diagnosable unit | 1 | x 8.0, y 1.2, w 4.8, h 5.0 |
| 2 | `farmer.jpg` | Farmer in the field | 2 | x 9.0, y 4.75, w 3.75, h 1.9 |
| 3 | `precision_ecosystem.png` | Reviewed drone-monitoring architecture | 4 | x 0.55, y 4.75, w 6.0, h 2.1 |
| 4 | `precision_vhi.png` | Vegetation Health Index from the same deck | 4 | x 6.8, y 4.75, w 6.0, h 2.1 |
| 5 | `fig_states.png` | accepted / partial / unknown states | 6 | x 0.55, y 4.75, w 8.0, h 2.1 |
| 6 | `archify_architecture.png` | Archify edge-architecture diagram | 7 | x 0.55, y 2.1, w 12.2, h 4.5 |
| 7 | `archify_workflow.png` | Archify diagnosis-workflow diagram | 8 | x 0.7, y 2.1, w 11.9, h 4.6 |
| 8 | `fig_roadmap.png` | Prototype → edge roadmap | 13 | x 0.55, y 2.1, w 12.2, h 2.5 |

**Rule for placement:** every image is fitted into its box without distortion — the generator computes the aspect-ratio-preserving scale and centres the result. Never stretch an image to fill the box.

### 4.2 Available but not used in the deck

| File | Shows | Where it is used instead |
|---|---|---|
| `agrinet_overall.png` | Custom AGRI-Net architecture | Comprehensive document, Figure 10 |
| `agrinet_dfblock.png` | Depthwise DFBlock with SE + CBAM | Comprehensive document, Figure 11 |
| `agrinet_fusion.png` | Feature fusion + multi-task heads | Comprehensive document, Figure 12 |
| `fig_dataset.png` | Dataset composition | Comprehensive document, Figure 3 |
| `fig_metrics.png` | Held-out metrics | Comprehensive document, Figure 4 |
| `fig_montage.png` | Example outputs | Comprehensive document, Figure 8 |
| `fig_pipeline.png` | End-to-end pipeline | Comprehensive document, Figure 9 |

These are intentionally omitted from the deck: the archify diagrams replace the hand-drawn pipeline figure, and three metric/stat tiles replace the static metrics images. Use them in a technical appendix if a judge asks for depth.

### 4.3 Image previews

![Slide 1 - hero leaf](doc_images/hero_leaf.jpg)
*`hero_leaf.jpg` — slide 1, right-hand visual panel.*

![Slide 2 - farmer](doc_images/farmer.jpg)
*`farmer.jpg` — slide 2, bottom-right of the problem slide.*

![Slide 4 - precision agriculture ecosystem](doc_images/precision_ecosystem.png)
*`precision_ecosystem.png` — slide 4, left image. The conventional baseline: ground sensor node, drone imaging, decision module.*

![Slide 4 - VHI](doc_images/precision_vhi.png)
*`precision_vhi.png` — slide 4, right image. Green-pixel ratio → Vegetation Health Index.*

![Slide 6 - three decision states](doc_images/fig_states.png)
*`fig_states.png` — slide 6, lower-left. The three designed outcomes.*

![Slide 7 - archify architecture](doc_images/archify_architecture.png)
*`archify_architecture.png` — slide 7, full width. Generated with archify; all four gates passed.*

![Slide 8 - archify workflow](doc_images/archify_workflow.png)
*`archify_workflow.png` — slide 8, full width. Generated with archify; all four gates passed.*

![Slide 13 - roadmap](doc_images/fig_roadmap.png)
*`fig_roadmap.png` — slide 13, top full-width strip.*

---

## 5. Data inventory — the only numbers allowed in charts

### 5.1 Published context (slide 3)

| Figure | Value | Source |
|---|---|---|
| Crop production lost to pests and diseases | up to 40% per year | FAO |
| Annual trade losses | > USD 220 billion | FAO |
| Smallholders | ~500 million | FAO, SOFA 2025 |
| Required rise in food production by 2050 | ~50% | FAO |
| Staple-crop yield loss | wheat 21.5%, rice 30.0%, maize 22.5%, potato 17.2%, soybean 21.4% | Savary et al., *Nature Ecology & Evolution* (2019) |

The slide-3 bar chart uses only the five yield-loss values above. Do not add estimated or rounded values.

### 5.2 Measured prototype results (slide 10)

| Metric | Value |
|---|---|
| Images | 86,540 |
| Crop-condition classes | 61 |
| Crops | 18 |
| Held-out test set | 13,007 images |
| Test accuracy | 82.76% |
| Macro recall | 81.83% |
| Best validation accuracy | 83.09% |
| CPU inference | ~239 ms per image |
| Parameters | ~5.6 M |

The slide-10 bar chart uses the five lowest-recall classes from `artifacts/eval_summary.json`: Wheat Aphid 36.8%, Tomato Early Blight 40.6%, Apple Scab 43.9%, Tomato Leaf Mold 47.0%, Wheat Brown Rust 47.1%. Gap width is set to 160 so the labels do not overlap.

### 5.3 Labelling rule

- Numbers that are measured: accuracy, recall, latency, dataset size, parameter count.
- Numbers that are published context: 40%, $220B, 500M, ~50%, yield losses.
- Anything else — INT8 latency, drone-distance accuracy, independent severity, health-score validity — must appear with the word **target**, **not yet validated**, or **v2**. Never present it as a result.

---

## 6. Slide-by-slide build sheet

### Slide 1 — Title

**Message:** AGRI-GLIDE is a drone-first crop-health intelligence system.
**Background:** dark green full bleed; no header divider.

**Text and positions:**

| Element | Position (x, y, w, h) | Text / style |
|---|---|---|
| Eyebrow | 0.7, 0.7, 7.5, 0.35 | `AGRI-GLIDE · COMPETITION PRESENTATION`, 12 pt amber, bold |
| Headline | 0.7, 1.35, 7.4, 1.0 | `AGRI-GLIDE`, 46 pt white, bold |
| Subtitle | 0.7, 2.45, 7.4, 0.5 | `Drone-first crop-health intelligence`, 22 pt pale green |
| One-line | 0.7, 3.25, 6.9, 1.4 | `Turn a single leaf photo into a crop identification, a condition assessment, and an honest confidence — so a farmer knows what is wrong, how sure the system is, and what to do next.` 15 pt white |
| Tagline | 0.7, 5.3, 7.0, 0.4 | `Detect. Diagnose. Localize. Act.` 16 pt amber, bold |
| Byline | 0.7, 6.5, 7.0, 0.35 | `Team AGRI-GLIDE · 2026`, 12 pt pale green |

**Image:** `hero_leaf.jpg` fitted into (8.0, 1.2, 4.8, 5.0).

**Speaker note:** "We turn one leaf photo into a diagnosis with an honest confidence. The leaf is the smallest unit that still carries a diagnosable signal."

---

### Slide 2 — The problem

**Message:** Disease is a timing problem, and detection depends on scarce expertise.
**Subtitle:** `Detection still depends on scarce human expertise — by the time symptoms are visible, yield is already lost.`

**Cards** (all at y 2.15, h 2.15, w 3.9):

- x 0.55 — **Timing**: `A fungal infection can go from invisible to yield-destroying in days. Early blight, rust and blast are far cheaper to treat at first appearance.`
- x 4.7 — **Expertise gap** (amber): `~570M farms worldwide; ~85% are under 2 ha; ~500M smallholders. Most have no resident agronomist, and extension services are stretched thin.`
- x 8.85 — **New bottleneck**: `Cheap drones generate more imagery than humans can review. Raw imagery is not a diagnosis — the bottleneck has moved to decision-making.`

**Other text:**

- (0.55, 4.7, 8.0, 0.35): `Disease onset → Delayed detection → Unchecked spread → Yield loss`, 15 pt dark, bold.
- (0.55, 5.35, 8.0, 0.8): `Misdiagnosis cuts both ways: untreated disease destroys yield, while over-treatment wastes money, drives resistance and pollutes.`, 13 pt muted.

**Image:** `farmer.jpg` fitted into (9.0, 4.75, 3.75, 1.9).

**Speaker note:** "The constraint is not seeing the field — drones already do that. It is deciding what the image means before the disease spreads."

---

### Slide 3 — The damage

**Message:** Losses are measured in tens of percent and hundreds of billions of dollars.
**Subtitle:** `Published figures on the scale of crop loss — and the staple crops hit hardest.`

**Stat tiles** (y 2.1, h 1.8):

| Position | Value | Label |
|---|---|---|
| x 0.55, w 2.9 | `40%` | global crop production lost to pests and diseases each year |
| x 3.7, w 2.9 | `>$220B` | annual trade losses |
| x 6.85, w 2.9 | `500M` | smallholders with the least diagnostic support |
| x 10.0, w 2.75 | `~50%` | food production must rise by 2050 |

**Chart:** (0.55, 4.6, 6.4, 2.3) — horizontal bars, green, values from §5.1. Heading `Staple-crop yield losses (%)` at (0.55, 4.2, 6.0, 0.35).

**Card:** (7.35, 4.5, 5.4, 2.15), amber title **Why it matters**: `For a smallholder a 20–40% loss is a season's income and food security. Closing the loss gap is as important as growing more.`

**Footer:** (0.55, 7.05, 12.0, 0.25): `Sources: FAO; Savary et al., Nature Ecology & Evolution (2019).`, 9 pt muted.

**Speaker note:** "These are published figures, not our estimates. Our own results come later, and we label them separately."

---

### Slide 4 — How the problem can be solved

**Message:** Three layers — observe, classify, decide — answer progressively more useful questions.
**Subtitle:** `Three layers answer progressively more useful questions — from greenness to a decision.`

**Cards** (y 2.15, h 2.3, w 3.9):

- x 0.55 — **1 · Sense and observe**: `Ground sensors + drone RGB. RGB → HSV → green-region isolation. VHI = green pixels / total × 100. Answers: is the crop stressed or ready to harvest?`
- x 4.7 — **2 · Classify the image** (amber): `A vision model trained on labelled leaves returns a disease name. Answers: what disease is this? But it always answers, is opaque, and is brittle at distance.`
- x 8.85 — **3 · Decide with evidence**: `Gate quality, identify crop, fuse image evidence with measured leaf properties, abstain when evidence is thin, explain and recommend.`

**Images:** `precision_ecosystem.png` at (0.55, 4.75, 6.0, 2.1) and `precision_vhi.png` at (6.8, 4.75, 6.0, 2.1).

**Caption:** (0.55, 6.95, 12.0, 0.3): `Reviewed precision-agriculture baseline: greenness is a stress signal, not a pathogen diagnosis.`, 11 pt muted bold.

**Speaker note:** "The reviewed precision-agriculture deck is a good engineering answer to 'is the crop healthy?' It does not answer 'which disease, how severe, and what should I do?' That is the gap."

---

### Slide 5 — Existing solutions

**Message:** Four approaches all stop short of a diagnosis.
**Subtitle:** `Four approaches, five recurring gaps.`

**Table** (0.55, 2.15, 12.2, 3.65), column widths 3.2 / 4.6 / 4.4:

| Approach | What it does | Where it stops |
|---|---|---|
| Manual scouting / agronomist | Human visual inspection and experience | Slow, scarce, inconsistent; cannot scale |
| VHI drone monitoring | Senses environment, quantifies greenness, suggests harvest | Measures stress, not pathogen identity or treatment |
| Single-label disease apps | One disease name + confidence from a leaf photo | Forced labels on non-leaves; no explanation |
| Cloud AI platforms | Centralised analysis with heavy pretrained models | Needs connectivity; opaque; not tuned for drone frames |

**Closing lines:** `Common gaps` at (0.55, 6.15, 12.0, 0.35), 14 pt dark bold; then (0.55, 6.55, 12.0, 0.6): `No abstention · No explanation · No crop/condition split · No edge-first design · No drone-distance validation`, 13 pt amber bold.

**Speaker note:** "Every approach here has the same five blind spots. Our product is built around removing them."

---

### Slide 6 — Our solution

**Message:** Two experts must agree — and three outcomes are designed in.
**Subtitle:** `One leaf photo in; three designed outcomes out.`

**Cards** (y 2.15, h 2.0):

- (0.55, w 5.5) **Expert 1 — the eyes (AGRI-Net)**: `Custom CNN trained from scratch on leaf data. Proposes crop and condition candidates. Fast at pattern recognition, but can be overconfident.`
- (7.3, w 5.5) **Expert 2 — the measurer (deviation engine)**, amber: `Measures 26 physical leaf properties and compares them to healthy baselines as a 78-dimensional vector.`

**Centre token:** dark rounded rect (5.05, 2.75, 3.25, 0.8) with `FUSION`, 16 pt white; caption `confirm / revise / abstain` at (5.05, 4.35, 3.25, 0.4), 11 pt muted.

**Image:** `fig_states.png` at (0.55, 4.75, 8.0, 2.1).

**Card:** (8.85, 4.8, 3.95, 1.95) **Honesty by design**: `accepted / partial / unknown. A tool that says 'I'm not sure, take a closer photo' is more useful than one that is confidently wrong.`

**Speaker note:** "Most systems have one model that always answers. We have two that must agree. When they disagree, we treat that as information — and we can say 'I don't know.'"

---

### Slide 7 — System architecture

**Message:** The end-to-end runtime with explicit rejection and knowledge-base guidance.
**Subtitle:** `From a leaf frame to a structured decision — with explicit rejection and sourced guidance.`

**Image:** `archify_architecture.png` at (0.55, 2.1, 12.2, 4.5) — full width, aspect-preserved.

**Caption:** (0.55, 6.9, 12.0, 0.3): `Archify diagram: edge-capable inference runtime (Raspberry Pi 5 target); ONNX export exists, INT8 latency is a target.`, 10 pt muted.

**Speaker note:** "Trace the main path left to right: frame, quality gate, AGRI-Net, deviation engine, fusion, response. Non-leaf input exits early; the baselines and knowledge base feed the decision."

---

### Slide 8 — Diagnosis decision workflow

**Message:** The decision flow makes abstention an explicit step.
**Subtitle:** `Quality gate, two-expert diagnosis, and three explicit outcomes.`

**Image:** `archify_workflow.png` at (0.7, 2.1, 11.9, 4.6).

**Caption:** (0.55, 6.9, 12.0, 0.3): `Archify diagram: the accepted / partial / unknown contract is the v2 target; the current prototype runs the v1 pipeline.`, 10 pt muted.

**Speaker note:** "This is the product contract. We show it as a workflow because the three states are part of the design, not error handling bolted on afterwards."

---

### Slide 9 — The deviation engine

**Message:** Plant health is measured, not just predicted.
**Subtitle:** `26 measurements → 78 dimensions → an interpretable signature.`

**Table** (0.55, 2.15, 6.1, 3.6), widths 1.5 / 4.6:

| Indices | Meaning |
|---|---|
| 0–25 | Raw measurements: HSV/Lab colour, Excess Green, NDI, GLCM + LBP texture, lesion coverage/count/size |
| 26–51 | Healthy baseline for the matching crop |
| 52–77 | Deviation of the leaf from that baseline |

**Card** (7.0, 2.15, 5.8, 3.6) **Parameter families**: `Colour — HSV / CIELAB; Vegetation — ExG / NDI; Texture — GLCM / LBP; Lesion morphology — shape & coverage; This is the bridge between deep learning and agronomy: how far this leaf has drifted from healthy.`

**Bottom line** (0.55, 6.2, 12.0, 0.6), amber bold: `Unlike the VHI baseline, the deviation engine does not just count green pixels — it measures colour, texture and lesion shape against a reference profile.`

**Speaker note:** "The deviation vector is the bridge between a black-box prediction and something an agronomist can check."

---

### Slide 10 — Evidence

**Message:** Real held-out numbers, with the weak classes shown openly.
**Subtitle:** `All figures below come from a real held-out evaluation.`

**Stat tiles, row 1** (y 2.1, h 1.65): `86,540` leaf images (x 0.55); `61` crop-condition classes (x 3.7); `82.76%` test accuracy (13,007 images) (x 6.85); `81.83%` macro recall (x 10.0).

**Stat tiles, row 2** (y 3.95, h 1.65): `83.09%` best validation accuracy (x 0.55); `~239 ms` CPU inference per image (x 3.7); `~5.6M` parameters (x 6.85); `18` crops represented (x 10.0, amber).

**Chart:** heading `Hard classes — per-class recall (%)` at (0.55, 5.85, 6.0, 0.3); chart at (0.55, 6.1, 6.6, 1.15) with amber bars, gap width 160, labels from §5.2.

**Card** (7.45, 5.85, 5.35, 1.35), amber **Honest caveat**: `A train/serve feature-parity mismatch was found; fixing it is the top v2 priority. Drone-distance accuracy is not yet validated.`

**Speaker note:** "82.8% across 61 fine-grained classes on 13,007 held-out images, at 239 milliseconds on CPU. We found a training-to-serving mismatch, we are fixing it, and we will publish the re-evaluation. We would rather show you the real number."

---

### Slide 11 — Differentiation

**Message:** Crop-first, confidence-aware, explainable, edge-ready.
**Subtitle:** `Crop-first, confidence-aware, explainable, edge-ready.`

**Table** (0.55, 2.15, 12.2, 3.9), widths 2.6 / 4.4 / 5.2:

| Dimension | Typical disease app | AGRI-GLIDE |
|---|---|---|
| Output | One disease label | Crop + condition independently + status + reason |
| Uncertainty | Confidence bar only | accepted / partial / unknown |
| Non-leaf input | Forced into a class | Rejected with a reason |
| Evidence | Single model | Image branch + 26 physical measurements fused |
| Deployment | Usually cloud | Designed for edge / drone; ONNX export path |

**Three small cards** (y 6.25, h 1.0, w 3.9): x 0.55 **Custom architecture** — `AGRI-Net from scratch — not a fine-tuned ImageNet model.`; x 4.7 **Decision layer** (amber) — `Calibrating when to trust the model is the moat.`; x 8.85 **Field-first** — `Quality gating and abstention are architectural.`

**Speaker note:** "Anyone can train a classifier. The defendable part is knowing when to trust it, and explaining why."

---

### Slide 12 — Honest limitations

**Message:** Known gaps are stated explicitly.
**Subtitle:** `Known limitations are part of the engineering record, not fine print.`

Five numbered rows, numbers at x 0.55 (0.45 in circles, amber, white numerals), text at x 1.15, w 11.5, starting y 2.15 with 0.85 in spacing:

1. `Train/serve feature parity — training used the true crop baseline; serving used a neutral fallback. Fix is the top v2 priority.`
2. `Health score — derived from a placeholder target; not yet validated as an independent output.`
3. `Severity — class-level, not independently labelled per image; strong claims are held back.`
4. `Drone-frame accuracy — every measured number is on close-up leaves; aerial distance is untested.`
5. `Coverage — healthy baselines exist for 15 of 18 crops; the v2 accepted/partial/unknown contract is specified, not implemented.`

**Closing line** (0.55, 6.7, 12.0, 0.4), green bold: `We would rather ship a system that says 'I'm not sure' than one that is confidently wrong.`

**Speaker note:** "If you remember one thing, remember that we disclose what is not done. That is a product principle, not a disclaimer."

---

### Slide 13 — Roadmap and ask

**Message:** A credible path from prototype to field-ready system.
**Subtitle:** `From a working prototype to validated edge deployment.`

**Image:** `fig_roadmap.png` at (0.55, 2.1, 12.2, 2.5).

**Table** (0.55, 4.75, 12.2, 1.5), four equal columns of 3.05:

| Now | Next (0–3 mo) | 3–6 mo | 6–12 mo |
|---|---|---|---|
| 61 classes, API, web UI, 82.8% test accuracy | Fix feature parity; retrain; reference profiles; v2 contract | Field pilot; calibrate thresholds; publish evaluation | Drone pipeline; INT8 edge; independent severity labels |

**Ask:** `We are seeking` at (0.55, 6.5, 12.0, 0.35), 13 pt dark bold; then (0.55, 6.85, 12.0, 0.4), 12 pt amber bold: `Pilot access to 2–3 farms · agronomy mentorship · compute and drone hardware · drone-platform introductions`.

**Speaker note:** "We are not asking for money to build a model — that exists. We are asking for field access and hardware to validate it."

---

### Slide 14 — Closing

**Message:** Summary and call to action.
**Background:** dark green full bleed; no header.

| Element | Position | Text / style |
|---|---|---|
| Headline | 0.7, 1.5, 11.9, 0.9 | `Detect. Diagnose. Localize. Act.` 36 pt white bold |
| Subhead | 0.7, 2.8, 11.0, 1.0 | `A crop-health system that knows what it is wrong about — and tells you what to do next.` 19 pt pale green |
| Summary | 0.7, 4.3, 11.0, 1.5 | `Core AI: a 61-class disease model trained on 86,540 images. / Novel intelligence: an interpretable 0–100 health signature. / Next milestone: field validation and edge deployment.` 15 pt white |
| Contact | 0.7, 6.5, 11.0, 0.4 | `Team AGRI-GLIDE · [contact] · [demo QR]` 12 pt amber |

**Speaker note:** "Replace the contact and QR placeholders before presenting. End on the honest-confidence line — it is the differentiator."

---

## 7. Regenerating and editing the deck

The generator is `build_competition_ppt.py` in the project root. To regenerate:

```bash
cd /home/hari/AGRI_GLIDE_REBUILT
PYTHONPATH=/home/hari/.local/lib/python3.12/site-packages:/home/hari/.platformio/penv/lib/python3.12/site-packages:. \
  /snap/core24/2307/usr/bin/python3.12 build_competition_ppt.py
```

It writes `AGRI_GLIDE_Competition_Presentation.pptx`. To edit a slide, change the corresponding block in the script — slide blocks are ordered and labelled `# 1 — TITLE` through `# 14 — CLOSING` — then rerun. Do not hand-edit the generated `.pptx` and then rerun the script: the script overwrites it.

Helper functions in the script:

- `slide(bg)` — new 16:9 slide with a solid background.
- `tb(...)` — text box with explicit position, size, font and alignment.
- `header(s, title, subtitle, num)` — the standard header, divider and slide number.
- `card(...)` — rounded card with title and body.
- `stat(...)` — stat tile.
- `image_fit(...)` — aspect-preserving image placement inside a box.
- `table(...)` — styled table.
- `bullet(...)` — simple bulleted list.

---

## 8. Quality checks before presenting

1. **Render to PDF** and confirm the page count is 14:
   ```bash
   soffice --headless --convert-to pdf --outdir /tmp/opencode AGRI_GLIDE_Competition_Presentation.pptx
   pdfinfo /tmp/opencode/AGRI_GLIDE_Competition_Presentation.pdf | grep Pages
   ```
2. **Extract text** and check that nothing is clipped:
   ```bash
   pdftotext -layout /tmp/opencode/AGRI_GLIDE_Competition_Presentation.pdf /tmp/opencode/deck.txt
   ```
   The last line of each slide should be present — especially slide 10's caveat and slide 14's contact line.
3. **Structural check:** open the `.pptx` with `python-pptx` and confirm 14 slides, 8 pictures, 2 charts, 4 tables, and zero shapes extending beyond the slide bounds.
4. **Chart labels:** on slide 10, confirm the five recall labels appear on separate lines (bar gap width 160).
5. **Placeholder check:** replace `[contact]` and `[demo QR]` on slide 14. Search the extracted text for `[` to catch any remaining placeholder.
6. **Honesty check:** every non-achieved item carries "target", "not yet validated", or "v2". Do not delete slide 12.

---

## 9. Archify diagrams — regeneration

The two diagrams embedded on slides 7 and 8 are interactive HTML files with inline SVG. Their sources and receipts live in:

- `.archify/architecture-agriglide-edge-20261211-214452/candidate.json` → `agriglide-edge-architecture.html`
- `.archify/workflow-agriglide-diagnosis-20261211-214452/candidate.json` → `agriglide-diagnosis-workflow.html`

To regenerate after editing a candidate:

```bash
cd /home/hari/AGRI_GLIDE_REBUILT
export ARCHIFY_CHROME=/home/hari/.cache/ms-playwright/chromium-1254/chrome-linux64/chrome
export ARCHIFY_CHROME_NO_SANDBOX=1
node /home/hari/.agents/skills/archify/bin/archify.mjs finalize architecture \
  .archify/architecture-agriglide-edge-20261211-214452/candidate.json \
  .archify/architecture-agriglide-edge-20261211-214452/agriglide-edge-architecture.html \
  --quality showcase --json
```

Use `workflow` and the workflow paths for the second diagram. A passing run reports `validate: pass`, `deliver: pass`, `check: pass`, `browser-check: pass`.

The PNGs in `doc_images/archify_*.png` were produced by extracting the inline SVG plus its `<style>` blocks into a standalone SVG, wrapping it in a minimal HTML page, and screenshotting with headless Chromium at 2× device scale, then cropping to the SVG viewBox. The `.svg` files are kept as editable vector sources.

---

## 10. Final checklist

- [ ] Deck regenerated from `build_competition_ppt.py`.
- [ ] 14 slides, 16:9, no off-slide shapes.
- [ ] All eight images present and uncropped.
- [ ] Both charts use only the numbers listed in §5.
- [ ] Slide 12 (honest limitations) retained.
- [ ] Contact and QR placeholders replaced.
- [ ] PDF render checked; no clipped text.
- [ ] Archify diagrams regenerated with all four gates passing if their content changed.

---

*This guide and the deck share the same source: `AGRI_GLIDE_COMPREHENSIVE_DOCUMENT.md`. Update that document first when facts change, then update the generator, then regenerate.*
