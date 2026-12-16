from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION
from PIL import Image

OUT = "/home/hari/AGRI_GLIDE_REBUILT/AGRI_GLIDE_Competition_Presentation.pptx"
IMG = "/home/hari/AGRI_GLIDE_REBUILT/doc_images/"

DARK = RGBColor(0x0B, 0x3D, 0x2E)
GREEN = RGBColor(0x2E, 0x9E, 0x6B)
LIGHT = RGBColor(0xEA, 0xF5, 0xEF)
INK = RGBColor(0x1A, 0x2E, 0x28)
MUTED = RGBColor(0x5A, 0x6E, 0x66)
AMBER = RGBColor(0xF2, 0xA9, 0x3B)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
GRAY = RGBColor(0xED, 0xF1, 0xEF)

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)


def slide(bg=WHITE):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    f = s.background.fill
    f.solid()
    f.fore_color.rgb = bg
    return s


def tb(s, x, y, w, h, text, size=14, color=INK, bold=False, align=PP_ALIGN.LEFT,
       font="Aptos", valign=MSO_ANCHOR.TOP, line_spacing=1.0):
    sh = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = sh.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    for i, line in enumerate(str(text).split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        r = p.add_run()
        r.text = line
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.color.rgb = color
        r.font.name = font
    return sh


def header(s, title, subtitle=None, num=None):
    tb(s, 0.55, 0.32, 9.5, 0.45, "AGRI-GLIDE", 12, GREEN, True)
    tb(s, 0.55, 0.80, 12.2, 0.55, title, 27, DARK, True)
    if subtitle:
        tb(s, 0.55, 1.38, 12.2, 0.5, subtitle, 13, MUTED)
    line = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(1.88),
                              Inches(12.2), Inches(0.025))
    line.fill.solid()
    line.fill.fore_color.rgb = GREEN
    line.line.fill.background()
    if num is not None:
        tb(s, 12.2, 7.05, 0.6, 0.25, f"{num:02d}", 10, MUTED, align=PP_ALIGN.RIGHT)


def card(s, x, y, w, h, title, body, accent=GREEN, fill=LIGHT, tsize=15, bsize=12):
    sh = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y),
                            Inches(w), Inches(h))
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    sh.line.fill.background()
    tb(s, x + 0.2, y + 0.16, w - 0.4, 0.4, title, tsize, accent, True)
    tb(s, x + 0.2, y + 0.62, w - 0.4, h - 0.75, body, bsize, INK, line_spacing=1.08)


def stat(s, x, y, w, h, value, label, color=GREEN):
    sh = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y),
                            Inches(w), Inches(h))
    sh.fill.solid()
    sh.fill.fore_color.rgb = LIGHT
    sh.line.fill.background()
    tb(s, x, y + 0.12, w, 0.6, value, 27, color, True, PP_ALIGN.CENTER)
    tb(s, x + 0.08, y + 0.78, w - 0.16, h - 0.85, label, 10.5, MUTED, align=PP_ALIGN.CENTER)


def image_fit(s, path, x, y, w, h):
    iw, ih = Image.open(path).size
    scale = min(w / iw, h / ih)
    nw, nh = iw * scale, ih * scale
    s.shapes.add_picture(path, Inches(x + (w - nw) / 2), Inches(y + (h - nh) / 2),
                         width=Inches(nw), height=Inches(nh))


def table(s, x, y, w, h, data, widths=None, header_fill=DARK, fsize=10.5):
    rows, cols = len(data), len(data[0])
    shape = s.shapes.add_table(rows, cols, Inches(x), Inches(y), Inches(w), Inches(h))
    t = shape.table
    if widths:
        for i, cw in enumerate(widths):
            t.columns[i].width = Inches(cw)
    for r in range(rows):
        for c in range(cols):
            cell = t.cell(r, c)
            cell.text = data[r][c]
            cell.fill.solid()
            cell.fill.fore_color.rgb = header_fill if r == 0 else (WHITE if r % 2 else GRAY)
            cell.margin_left = Inches(0.08)
            cell.margin_right = Inches(0.08)
            cell.margin_top = Inches(0.04)
            cell.margin_bottom = Inches(0.04)
            p = cell.text_frame.paragraphs[0]
            for run in p.runs:
                run.font.size = Pt(fsize if r else fsize + 0.5)
                run.font.bold = r == 0 or c == 0
                run.font.color.rgb = WHITE if r == 0 else INK
                run.font.name = "Aptos"
    return t


def bullet(s, x, y, w, items, size=13, color=INK, gap=0.42):
    for i, item in enumerate(items):
        tb(s, x, y + i * gap, w, gap, "• " + item, size, color, line_spacing=1.0)


# 1 — TITLE
s = slide(DARK)
tb(s, 0.7, 0.7, 7.5, 0.35, "AGRI-GLIDE  ·  COMPETITION PRESENTATION", 12, AMBER, True)
tb(s, 0.7, 1.35, 7.4, 1.0, "AGRI-GLIDE", 46, WHITE, True)
tb(s, 0.7, 2.45, 7.4, 0.5, "Drone-first crop-health intelligence", 22, RGBColor(0xBF, 0xE3, 0xD2))
tb(s, 0.7, 3.25, 6.9, 1.4,
   "Turn a single leaf photo into a crop identification, a condition assessment, "
   "and an honest confidence — so a farmer knows what is wrong, how sure the system is, and what to do next.",
   15, WHITE, line_spacing=1.15)
tb(s, 0.7, 5.3, 7.0, 0.4, "Detect. Diagnose. Localize. Act.", 16, AMBER, True)
tb(s, 0.7, 6.5, 7.0, 0.35, "Team AGRI-GLIDE  ·  2026", 12, RGBColor(0xBF, 0xE3, 0xD2))
image_fit(s, IMG + "hero_leaf.jpg", 8.0, 1.2, 4.8, 5.0)

# 2 — PROBLEM
s = slide()
header(s, "The problem: disease is a timing problem",
       "Detection still depends on scarce human expertise — by the time symptoms are visible, yield is already lost.", 2)
card(s, 0.55, 2.15, 3.9, 2.15, "Timing",
     "A fungal infection can go from invisible to yield-destroying in days. Early blight, rust and blast are far cheaper to treat at first appearance.")
card(s, 4.7, 2.15, 3.9, 2.15, "Expertise gap",
     "~570M farms worldwide; ~85% are under 2 ha; ~500M smallholders. Most have no resident agronomist, and extension services are stretched thin.", AMBER)
card(s, 8.85, 2.15, 3.9, 2.15, "New bottleneck",
     "Cheap drones generate more imagery than humans can review. Raw imagery is not a diagnosis — the bottleneck has moved to decision-making.")
tb(s, 0.55, 4.7, 8.0, 0.35, "Disease onset  →  Delayed detection  →  Unchecked spread  →  Yield loss", 15, DARK, True)
tb(s, 0.55, 5.35, 8.0, 0.8,
   "Misdiagnosis cuts both ways: untreated disease destroys yield, while over-treatment wastes money, drives resistance and pollutes.",
   13, MUTED)
image_fit(s, IMG + "farmer.jpg", 9.0, 4.75, 3.75, 1.9)

# 3 — DAMAGE / STATISTICS
s = slide()
header(s, "The damage: 40% of production, $220B in trade",
       "Published figures on the scale of crop loss — and the staple crops hit hardest.", 3)
stat(s, 0.55, 2.1, 2.9, 1.8, "40%", "global crop production lost to pests and diseases each year")
stat(s, 3.7, 2.1, 2.9, 1.8, ">$220B", "annual trade losses", AMBER)
stat(s, 6.85, 2.1, 2.9, 1.8, "500M", "smallholders with the least diagnostic support")
stat(s, 10.0, 2.1, 2.75, 1.8, "~50%", "food production must rise by 2050", AMBER)
tb(s, 0.55, 4.2, 6.0, 0.35, "Staple-crop yield losses (%)", 14, DARK, True)
cd = CategoryChartData()
cd.categories = ["Wheat", "Rice", "Maize", "Potato", "Soybean"]
cd.add_series("Yield loss %", (21.5, 30.0, 22.5, 17.2, 21.4))
gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.55), Inches(4.6),
                        Inches(6.4), Inches(2.3), cd)
ch = gf.chart
ch.has_legend = False
ch.has_title = False
ch.value_axis.maximum_scale = 35
ch.value_axis.has_major_gridlines = False
ch.category_axis.tick_labels.font.size = Pt(10)
ch.value_axis.tick_labels.font.size = Pt(9)
ser = ch.series[0]
ser.format.fill.solid()
ser.format.fill.fore_color.rgb = GREEN
ch.plots[0].has_data_labels = True
ch.plots[0].data_labels.number_format = '0.0"%"'
ch.plots[0].data_labels.font.size = Pt(9)
ch.plots[0].data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
card(s, 7.35, 4.5, 5.4, 2.15, "Why it matters",
     "For a smallholder a 20–40% loss is a season's income and food security. Closing the loss gap is as important as growing more.", AMBER)
tb(s, 0.55, 7.05, 12.0, 0.25,
   "Sources: FAO; Savary et al., Nature Ecology & Evolution (2019).", 9, MUTED)

# 4 — HOW IT CAN BE SOLVED
s = slide()
header(s, "How the problem can be solved",
       "Three layers answer progressively more useful questions — from greenness to a decision.", 4)
card(s, 0.55, 2.15, 3.9, 2.3, "1 · Sense and observe",
     "Ground sensors + drone RGB. RGB → HSV → green-region isolation. VHI = green pixels / total × 100. Answers: is the crop stressed or ready to harvest?")
card(s, 4.7, 2.15, 3.9, 2.3, "2 · Classify the image",
     "A vision model trained on labelled leaves returns a disease name. Answers: what disease is this? But it always answers, is opaque, and is brittle at distance.", AMBER)
card(s, 8.85, 2.15, 3.9, 2.3, "3 · Decide with evidence",
     "Gate quality, identify crop, fuse image evidence with measured leaf properties, abstain when evidence is thin, explain and recommend.", GREEN)
image_fit(s, IMG + "precision_ecosystem.png", 0.55, 4.75, 6.0, 2.1)
image_fit(s, IMG + "precision_vhi.png", 6.8, 4.75, 6.0, 2.1)
tb(s, 0.55, 6.95, 12.0, 0.3,
   "Reviewed precision-agriculture baseline: greenness is a stress signal, not a pathogen diagnosis.", 11, MUTED, True)

# 5 — EXISTING SOLUTIONS
s = slide()
header(s, "Existing solutions stop short of a diagnosis",
       "Four approaches, five recurring gaps.", 5)
table(s, 0.55, 2.15, 12.2, 3.65, [
    ["Approach", "What it does", "Where it stops"],
    ["Manual scouting / agronomist", "Human visual inspection and experience", "Slow, scarce, inconsistent; cannot scale"],
    ["VHI drone monitoring", "Senses environment, quantifies greenness, suggests harvest", "Measures stress, not pathogen identity or treatment"],
    ["Single-label disease apps", "One disease name + confidence from a leaf photo", "Forced labels on non-leaves; no explanation"],
    ["Cloud AI platforms", "Centralised analysis with heavy pretrained models", "Needs connectivity; opaque; not tuned for drone frames"],
], widths=[3.2, 4.6, 4.4], fsize=11)
tb(s, 0.55, 6.15, 12.0, 0.35, "Common gaps", 14, DARK, True)
tb(s, 0.55, 6.55, 12.0, 0.6,
   "No abstention  ·  No explanation  ·  No crop/condition split  ·  No edge-first design  ·  No drone-distance validation",
   13, AMBER, True)

# 6 — OUR SOLUTION
s = slide()
header(s, "AGRI-GLIDE: two experts must agree",
       "One leaf photo in; three designed outcomes out.", 6)
card(s, 0.55, 2.15, 5.5, 2.0, "Expert 1 — the eyes (AGRI-Net)",
     "Custom CNN trained from scratch on leaf data. Proposes crop and condition candidates. Fast at pattern recognition, but can be overconfident.")
card(s, 7.3, 2.15, 5.5, 2.0, "Expert 2 — the measurer (deviation engine)",
     "Measures 26 physical leaf properties and compares them to healthy baselines as a 78-dimensional vector.", AMBER)
f = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(5.05), Inches(2.75),
                       Inches(3.25), Inches(0.8))
f.fill.solid(); f.fill.fore_color.rgb = DARK; f.line.fill.background()
tb(s, 5.05, 2.92, 3.25, 0.5, "FUSION", 16, WHITE, True, PP_ALIGN.CENTER)
tb(s, 5.05, 4.35, 3.25, 0.4, "confirm / revise / abstain", 11, MUTED, align=PP_ALIGN.CENTER)
image_fit(s, IMG + "fig_states.png", 0.55, 4.75, 8.0, 2.1)
card(s, 8.85, 4.8, 3.95, 1.95, "Honesty by design",
     "accepted / partial / unknown. A tool that says 'I'm not sure, take a closer photo' is more useful than one that is confidently wrong.", GREEN)

# 7 — ARCHITECTURE (archify)
s = slide()
header(s, "System architecture", "From a leaf frame to a structured decision — with explicit rejection and sourced guidance.", 7)
image_fit(s, IMG + "archify_architecture.png", 0.55, 2.1, 12.2, 4.5)
tb(s, 0.55, 6.9, 12.0, 0.3,
   "Archify diagram: edge-capable inference runtime (Raspberry Pi 5 target); ONNX export exists, INT8 latency is a target.", 10, MUTED)

# 8 — WORKFLOW (archify)
s = slide()
header(s, "Diagnosis decision workflow", "Quality gate, two-expert diagnosis, and three explicit outcomes.", 8)
image_fit(s, IMG + "archify_workflow.png", 0.7, 2.1, 11.9, 4.6)
tb(s, 0.55, 6.9, 12.0, 0.3,
   "Archify diagram: the accepted / partial / unknown contract is the v2 target; the current prototype runs the v1 pipeline.", 10, MUTED)

# 9 — DEVIATION ENGINE
s = slide()
header(s, "The deviation engine: plant health made measurable",
       "26 measurements → 78 dimensions → an interpretable signature.", 9)
table(s, 0.55, 2.15, 6.1, 3.6, [
    ["Indices", "Meaning"],
    ["0–25", "Raw measurements: HSV/Lab colour, Excess Green, NDI, GLCM + LBP texture, lesion coverage/count/size"],
    ["26–51", "Healthy baseline for the matching crop"],
    ["52–77", "Deviation of the leaf from that baseline"],
], widths=[1.5, 4.6], fsize=11)
card(s, 7.0, 2.15, 5.8, 3.6, "Parameter families",
     "Colour — HSV / CIELAB\nVegetation — ExG / NDI\nTexture — GLCM / LBP\nLesion morphology — shape & coverage\n\nThis is the bridge between deep learning and agronomy: how far this leaf has drifted from healthy.", GREEN, LIGHT, 15, 12)
tb(s, 0.55, 6.2, 12.0, 0.6,
   "Unlike the VHI baseline, the deviation engine does not just count green pixels — it measures colour, texture and lesion shape against a reference profile.",
   13, AMBER, True)

# 10 — EVIDENCE
s = slide()
header(s, "Evidence: measured, not promised",
       "All figures below come from a real held-out evaluation.", 10)
stat(s, 0.55, 2.1, 2.9, 1.65, "86,540", "leaf images")
stat(s, 3.7, 2.1, 2.9, 1.65, "61", "crop-condition classes")
stat(s, 6.85, 2.1, 2.9, 1.65, "82.76%", "test accuracy (13,007 images)", GREEN)
stat(s, 10.0, 2.1, 2.75, 1.65, "81.83%", "macro recall", GREEN)
stat(s, 0.55, 3.95, 2.9, 1.65, "83.09%", "best validation accuracy")
stat(s, 3.7, 3.95, 2.9, 1.65, "~239 ms", "CPU inference per image")
stat(s, 6.85, 3.95, 2.9, 1.65, "~5.6M", "parameters")
stat(s, 10.0, 3.95, 2.75, 1.65, "18", "crops represented", AMBER)
tb(s, 0.55, 5.85, 6.0, 0.3, "Hard classes — per-class recall (%)", 12, DARK, True)
cd = CategoryChartData()
cd.categories = ["Wheat aphid", "Tomato early blight", "Apple scab", "Tomato leaf mold", "Wheat brown rust"]
cd.add_series("Recall %", (36.8, 40.6, 43.9, 47.0, 47.1))
gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.55), Inches(6.1),
                        Inches(6.6), Inches(1.15), cd)
ch = gf.chart
ch.has_legend = False
ch.value_axis.maximum_scale = 60
ch.value_axis.has_major_gridlines = False
ch.category_axis.tick_labels.font.size = Pt(8)
ch.value_axis.tick_labels.font.size = Pt(8)
ch.series[0].format.fill.solid()
ch.series[0].format.fill.fore_color.rgb = AMBER
ch.plots[0].gap_width = 160
ch.plots[0].has_data_labels = True
ch.plots[0].data_labels.number_format = '0.0"%"'
ch.plots[0].data_labels.font.size = Pt(7)
card(s, 7.45, 5.85, 5.35, 1.35, "Honest caveat",
     "A train/serve feature-parity mismatch was found; fixing it is the top v2 priority. Drone-distance accuracy is not yet validated.", AMBER, LIGHT, 12, 10.5)

# 11 — DIFFERENTIATION
s = slide()
header(s, "What makes AGRI-GLIDE different",
       "Crop-first, confidence-aware, explainable, edge-ready.", 11)
table(s, 0.55, 2.15, 12.2, 3.9, [
    ["Dimension", "Typical disease app", "AGRI-GLIDE"],
    ["Output", "One disease label", "Crop + condition independently + status + reason"],
    ["Uncertainty", "Confidence bar only", "accepted / partial / unknown"],
    ["Non-leaf input", "Forced into a class", "Rejected with a reason"],
    ["Evidence", "Single model", "Image branch + 26 physical measurements fused"],
    ["Deployment", "Usually cloud", "Designed for edge / drone; ONNX export path"],
], widths=[2.6, 4.4, 5.2], fsize=11)
card(s, 0.55, 6.25, 3.9, 1.0, "Custom architecture", "AGRI-Net from scratch — not a fine-tuned ImageNet model.", GREEN, LIGHT, 12, 10)
card(s, 4.7, 6.25, 3.9, 1.0, "Decision layer", "Calibrating when to trust the model is the moat.", AMBER, LIGHT, 12, 10)
card(s, 8.85, 6.25, 3.9, 1.0, "Field-first", "Quality gating and abstention are architectural.", GREEN, LIGHT, 12, 10)

# 12 — HONEST LIMITATIONS
s = slide()
header(s, "What we are honest about",
       "Known limitations are part of the engineering record, not fine print.", 12)
items = [
    "Train/serve feature parity — training used the true crop baseline; serving used a neutral fallback. Fix is the top v2 priority.",
    "Health score — derived from a placeholder target; not yet validated as an independent output.",
    "Severity — class-level, not independently labelled per image; strong claims are held back.",
    "Drone-frame accuracy — every measured number is on close-up leaves; aerial distance is untested.",
    "Coverage — healthy baselines exist for 15 of 18 crops; the v2 accepted/partial/unknown contract is specified, not implemented.",
]
for i, it in enumerate(items):
    y = 2.15 + i * 0.85
    n = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(0.55), Inches(y), Inches(0.45), Inches(0.45))
    n.fill.solid(); n.fill.fore_color.rgb = AMBER; n.line.fill.background()
    tb(s, 0.55, y + 0.04, 0.45, 0.35, str(i + 1), 13, WHITE, True, PP_ALIGN.CENTER)
    tb(s, 1.15, y, 11.5, 0.8, it, 13, INK, line_spacing=1.0)
tb(s, 0.55, 6.7, 12.0, 0.4,
   "We would rather ship a system that says 'I'm not sure' than one that is confidently wrong.", 14, GREEN, True)

# 13 — ROADMAP & ASK
s = slide()
header(s, "Roadmap to a field-ready system", "From a working prototype to validated edge deployment.", 13)
image_fit(s, IMG + "fig_roadmap.png", 0.55, 2.1, 12.2, 2.5)
table(s, 0.55, 4.75, 12.2, 1.5, [
    ["Now", "Next (0–3 mo)", "3–6 mo", "6–12 mo"],
    ["61 classes, API, web UI,\n82.8% test accuracy", "Fix feature parity; retrain;\nreference profiles; v2 contract", "Field pilot; calibrate\nthresholds; publish evaluation", "Drone pipeline; INT8 edge;\nindependent severity labels"],
], widths=[3.05, 3.05, 3.05, 3.05], fsize=10.5)
tb(s, 0.55, 6.5, 12.0, 0.35, "We are seeking", 13, DARK, True)
tb(s, 0.55, 6.85, 12.0, 0.4,
   "Pilot access to 2–3 farms · agronomy mentorship · compute and drone hardware · drone-platform introductions",
   12, AMBER, True)

# 14 — CLOSING
s = slide(DARK)
tb(s, 0.7, 1.5, 11.9, 0.9, "Detect. Diagnose. Localize. Act.", 36, WHITE, True)
tb(s, 0.7, 2.8, 11.0, 1.0,
   "A crop-health system that knows what it is wrong about — and tells you what to do next.",
   19, RGBColor(0xBF, 0xE3, 0xD2))
tb(s, 0.7, 4.3, 11.0, 1.5,
   "Core AI: a 61-class disease model trained on 86,540 images.\nNovel intelligence: an interpretable 0–100 health signature.\nNext milestone: field validation and edge deployment.",
   15, WHITE, line_spacing=1.2)
tb(s, 0.7, 6.5, 11.0, 0.4, "Team AGRI-GLIDE  ·  [contact]  ·  [demo QR]", 12, AMBER)

prs.save(OUT)
print("saved:", OUT, "slides:", len(prs.slides._sldIdLst))
