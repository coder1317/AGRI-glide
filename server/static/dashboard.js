"use strict";
const $ = (id) => document.getElementById(id);
const paths = {
  overview: "M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z",
  scan: "M3 8V4q0-1 1-1h4m8 0h4q1 0 1 1v4M3 16v4q0 1 1 1h4m8 0h4q1 0 1-1v-4M7 14Q5 7 17 7Q17 19 9 16m-2 1 6-6",
  camera: "M3 7h4l2-3h6l2 3h4q1 0 1 2v10H2V9q0-2 1-2 M16 13a4 4 0 1 1-8 0 4 4 0 1 1 8 0",
  wave: "M2 12h5l3-9 4 18 3-9h5",
  station:
    "M12 10v11m-4 0h8M8 6q-5 4 0 8m8-8q5 4 0 8M5 3q-8 7 0 14M19 3q8 7 0 14M13 10a1 1 0 1 1-2 0 1 1 0 1 1 2 0",
  history: "M3 4v6h6M3 10a9 9 0 1 1 2 8m7-11v6l4 2",
  cpu: "M5 5h14v14H5zM9 9h6v6H9zM9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3",
  menu: "M3 4h18v16H3zM9 4v16",
  arrow: "M4 12h16m-6-6 6 6-6 6",
  moon: "M20.5 14A9 9 0 0 1 10 3.5 9 9 0 1 0 20.5 14Z",
  sun: "M17 12a5 5 0 1 1-10 0 5 5 0 1 1 10 0M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1 1m12 12 1 1M5 19l1-1M18 6l1-1",
  upload: "M12 16V3M6 9l6-6 6 6M3 15v5h18v-5",
  download: "M12 3v13m-6-6 6 6 6-6M3 15v5h18v-5",
  temp: "M9 14V5a3 3 0 0 1 6 0v9a5 5 0 1 1-6 0M12 10v8",
  water: "M12 2Q5 11 5 15a7 7 0 0 0 14 0Q19 11 12 2ZM9 15q0 3 3 3",
  soil: "M12 18v-7Q12 4 22 4q0 9-10 9Q2 13 2 6q8 0 10 7M3 20q5-5 18 0",
  server: "M3 4h18v6H3zM3 14h18v6H3zM6 7h1m-1 10h1",
  date: "M3 5h18v16H3zM3 10h18M8 3v4m8-4v4",
};
const icon = (k) =>
  `<svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="${paths[k]}"/></svg>`;
document.querySelectorAll("[data-icon]").forEach((e) => (e.innerHTML = icon(e.dataset.icon)));
const pages = {
  overview: ["Overview", "overview"],
  analysis: ["AI analysis", "scan"],
  camera: ["Live camera", "camera"],
  deviation: ["Deviation engine", "wave"],
  station: ["Ground station", "station"],
  history: ["History", "history"],
  system: ["System status", "cpu"],
};
$("nav").innerHTML = Object.entries(pages)
  .map(
    ([id, [title, glyph]]) =>
      `${id === "overview" ? "<small>Workspace</small>" : id === "history" ? "<small>Management</small>" : ""}<a href="#${id}" title="${title}">${icon(glyph)}<span>${title}</span></a>`,
  )
  .join("");
function read(key) {
  try {
    return localStorage.getItem(key);
  } catch {
    return null;
  }
}
function save(key, value) {
  try {
    localStorage.setItem(key, value);
    return true;
  } catch {
    return false;
  }
}
function theme(dark) {
  document.documentElement.classList.toggle("dark", dark);
  $("theme").innerHTML = icon(dark ? "sun" : "moon");
  $("theme").title = dark ? "Light mode" : "Dark mode";
}
theme(read("theme") === "dark");
$("theme").onclick = () => {
  theme(!document.documentElement.classList.contains("dark"));
  save("theme", document.documentElement.className);
};
$("menu").onclick = () =>
  document.body.classList.toggle(matchMedia("(max-width: 850px)").matches ? "open" : "collapsed");
$("shade").onclick = () => document.body.classList.remove("open");
$("nav").onclick = $("shade").onclick;
function navigate() {
  const id = location.hash.slice(1);
  const page = Object.hasOwn(pages, id) ? id : "overview";
  document.querySelectorAll("section").forEach((s) => (s.hidden = s.id !== page));
  document.querySelectorAll("nav a").forEach((a) => a.classList.toggle("active", a.hash === "#" + page));
  document.title = ($("title").textContent = pages[page][0]) + " · AGRI-GLIDE";
  document.body.classList.remove("open");
  cameraPage(page === "camera");
  if (page === "station") pollStation();
  window.scrollTo(0, 0);
}
window.addEventListener("hashchange", navigate);
window.addEventListener("DOMContentLoaded", navigate);
const esc = (value) =>
  String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
const label = (s) => esc(s).replaceAll("___", " · ").replaceAll("_", " ");
const date = (s) => new Date(s).toLocaleString();
const badge = (s, tone = "") => `<span class="badge ${tone}">${esc(s)}</span>`;
const line = (name, value) => `<div class="row line"><span>${name}</span><b>${value}</b></div>`;
async function request(path, options = {}) {
  const response = await fetch(path, {
    cache: "no-store",
    redirect: "error",
    signal: AbortSignal.timeout(65000),
    ...options,
  });
  if (!response.ok) {
    const detail = (await response.json().catch(() => ({}))).detail;
    throw Object.assign(
      new Error(
        typeof detail === "string"
          ? detail
          : detail?.error || "Request failed (" + response.status + ")",
      ),
      { status: response.status },
    );
  }
  return response;
}
async function json(path, options) {
  return (await request(path, options)).json();
}
let serverState = "Checking",
  sensorState = "Checking",
  cameraState = "Locked";
function devices() {
  const rows = [
    ["server", "FastAPI server", serverState],
    ["camera", "Hawkeye camera", cameraState],
    ["station", "Ground sensor", sensorState],
  ];
  document
    .querySelectorAll(".devices")
    .forEach(
      (e) =>
        (e.innerHTML = rows
          .map(([glyph, name, state]) =>
            line(
              icon(glyph) + name,
              badge(
                state,
                ["Ready", "Online", "Live"].includes(state)
                  ? "good"
                  : ["Stale", "Offline", "Unavailable"].includes(state)
                    ? "warn"
                    : "",
              ),
            ),
          )
          .join("")),
    );
}
async function health() {
  $("date").innerHTML =
    icon("date") +
    new Date().toLocaleDateString("en-GB", {
      weekday: "short",
      day: "numeric",
      month: "short",
      year: "numeric",
    });
  try {
    const h = await json("/health", { signal: AbortSignal.timeout(4500) });
    serverState = "Online";
    $("ready").textContent = h.model_loaded ? "Models ready" : "Models unavailable";
    $("health").innerHTML =
      line("FastAPI", badge(h.status, h.model_loaded ? "good" : "warn")) +
      line("Device", esc(h.device ?? "—") + " · " + esc(h.threads) + " threads") +
      Object.entries(h.models)
        .map(
          ([key, m]) =>
            line(
              key === "cropnet" ? "CropNet" : "AGRINet",
              esc(m.version) + " · Epoch " + esc(m.epoch),
            ) + line(m.crops ? "Supported crops" : "Disease classes", esc(m.crops?.length ?? m.classes)),
        )
        .join("") +
      esc(h.load_error || "");
  } catch {
    serverState = "Offline";
    $("ready").textContent = "Readiness unknown";
    $("health").textContent = "Server unreachable. Retrying…";
  }
  devices();
}
health();
setInterval(health, 5000);

let records = [];
try {
  records = JSON.parse(read("reports") || "[]")
    .filter((r) => r.result?.timing_ms)
    .slice(0, 40);
} catch {}
let current = null,
  serial = 0,
  previewURL,
  stored = true;
const summary = (r) =>
  r.accepted && r.disease ? label(r.disease) : label(r.crop || "Leaf") + " · Inconclusive";
const tone = (r) => (r.classification === "healthy" ? "good" : "warn");
const pct = (n) => (n * 100).toFixed(1) + "%";
function ranks(items) {
  return (items || [])
    .map(
      (item) =>
        `<div class="rank"><div class="row">${label(item.crop || item.disease)} <b>${pct(item.confidence)}</b></div><progress value="${Number(item.confidence)}" max="1"></progress></div>`,
    )
    .join("");
}
function timing(r) {
  return (
    '<p>Pipeline time in ms · excludes upload and queue</p><div class="times">' +
    Object.entries(r.timing_ms)
      .map(([k, v]) => `<div>${esc(k)}<b>${Number(v).toFixed(2)}</b></div>`)
      .join("") +
    "</div>"
  );
}
function download(data) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], { type: "application/json" }));
  a.download = "agri-glide-" + Date.now() + ".json";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
function report(target, record) {
  const r = record.result;
  target.innerHTML = `<article><div class="row"><h2>${summary(r)}</h2>${badge(r.classification, tone(r))}</div>
 <p>${esc(record.name)} · ${date(record.time)} · ${label(r.crop)} (${esc(r.crop_source)})</p>
 <b>${esc(r.gate.message)}</b>
 <div class="grid"><div><h3>${r.accepted ? "Disease predictions" : "Diagnostic candidates only"}</h3>${ranks(r.top3)}</div><div><h3>CropNet suggestions</h3>${ranks(r.top3_crops)}</div></div>
 <small>Model confidence is uncalibrated. Experimental leaf analysis.</small>
 ${timing(r)}<div class="actions"><button class="primary">View deviations ${icon("arrow")}</button><button>${icon("download")}Download report</button></div>
 ${stored ? "" : "<p>Storage unavailable. Download to keep this result.</p>"}</article>`;
  const [view, dl] = target.querySelectorAll("button");
  view.onclick = () => {
    features(record);
    location.hash = "deviation";
  };
  dl.onclick = () => download(record);
}
function historyView() {
  const first = records[0];
  $("latest").innerHTML = first
    ? `<h3>${summary(first.result)}</h3>${badge(first.result.classification, tone(first.result))}<p>${date(first.time)} · ${Number(first.result.timing_ms.total)} ms</p><a href="#history">Review analysis →</a>`
    : `<div class="empty">${icon("scan")}<b>No analyses yet</b><span>Upload or capture a leaf to see results here.</span></div>`;
  $("performance").innerHTML = first
    ? date(first.time) + timing(first.result)
    : "<p>Run a leaf analysis to measure latency.</p>";
  $("export").disabled = !first;
  $("export").onclick = () => download(records);
  $("records").innerHTML =
    records
      .map(
        ({ result: r, time }) =>
          `<button class="row record"><span>${summary(r)}<small>${date(time)}</small></span>${badge(r.classification, tone(r))}</button>`,
      )
      .join("") || "No saved results.";
  $("records")
    .querySelectorAll("button")
    .forEach(
      (button, i) =>
        (button.onclick = () => {
          report($("review"), records[i]);
          $("review").scrollIntoView();
        }),
    );
  if (first) report($("review"), first);
  features(first);
}
document.querySelectorAll("[data-upload]").forEach(
  (b) =>
    (b.onclick = () => {
      $("file").value = "";
      $("file").click();
    }),
);
$("file").onchange = (e) => {
  if (e.target.files[0]) identify(e.target.files[0]);
};
$("drop").ondragover = (e) => {
  e.preventDefault();
  $("drop").classList.add("over");
};
$("drop").ondragleave = () => $("drop").classList.remove("over");
$("drop").ondrop = (e) => {
  e.preventDefault();
  $("drop").ondragleave();
  if (e.dataTransfer.files[0]) identify(e.dataTransfer.files[0]);
};
function upload(file, crop) {
  const body = new FormData();
  body.append("file", file);
  if (crop) body.append("crop", crop);
  return json(crop ? "/api/analyze" : "/api/identify", { method: "POST", body });
}
async function identify(file, capture = null) {
  location.hash = "analysis";
  const id = ++serial;
  current = null;
  $("crop").disabled = $("analyze").disabled = true;
  $("crop").value = $("result").innerHTML = $("ranking").innerHTML = "";
  $("analysis").querySelector("a").lastChild.textContent = capture ? "Retake" : "Live camera";
  $("filename").textContent = file.name;
  $("preview").hidden = true;
  $("prompt").hidden = false;
  if (previewURL) URL.revokeObjectURL(previewURL);
  if (!["image/jpeg", "image/png", "image/webp"].includes(file.type) || file.size > 10485760) {
    $("message").textContent = "Choose a JPG, PNG or WebP up to 10 MB.";
    return;
  }
  $("preview").src = previewURL = URL.createObjectURL(file);
  $("preview").hidden = false;
  $("prompt").hidden = true;
  $("message").textContent = "Identifying crop…";
  try {
    const r = capture || (await upload(file));
    if (id !== serial) return;
    $("message").textContent = r.gate.message.replaceAll("_", " ");
    if (!r.accepted) {
      $("ranking").innerHTML = timing(r);
      return;
    }
    current = { file, captureId: r.capture_id };
    $("ranking").innerHTML = ranks(r.top3_crops);
    $("crop").value = r.predicted_crop;
    $("crop").disabled = false;
    $("crop").onchange();
  } catch (e) {
    if (id === serial) $("message").textContent = e.message;
  }
}
$("crop").disabled = true;
$("crop").onchange = () => {
  $("analyze").disabled = !current || !$("crop").value;
  $("result").innerHTML = "";
};
$("analyze").onclick = async () => {
  const id = ++serial,
    { file, captureId } = current,
    crop = $("crop").value;
  $("crop").disabled = $("analyze").disabled = true;
  $("result").textContent = "Analyzing leaf…";
  try {
    const result = captureId ? await cameraAnalysis(captureId, crop) : await upload(file, crop);
    if (id !== serial) return;
    delete result.capture_id;
    const record = {
      name: file.name,
      time: new Date().toISOString(),
      note: "Experimental prediction. Confidence is uncalibrated. Verify independently. Unknown results have diagnostic candidates only.",
      result,
    };
    records = [record, ...records].slice(0, 40);
    stored = save("reports", JSON.stringify(records));
    historyView();
    report($("result"), record);
    if (!$("analysis").hidden) $("result").scrollIntoView({ behavior: "smooth", block: "nearest" });
  } catch (e) {
    if (id === serial) $("result").textContent = e.message;
  } finally {
    if (id === serial) $("crop").disabled = $("analyze").disabled = false;
  }
};

const explanations = [
  "Average hue on a linear scale. Hue wraps.",
  "Spread of hue values.",
  "Average color intensity.",
  "Average HSV brightness.",
  "Dominant hue bin.",
  "Fraction with low saturation.",
  "Normalized LAB lightness.",
  "LAB green to red channel.",
  "LAB blue to yellow channel.",
  "Absolute distance from median a*.",
  "Absolute distance from median b*.",
  "Within-image excess green.",
  "Absolute distance from median excess green.",
  "Normalized green and red difference from RGB.",
  "Ratio of red to green.",
  "Mean of the three absolute color departures. Experimental color index.",
  "Local gray-level differences.",
  "Spatial gray-level association.",
  "Concentration of gray-level pairs.",
  "Similarity of neighboring gray levels.",
  "Diversity of gray-level pairs.",
  "Uniform local binary patterns.",
  "Local binary pattern diversity.",
  "Low excess-green area proxy.",
  "Capped component count proxy.",
  "Mean area of low-green components.",
];
function features(record) {
  const box = $("features"),
    r = record?.result;
  if (!r?.observed) {
    box.innerHTML =
      '<p>Analyze a leaf to compare it with the confirmed crop reference.</p><a href="#analysis">Start analysis →</a>';
    return;
  }
  box.innerHTML = `<div class="row"><h3>${label(r.crop)} · ${date(record.time)}</h3><select aria-label="Feature category"><option>All features</option><option>HSV</option><option>LAB</option><option>RGB indices</option><option>Texture</option><option>Region proxies</option></select></div>
 <p>${esc(r.measurement_note)} Compare each pair within its row. Bars show signed departure from the median, from −1 to +1 around zero.</p>
 <details><summary>How are deviations scaled?</summary><p>For difference d = observed − reference, the model uses d / (|d| + max(1.4826 × MAD, 0.01)). MAD is the median absolute deviation in healthy training images. Magnitude does not indicate severity or importance.</p></details>
 <div class="comparison"><div><b id="featureName"></b><p id="explain" role="status"></p><small>Select a row to compare its normalized values.</small></div><div id="pair"></div></div>
 <div class="scroll"><table><thead><tr><th>Feature</th><th>Observed</th><th>Healthy</th><th>Signed Δ</th><th><div class="row"><span>−1</span><span>0</span><span>+1</span></div></th></tr></thead><tbody></tbody></table></div>`;
  const select = box.querySelector("select");
  select.onchange = () => {
    const category = select.selectedIndex;
    const body = box.querySelector("tbody");
    body.replaceChildren();
    Object.keys(r.observed).forEach((name, i) => {
      if (category && category !== [6, 11, 16, 23, 26].findIndex((end) => i < end) + 1) return;
      const d = r.deviation_signature[name];
      const row = body.insertRow();
      row.innerHTML = `<td><button title="${explanations[i]}">${esc(name)}</button></td><td>${r.observed[name].toFixed(5)}</td><td>${r.healthy_reference[name].toFixed(5)}</td><td>${d > 0 ? "+" : ""}${d.toFixed(5)}</td><td><div class="axis"><div style="left:${50 + 50 * Math.min(0, d)}%;width:${50 * Math.abs(d)}%;background:var(--${d < 0 ? "blue" : "green"})"></div></div></td>`;
      row.onclick = () => {
        $("featureName").textContent = name;
        $("explain").textContent = explanations[i];
        $("pair").innerHTML = ["Observed", "Healthy median"]
          .map((title, index) => {
            const value = Number((index ? r.healthy_reference : r.observed)[name]);
            return `<div class="row">${title}<b>${value.toFixed(5)}</b></div><progress value="${value}" max="1" aria-label="${title}"></progress>`;
          })
          .join("");
        body.querySelector(".selected")?.classList.remove("selected");
        row.classList.add("selected");
      };
    });
    body.rows[0]?.click();
  };
  select.onchange();
}
historyView();
