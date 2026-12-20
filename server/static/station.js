"use strict";
const measurements = [
  ["temperature_c", "Temperature", "°C", "temp"],
  ["humidity_pct", "Air humidity", "%", "water"],
  ["soil_moisture_pct", "Soil moisture", "%", "soil"],
  ["soil_raw", "Raw ADC", "counts", "wave"],
];
let readings = [],
  poll = 0;
$("metric").innerHTML = measurements.map(([, name]) => "<option>" + name + "</option>").join("");
$("metric").onchange = drawChart;
$("node").onchange = pollStation;
function drawChart() {
  const [key, name, unit] = measurements[$("metric").selectedIndex];
  const valid = readings.filter((r) => Number.isFinite(r[key]));
  const box = $("chart");
  if (!valid.length) {
    box.textContent = "No readings available for this measurement.";
    return;
  }
  const values = valid.map((r) => r[key]),
    lo = Math.min(...values),
    hi = Math.max(...values);
  const pad = Math.max(0.1, (hi - lo) * 0.12);
  const time = (r) => Date.parse(r.timestamp);
  const first = time(readings[0]),
    last = time(readings.at(-1));
  const x = (r) => (first === last ? 450 : 65 + (810 * (time(r) - first)) / (last - first));
  const y = (v) => 220 - (200 * (v - lo + pad)) / (hi - lo + 2 * pad);
  let graph = "",
    prev;
  for (let i = 0; i <= 4; i++) {
    const v = lo - pad + ((hi - lo + 2 * pad) * i) / 4;
    graph += `<path d="M65 ${y(v)}h810" stroke="currentColor" opacity=".15"/><text x="0" y="${y(v) + 5}">${+v.toFixed(2)}</text>`;
  }
  for (const r of readings) {
    if (!Number.isFinite(r[key])) {
      prev = null;
      continue;
    }
    if (prev && time(r) - time(prev) <= 15000)
      graph += `<path d="M${x(prev)} ${y(prev[key])}L${x(r)} ${y(r[key])}" stroke="var(--green)" stroke-width="3"/>`;
    graph += `<circle cx="${x(r)}" cy="${y(r[key])}" r="5" fill="var(--green)" tabindex="0" data-index="${valid.indexOf(r)}"/>`;
    prev = r;
  }
  box.innerHTML = `<b></b><div class="scroll"><svg viewBox="0 0 900 250" aria-label="${name} history">${graph}</svg></div><div class="row"><small>${date(first)}</small><small>${date(last)}</small></div>`;
  function show(r) {
    box.querySelector("b").textContent = r[key] + " " + unit + " · " + date(r.timestamp);
  }
  show(valid.at(-1));
  box
    .querySelectorAll("circle")
    .forEach((c) => (c.onfocus = c.onpointerenter = c.onclick = () => show(valid[c.dataset.index])));
}
function showStation(node, sample, error = false) {
  sensorState = error
    ? "Unavailable"
    : node
      ? node.status[0].toUpperCase() + node.status.slice(1)
      : "Waiting";
  devices();
  document
    .querySelectorAll(".metrics")
    .forEach(
      (box) =>
        (box.innerHTML = measurements
          .map(
            ([field, name, unit, glyph]) =>
              `<article><div class="metricIcon">${icon(glyph)}</div><div>${name}<strong>${sample?.[field] ?? "—"} <span>${unit}</span></strong></div></article>`,
          )
          .join("")),
    );
  document
    .querySelectorAll(".sensorNote")
    .forEach(
      (e) =>
        (e.innerHTML = error
          ? "Sensor service unavailable · retrying"
          : (node ? esc(node.node_id) + " · " + sensorState + " · " : "") +
            (sample ? "Last reading " + date(sample.timestamp) : "Waiting for ground sensor")),
    );
}
async function pollStation() {
  const id = ++poll;
  const get = (path) => json("/api/v1/sensors/" + path, { signal: AbortSignal.timeout(4500) });
  try {
    const [status, latest] = await Promise.all([get("status"), get("latest")]);
    if (id !== poll) return;
    const nodes = status.nodes.filter((n) => !n.simulated && !status.simulated);
    const node = nodes.find((n) => n.node_id === $("node").value) || nodes[0];
    const options =
      nodes.map((n) => `<option>${esc(n.node_id)}</option>`).join("") || "<option>No nodes</option>";
    if ($("node").innerHTML !== options) $("node").innerHTML = options;
    if (node) $("node").value = node.node_id;
    showStation(
      node,
      latest.find((r) => node && r.node_id === node.node_id && !r.simulated),
    );
    if (!$("station").hidden) {
      const data = node ? await get("history?limit=60&node_id=" + encodeURIComponent(node.node_id)) : [];
      if (id !== poll) return;
      readings = data.filter((r) => !r.simulated).reverse();
      drawChart();
    }
  } catch {
    if (id === poll) {
      showStation(null, null, true);
      readings = [];
      drawChart();
    }
  }
}
showStation();
pollStation();
setInterval(pollStation, 5000);
