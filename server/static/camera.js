"use strict";
const localCamera = ["localhost", "127.0.0.1", "[::1]"].includes(location.hostname);
let cameraKey = "",
  controller,
  frameURL,
  session = 0,
  watchdog;
function resetTimeout() {
  clearTimeout(watchdog);
  watchdog = setTimeout(() => failure(new Error("Camera timeout")), 65000);
}
function cameraStatus(state, message) {
  cameraState = state;
  devices();
  $("camMessage").textContent = message;
  $("capture").disabled = state !== "Live";
  $("retake").disabled = !cameraKey;
  $("streamNote").textContent = state;
}
function stopPreview() {
  clearTimeout(watchdog);
  controller?.abort();
  controller = null;
  $("stream").hidden = true;
  $("streamNote").hidden = false;
  $("stream").removeAttribute("src");
  if (frameURL) URL.revokeObjectURL(frameURL);
}
function cameraPage(active) {
  if (!active) {
    ++session;
    stopPreview();
    if (cameraKey) cameraStatus("Paused", "Preview paused.");
  } else if (cameraKey) startPreview();
}
function cameraRequest(path, options = {}) {
  if (!localCamera || !cameraKey) throw new Error("Reconnect through Pi loopback before capture.");
  return request("/api/v1/camera/" + path, { headers: { "X-Camera-Key": cameraKey }, ...options });
}
function failure(e) {
  stopPreview();
  if (e.status === 403) {
    cameraKey = "";
    cameraStatus("Locked", "Access denied. Check the key and SSH tunnel.");
  } else cameraStatus("Unavailable", e.message + ". Check the camera and retry.");
}
$("login").onsubmit = (e) => {
  e.preventDefault();
  cameraKey = $("key").value;
  $("key").value = "";
  startPreview();
};
$("lock").onclick = () => {
  ++session;
  stopPreview();
  cameraKey = "";
  $("key").value = "";
  cameraStatus("Locked", "Disconnected.");
};
if (!localCamera) {
  $("login").hidden = true;
  cameraStatus("Restricted", "Use SSH port forwarding to the Pi and open the dashboard on localhost.");
} else cameraStatus("Locked", "Enter the camera key to check availability.");

// The Hawkeye stream uses a fixed multipart boundary without Content-Length.
// Keep one bounded frame buffer and recognize delimiters split across chunks.
async function frames(response, signal) {
  const delimiter = new TextEncoder().encode("\r\n--frame");
  const bytes = new Uint8Array(10 * 1024 * 1024 + 256);
  let length = 0,
    start = -1;
  const reader = response.body.getReader();
  while (!signal.aborted) {
    const { done, value } = await reader.read();
    if (signal.aborted) return;
    if (done) throw new Error("Preview ended");
    for (const byte of value) {
      if (length === bytes.length) throw new Error("Invalid preview frame");
      bytes[length++] = byte;
      if (
        start < 0 &&
        length >= 4 &&
        byte === 10 &&
        bytes[length - 2] === 13 &&
        bytes[length - 3] === 10 &&
        bytes[length - 4] === 13
      )
        start = length;
      if (
        start < 0 ||
        byte !== 101 ||
        !delimiter.every((b, i) => bytes[length - delimiter.length + i] === b)
      )
        continue;
      resetTimeout();
      const image = new Blob([bytes.subarray(start, length - delimiter.length)], { type: "image/jpeg" });
      const old = frameURL;
      $("stream").src = frameURL = URL.createObjectURL(image);
      if (old) URL.revokeObjectURL(old);
      $("stream").hidden = false;
      $("streamNote").hidden = true;
      if (cameraState !== "Live") cameraStatus("Live", "Live preview · autofocus on capture");
      start = -1;
      length = 0;
    }
  }
}
async function startPreview() {
  const id = ++session;
  stopPreview();
  controller = new AbortController();
  const signal = controller.signal;
  resetTimeout();
  cameraStatus("Connecting", "Checking camera…");
  try {
    const status = await (await cameraRequest("status", { signal })).json();
    if (id !== session) return;
    if (!status.ready) throw new Error("Camera not ready");
    await frames(await cameraRequest("preview", { signal }), signal);
  } catch (e) {
    if (id === session && !signal.aborted) failure(e);
  }
}
$("retake").onclick = startPreview;
async function cameraAnalysis(capture_id, crop) {
  try {
    return await (
      await cameraRequest("capture?" + new URLSearchParams({ capture_id, crop }), { method: "POST" })
    ).json();
  } catch (e) {
    if (e.status === 403) failure(e);
    throw e;
  }
}
$("capture").onclick = async () => {
  const id = ++session;
  stopPreview();
  cameraStatus("Capturing", "Focusing and identifying crop…");
  $("retake").disabled = true;
  try {
    const r = await (await cameraRequest("capture", { method: "POST" })).json();
    if (id !== session) return;
    const blob = await (await cameraRequest("still/" + encodeURIComponent(r.capture_id))).blob();
    if (id !== session) return;

    identify(new File([blob], "Hawkeye.jpg", { type: "image/jpeg" }), r);
  } catch (e) {
    if (id === session) failure(e);
  }
};
