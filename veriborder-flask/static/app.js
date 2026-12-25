"use strict";

const $ = (id) => document.getElementById(id);

// Everything the next screening will send. The files stay in this browser until then.
const state = { document: null, selfies: [], result: null, busy: false, stream: null };

const HINTS = {
  passport: "Show the whole photo page, including the two lines of code at the bottom.",
  general: "Driving licence, college ID, PAN card and similar cards.",
};
const BADGES = { "REAL": "good", "CHECK AGAIN": "warn", "FAKE": "bad", PASS: "good", REVIEW: "warn", FAIL: "bad", SKIPPED: "none" };

// Build elements with textContent only: text read from a document can never turn into HTML.
function element(tag, options = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(options)) {
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value);
  }
  node.append(...children);
  return node;
}

async function api(url, options) {
  let response;
  try {
    response = await fetch(url, options);
  } catch {
    throw new Error("The server cannot be reached. Check your connection and try again.");
  }
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(body.error || `The server answered with an error (${response.status}). Please try again.`);
  }
  return response;
}

// Show an image file in an <img> and release the previous one from memory.
function showImage(img, blob) {
  if (img.src.startsWith("blob:")) URL.revokeObjectURL(img.src);
  img.src = URL.createObjectURL(blob);
}

/* ---------- Input ---------- */

function setMode(mode) {
  document.querySelector(`input[name="mode"][value="${mode}"]`).checked = true;
  $("mode-hint").textContent = HINTS[mode];
}

function setDocument(blob, name) {
  state.document = blob;
  showImage($("document-preview"), blob);
  $("document-preview").hidden = false;
  $("document-text").replaceChildren(element("strong", { text: name }), element("small", { text: "Click to choose another file" }));
  $("run").disabled = state.busy;
}

function setSelfies(blobs, text) {
  state.selfies = blobs;
  for (const img of $("frame-images").children) URL.revokeObjectURL(img.src);
  $("frame-images").replaceChildren(...blobs.map((blob) => {
    const img = element("img", { alt: "Selfie" });
    showImage(img, blob);
    return img;
  }));
  $("frames-text").textContent = text;
  $("frames").hidden = blobs.length === 0;
}

function markSpecimen(id) {
  for (const button of document.querySelectorAll(".specimens button")) {
    button.setAttribute("aria-pressed", String(button.dataset.id === id));
  }
}

function chooseDocument(file) {
  if (!file || state.busy) return;
  if (!["image/jpeg", "image/png", "image/webp"].includes(file.type)) {
    showFailure("Please choose a JPEG, PNG or WebP image. If your phone saves HEIC photos, share the photo as JPEG.");
    return;
  }
  markSpecimen(null);
  setDocument(file, file.name);
}

/* ---------- Screening ---------- */

function showOnly(id) {
  for (const part of ["empty", "busy", "failure", "report"]) $(part).hidden = part !== id;
}

function showFailure(message) {
  $("failure-text").textContent = message;
  showOnly("failure");
}

function setBusy(busy) {
  state.busy = busy;
  document.body.classList.toggle("busy", busy);
  $("run").disabled = busy || !state.document;
}

function revealResults() {
  // On a phone the results sit below the form, so bring them into view.
  if (window.matchMedia("(max-width: 900px)").matches) $("results").scrollIntoView();
}

async function screen(prepare) {
  if (state.busy) return;
  setBusy(true);
  const started = Date.now();
  const tick = () => {
    const seconds = Math.round((Date.now() - started) / 1000);
    $("busy-text").textContent = seconds < 4 ? "Reading the text and analysing the pixels."
      : `${seconds} seconds so far. A free server can take up to a minute, longer if it was asleep.`;
  };
  tick();
  const timer = setInterval(tick, 1000);
  showOnly("busy");
  revealResults();
  try {
    if (prepare) await prepare();
    const form = new FormData();
    form.append("mode", document.querySelector('input[name="mode"]:checked').value);
    form.append("document", state.document, "document");
    state.selfies.forEach((blob, i) => form.append(i ? "selfie2" : "selfie", blob, "selfie"));
    const response = await api("/api/screen", { method: "POST", body: form });
    state.result = await response.json();
    showReport(state.result);
  } catch (error) {
    showFailure(error.message);
  } finally {
    clearInterval(timer);
    setBusy(false);
    revealResults();
  }
}

function badge(text) {
  return element("span", { class: `badge ${BADGES[text]}`, text });
}

function moduleCard(module) {
  const points = module.score === null ? "not scored" : `${module.points} of ${module.max_points} points`;
  const card = element("section", { class: `module ${module.status}` },
    element("header", {}, element("h4", { text: module.title }), badge(module.status), element("span", { class: "points", text: points })),
    element("p", { text: module.summary }));
  if (module.details.length) {
    card.append(element("table", {}, element("tbody", {}, ...module.details.map((row) =>
      element("tr", {}, element("th", { scope: "row", text: row.label }), element("td", { class: row.status, text: row.value }))))));
  }
  return card;
}

function showReport(result) {
  $("verdict").className = `verdict ${result.verdict.split(" ")[0]}`;
  $("verdict-word").textContent = result.verdict;
  $("headline").textContent = result.headline;
  $("score").textContent = result.trust_score;
  $("needle").style.left = `${result.trust_score}%`;
  $("gauge").setAttribute("aria-label", `Trust Score ${result.trust_score} of 100, verdict ${result.verdict}`);
  $("score-note").textContent = result.score_note;

  $("advice").hidden = result.advice.length === 0;
  $("advice-list").replaceChildren(...result.advice.map((text) => element("li", { text })));

  const labels = { name: "Name", document_number_masked: "Document number", date_of_birth: "Date of birth", expiry_date: "Expiry date", nationality: "Nationality" };
  $("fields").replaceChildren(...Object.entries(labels).map(([key, label]) => {
    const value = result.fields[key];
    return element("div", {}, element("dt", { text: label }), element("dd", value ? { text: value } : { class: "missing", text: "Not read" }));
  }));

  $("modules").replaceChildren(...result.modules.map(moduleCard));
  $("heatmap-block").hidden = !result.ela_heatmap;
  if (result.ela_heatmap) $("heatmap").src = result.ela_heatmap;
  $("meta").textContent = `Screening ${result.screening_id}, ${new Date(result.screened_at).toLocaleString()}, ${(result.processing_ms / 1000).toFixed(1)} s. Images were not stored.`;
  $("download-error").textContent = "";
  showOnly("report");
}

async function downloadReport() {
  const button = $("download");
  button.disabled = true;
  $("download-error").textContent = "";
  try {
    const response = await api("/api/report", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(state.result),
    });
    const url = URL.createObjectURL(await response.blob());
    const link = element("a", { href: url, download: `veriborder-report-${state.result.screening_id}.pdf` });
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 10000);
  } catch (error) {
    $("download-error").textContent = error.message;
  } finally {
    button.disabled = false;
  }
}

/* ---------- Test specimens ---------- */

function runSpecimen(specimen) {
  screen(async () => {
    markSpecimen(specimen.id);
    setMode(specimen.mode);
    const load = async (url) => (await api(url)).blob();
    const [doc, ...selfies] = await Promise.all([specimen.document_url, ...specimen.selfie_urls].map(load));
    setDocument(doc, `Specimen ${specimen.id}`);
    setSelfies(selfies, selfies.length === 2 ? "2 simulated webcam frames" : "Specimen selfie");
  });
}

async function loadSpecimens() {
  try {
    const { specimens } = await (await api("/api/specimens")).json();
    $("specimens").replaceChildren(...specimens.map((s) => element("li", {},
      element("button", { type: "button", "data-id": s.id, "aria-pressed": "false", onclick: () => runSpecimen(s) },
        element("span", { text: s.title }),
        element("span", { class: `badge ${BADGES[s.expected]}`, text: s.expected, title: "Expected verdict" }),
        element("small", { text: s.description })))));
  } catch (error) {
    $("specimens").replaceChildren(element("li", { class: "error", text: error.message }));
  }
}

/* ---------- Webcam ---------- */

function closeCamera() {
  if (state.stream) state.stream.getTracks().forEach((track) => track.stop());
  state.stream = null;
  $("video").srcObject = null;
  if ($("camera").open) $("camera").close();
}

async function openCamera() {
  $("camera-error").textContent = "";
  $("capture").disabled = true;
  $("capture").textContent = "Take 2 pictures";
  $("camera").showModal();
  if (!navigator.mediaDevices) {
    $("camera-error").textContent = "Browsers allow the webcam only on https pages and on localhost.";
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "user", width: { ideal: 1280 } }, audio: false });
    if (!$("camera").open) {          // the dialog was closed while the browser asked for permission
      stream.getTracks().forEach((track) => track.stop());
      return;
    }
    state.stream = stream;
    $("video").srcObject = stream;
    await $("video").play();
    $("capture").disabled = false;
  } catch (error) {
    $("camera-error").textContent = error.name === "NotAllowedError"
      ? "The browser did not allow the webcam. Change this in the address bar, or upload a selfie instead."
      : "No webcam could be started. You can upload a selfie instead.";
  }
}

function grabFrame() {
  const video = $("video");
  const scale = Math.min(1, 960 / video.videoWidth);
  const canvas = element("canvas", { width: Math.round(video.videoWidth * scale), height: Math.round(video.videoHeight * scale) });
  canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
  return new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.92));
}

async function captureFrames() {
  $("capture").disabled = true;
  $("capture").textContent = "Turn your head slightly";
  // Take the second picture 0.8 s after the first one, no matter how long encoding takes.
  const first = grabFrame();
  await new Promise((resolve) => setTimeout(resolve, 800));
  if (!state.stream) return;
  const frames = await Promise.all([first, grabFrame()]);
  setSelfies(frames, "2 webcam frames");
  closeCamera();
}

/* ---------- Watchlist ---------- */

async function changeWatchlist(method, body) {
  $("watchlist-error").hidden = true;
  try {
    await api("/api/watchlist", {
      method,
      headers: { "Content-Type": "application/json", "X-Admin-Key": encodeURIComponent($("watchlist-form").elements.key.value) },
      body: JSON.stringify(body),
    });
    await loadWatchlist();
    return true;
  } catch (error) {
    $("watchlist-error").textContent = error.message;
    $("watchlist-error").hidden = false;
    return false;
  }
}

async function loadWatchlist() {
  const { entries, locked } = await (await api("/api/watchlist")).json();
  $("admin-key-row").hidden = !locked;
  $("watchlist-entries").replaceChildren(...entries.map((entry) => element("li", {},
    element("div", {}, element("b", { text: entry.number_masked }), element("span", { text: entry.reason })),
    element("button", { type: "button", class: "link", text: "Remove", "aria-label": `Remove ${entry.number_masked}`,
      onclick: () => changeWatchlist("DELETE", { id: entry.id }) }))));
}

/* ---------- Start ---------- */

async function checkServer() {
  const label = $("server");
  try {
    const health = await (await api("/api/health")).json();
    label.textContent = `Server ready, Tesseract ${health.tesseract}`;
    label.classList.add("ok");
  } catch (error) {
    label.textContent = "Server not ready";
    label.title = error.message;
    label.classList.add("bad");
  }
}

for (const radio of document.querySelectorAll('input[name="mode"]')) {
  radio.addEventListener("change", () => setMode(radio.value));
}
$("document").addEventListener("change", (event) => { chooseDocument(event.target.files[0]); event.target.value = ""; });
$("selfie").addEventListener("change", (event) => {
  if (event.target.files[0] && !state.busy) setSelfies([event.target.files[0]], "1 selfie");
  event.target.value = "";
});
$("clear-selfie").addEventListener("click", () => { if (!state.busy) setSelfies([], ""); });
$("form").addEventListener("submit", (event) => { event.preventDefault(); if (state.document) screen(); });

const drop = $("drop");
for (const type of ["dragenter", "dragover"]) drop.addEventListener(type, (event) => { event.preventDefault(); drop.classList.add("over"); });
for (const type of ["dragleave", "drop"]) drop.addEventListener(type, (event) => { event.preventDefault(); drop.classList.remove("over"); });
drop.addEventListener("drop", (event) => chooseDocument(event.dataTransfer.files[0]));

$("open-camera").addEventListener("click", () => { if (!state.busy) openCamera(); });
$("close-camera").addEventListener("click", closeCamera);
$("camera").addEventListener("close", closeCamera);
$("capture").addEventListener("click", captureFrames);
$("download").addEventListener("click", downloadReport);
$("watchlist").addEventListener("toggle", () => { if ($("watchlist").open) loadWatchlist().catch(() => {}); });
$("watchlist-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const { number, reason } = event.target.elements;
  if (await changeWatchlist("POST", { number: number.value, reason: reason.value })) { number.value = ""; reason.value = ""; }
});

setMode("passport");
checkServer();
loadSpecimens();
