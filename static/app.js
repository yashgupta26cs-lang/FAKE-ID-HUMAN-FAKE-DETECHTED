/* VeriBorder AI — front end (v15, obsidian rewrite)
   Plain JavaScript, no build step. Every value that comes from the server or from
   an uploaded file name is written with textContent, never as HTML. */
(() => {
  "use strict";

  const MAX_BYTES = 12 * 1024 * 1024;
  const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

  const $ = (id) => document.getElementById(id);

  // ------------------------------------------------------------------ DOM helpers
  function el(tag, props, ...children) {
    const node = document.createElement(tag);
    if (props) {
      for (const [key, value] of Object.entries(props)) {
        if (value === null || value === undefined || value === false) continue;
        if (key === "class") node.className = value;
        else if (key === "text") node.textContent = value;
        else node.setAttribute(key, value === true ? "" : String(value));
      }
    }
    for (const child of children.flat()) {
      if (child === null || child === undefined || child === false) continue;
      node.append(child instanceof Node ? child : document.createTextNode(String(child)));
    }
    return node;
  }

  // Static, trusted SVG markup only.
  const ICONS = {
    pass: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M5 12.5l4.5 4.5L19 7.5" fill="none" stroke="currentColor" stroke-width="3"/></svg>',
    fail: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 6l12 12M18 6L6 18" fill="none" stroke="currentColor" stroke-width="3"/></svg>',
    warn: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 4v10" fill="none" stroke="currentColor" stroke-width="3"/><rect x="10.5" y="17" width="3" height="3" fill="currentColor"/></svg>',
  };

  function icon(kind, cls) {
    const span = el("span", { class: cls, "aria-hidden": "true" });
    span.innerHTML = ICONS[kind] || "";
    return span;
  }

  function show(node, text) { node.textContent = text; node.hidden = false; }
  function hide(node) { node.textContent = ""; node.hidden = true; }

  function fmtDate(iso) {
    const m = /^(\d{4})-(\d{2})-(\d{2})$/.exec(String(iso || ""));
    if (!m) return iso ? String(iso) : "—";
    return `${Number(m[3])} ${MONTHS[Number(m[2]) - 1]} ${m[1]}`;
  }

  function fmtDateTime(iso) {
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return String(iso || "—");
    return d.toLocaleString([], { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
  }

  function titleCase(s) {
    return String(s || "").toLowerCase().replace(/(^|[\s'-])([a-z])/g, (all, sep, ch) => sep + ch.toUpperCase());
  }

  function pct(x) {
    const n = Number(x);
    return Number.isFinite(n) ? Math.round(n * 100) : 0;
  }

  function safeMediaUrl(u) {
    return typeof u === "string" && /^\/(uploads|samples)\/[A-Za-z0-9._-]+$/.test(u) ? u : null;
  }

  // Inline JPEG proof images returned by /api/screen (Privacy Shield scans never touch the disk)
  function safeImageSrc(u) {
    if (typeof u === "string" && /^data:image\/jpeg;base64,[A-Za-z0-9+/=]+$/.test(u)) return u;
    return safeMediaUrl(u);
  }

  function verdictKind(codeOrText) {
    const v = String(codeOrText || "").toUpperCase();
    if (v.startsWith("CLEAR")) return "real";
    if (v.startsWith("REJECT")) return "fake";
    return "review";
  }

  const VERDICTS = {
    real: { label: "REAL — IDENTITY VERIFIED", short: "REAL", icon: "pass",
            summary: "The document passed every check and the live face matches its photo." },
    fake: { label: "FAKE — VERIFICATION FAILED", short: "FAKE", icon: "fail",
            summary: "This document failed at least one critical check. Do not accept it." },
    review: { label: "CHECK AGAIN — MANUAL REVIEW REQUIRED", short: "CHECK AGAIN", icon: "warn",
              summary: "Some checks were not conclusive. A person should review this document before accepting it." },
  };

  // Confidence tiers shown on the verdict banner (same bands as the How It Works legend).
  // The tier follows the server verdict: CLEAR needs score >= 75 and no critical finding.
  function verdictTier(data, kind) {
    const score = Number(data.trust_score);
    if (data.quality_gate) return { cls: "review", name: "Uncertain — Retake" };
    if (kind === "fake") return { cls: "fake", name: "Forgery Alert" };
    if (kind === "review") return { cls: "review", name: "Uncertain — Retake" };
    if (Number.isFinite(score) && score >= 90) return { cls: "real", name: "Certain Match" };
    return { cls: "confident", name: "Confident Match" };
  }

  // Face similarity badge: engine status decides pass or fail, the cosine score decides the band.
  function faceTier(bio) {
    const sim = pct(bio.similarity);
    if (bio.status === "MATCH") return sim >= 90 ? { cls: "real", name: "Certain Match" } : { cls: "confident", name: "Confident Match" };
    if (bio.status === "INCONCLUSIVE") return { cls: "review", name: "Uncertain — Retake" };
    if (bio.status === "MISMATCH") return { cls: "fake", name: "Mismatch" };
    return { cls: "review", name: "Not compared" };
  }

  // ------------------------------------------------------------------ elements
  const workspace = $("workspace");
  const resultView = $("result");

  const docDrop = $("doc-drop");
  const docInput = $("doc-input");
  const docPreview = $("doc-preview");
  const docPreviewImg = $("doc-preview-img");
  const docName = $("doc-name");
  const docError = $("doc-error");

  const tabs = Array.from(document.querySelectorAll('.segmented [role="tab"]'));
  const panelWebcam = $("panel-webcam");
  const panelUpload = $("panel-upload");
  const video = $("camera-video");
  const cameraIdle = $("camera-idle");
  const cameraStartBtn = $("camera-start");
  const cameraActions = $("camera-actions");
  const faceDrop = $("face-drop");
  const faceInput = $("face-input");
  const facePreview = $("face-preview");
  const facePreviewImg = $("face-preview-img");
  const faceName = $("face-name");
  const faceRemoveBtn = $("face-remove");
  const faceError = $("face-error");
  const livePrompt = $("live-prompt");
  const liveResult = $("live-result");

  const verifyBtn = $("verify-btn");
  const verifyHint = $("verify-hint");
  const verifyError = $("verify-error");

  const workspaceCard = $("workspace-card");
  const progress = $("scan-progress");
  const privacyToggle = $("privacy-toggle");
  const privacyLabel = $("privacy-label");
  const modeButtons = Array.from(document.querySelectorAll("[data-doc-mode]"));
  const sampleSelect = $("sample-select");
  const sampleStatus = $("sample-status");

  const state = {
    doc: null, docLabel: "", docUrl: null,
    face: null, faceLabel: "", faceUrl: null, faceSource: null, liveness: null,
    mode: "webcam",
    docMode: "passport",
    privacy: true,
    stream: null,
    busy: false,
    samples: [],
  };

  // ------------------------------------------------------------------ file intake
  function checkImage(file, errorNode) {
    hide(errorNode);
    if (!file) return false;
    if (file.type && !file.type.startsWith("image/")) {
      show(errorNode, "Choose an image file (JPG, PNG or WEBP).");
      return false;
    }
    if (file.size > MAX_BYTES) {
      show(errorNode, "This image is larger than 12 MB. Choose a smaller file.");
      return false;
    }
    if (file.size === 0) {
      show(errorNode, "This file is empty.");
      return false;
    }
    return true;
  }

  function setDocument(blob, label) {
    if (!checkImage(blob, docError)) return;
    if (state.docUrl) URL.revokeObjectURL(state.docUrl);
    state.doc = blob;
    state.docLabel = label || blob.name || "document.jpg";
    state.docUrl = URL.createObjectURL(blob);
    docPreviewImg.src = state.docUrl;
    docName.textContent = state.docLabel;
    docDrop.hidden = true;
    docPreview.hidden = false;
    updateVerify();
  }

  function clearDocument() {
    if (state.docUrl) URL.revokeObjectURL(state.docUrl);
    state.doc = null;
    state.docLabel = "";
    state.docUrl = null;
    docPreviewImg.removeAttribute("src");
    docName.textContent = "";
    docPreview.hidden = true;
    docDrop.hidden = false;
    hide(docError);
    updateVerify();
  }

  function setFace(blob, source, label) {
    if (!checkImage(blob, faceError)) return;
    if (state.faceUrl) URL.revokeObjectURL(state.faceUrl);
    state.face = blob;
    state.faceSource = source;
    state.liveness = null;
    showLiveness(null);
    state.faceLabel = label || blob.name || "face.jpg";
    state.faceUrl = URL.createObjectURL(blob);
    facePreviewImg.src = state.faceUrl;
    faceName.textContent = source === "webcam" ? "Captured from webcam" : state.faceLabel;
    faceRemoveBtn.textContent = source === "webcam" ? "Retake" : "Remove";
    syncFacePanels();
    updateVerify();
  }

  function clearFace() {
    if (state.faceUrl) URL.revokeObjectURL(state.faceUrl);
    state.face = null;
    state.faceSource = null;
    state.liveness = null;
    showLiveness(null);
    state.faceLabel = "";
    state.faceUrl = null;
    facePreviewImg.removeAttribute("src");
    faceName.textContent = "";
    hide(faceError);
    syncFacePanels();
    updateVerify();
  }

  function syncFacePanels() {
    const hasFace = Boolean(state.face);
    facePreview.hidden = !hasFace;
    panelWebcam.hidden = hasFace || state.mode !== "webcam";
    panelUpload.hidden = hasFace || state.mode !== "upload";
  }

  function wireDropzone(zone, input, onFile) {
    zone.addEventListener("click", () => input.click());
    zone.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        input.click();
      }
    });
    input.addEventListener("change", () => {
      const file = input.files && input.files[0];
      if (file) onFile(file);
      input.value = "";
    });
    zone.addEventListener("dragover", (e) => {
      e.preventDefault();
      zone.classList.add("is-over");
    });
    zone.addEventListener("dragleave", () => zone.classList.remove("is-over"));
    zone.addEventListener("drop", (e) => {
      e.preventDefault();
      zone.classList.remove("is-over");
      const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
      if (file) onFile(file);
    });
  }

  // A file dropped outside a drop zone must not navigate away from the page.
  window.addEventListener("dragover", (e) => e.preventDefault());
  window.addEventListener("drop", (e) => e.preventDefault());

  wireDropzone(docDrop, docInput, (f) => setDocument(f, f.name));
  wireDropzone(faceDrop, faceInput, (f) => setFace(f, "upload", f.name));
  // Phones only (see .take-photo in style.css): opens the back camera directly.
  const docCameraInput = $("doc-camera-input");
  $("doc-camera").addEventListener("click", () => docCameraInput.click());
  docCameraInput.addEventListener("change", () => {
    const file = docCameraInput.files && docCameraInput.files[0];
    if (file) setDocument(file, file.name);
    docCameraInput.value = "";
  });
  $("doc-remove").addEventListener("click", () => { clearDocument(); docDrop.focus(); });

  faceRemoveBtn.addEventListener("click", () => {
    const wasWebcam = state.faceSource === "webcam";
    clearFace();
    if (wasWebcam && state.mode === "webcam") startCamera();
    else if (state.mode === "upload") faceDrop.focus();
  });

  // ------------------------------------------------------------------ face source toggle
  function setMode(mode, keepFace) {
    if (mode !== "webcam" && mode !== "upload") return;
    const changed = mode !== state.mode;
    state.mode = mode;
    for (const t of tabs) {
      const on = t.dataset.mode === mode;
      t.setAttribute("aria-selected", on ? "true" : "false");
      t.tabIndex = on ? 0 : -1;
    }
    if (mode !== "webcam") stopCamera();
    if (changed && !keepFace && state.face) clearFace();
    syncFacePanels();
  }

  tabs.forEach((tab, i) => {
    tab.addEventListener("click", () => setMode(tab.dataset.mode, false));
    tab.addEventListener("keydown", (e) => {
      if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
      e.preventDefault();
      const next = tabs[(i + (e.key === "ArrowRight" ? 1 : tabs.length - 1)) % tabs.length];
      next.focus();
      setMode(next.dataset.mode, false);
    });
  });

  // ------------------------------------------------------------------ webcam
  function cameraErrorText(err) {
    const name = err && err.name;
    if (name === "NotAllowedError" || name === "SecurityError") {
      return "Camera access was blocked. Allow it in your browser's address bar, or use Upload photo instead.";
    }
    if (name === "NotFoundError" || name === "OverconstrainedError") {
      return "No camera was found on this device. Use Upload photo instead.";
    }
    if (name === "NotReadableError") {
      return "The camera is in use by another app. Close it and try again, or use Upload photo.";
    }
    return "The camera could not be started. Use Upload photo instead.";
  }

  async function startCamera() {
    hide(faceError);
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      show(faceError, window.isSecureContext
        ? "This browser cannot use a camera. Use Upload photo instead."
        : "The camera needs a secure (https) connection. Use Upload photo instead.");
      return;
    }
    cameraStartBtn.disabled = true;
    cameraStartBtn.textContent = "Starting camera…";
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 960 } },
        audio: false,
      });
      if (state.mode !== "webcam" || state.face || !workspace.offsetParent) {
        stream.getTracks().forEach((t) => t.stop());   // the user moved on meanwhile
        return;
      }
      state.stream = stream;
      video.srcObject = stream;
      video.hidden = false;
      cameraIdle.hidden = true;
      cameraActions.hidden = false;
      try { await video.play(); } catch (_) { /* autoplay with muted video normally succeeds */ }
    } catch (err) {
      show(faceError, cameraErrorText(err));
    } finally {
      cameraStartBtn.disabled = false;
      cameraStartBtn.textContent = "Start camera";
    }
  }

  function stopCamera() {
    if (state.stream) {
      state.stream.getTracks().forEach((t) => t.stop());
      state.stream = null;
    }
    video.srcObject = null;
    video.hidden = true;
    cameraIdle.hidden = false;
    cameraActions.hidden = true;
  }

  // ------------------------------------------------------------------ liveness (anti-spoofing)
  // Two frames 1.2 s apart (plus a few in between) are compared in the face area. A live
  // person who turns their head changes many pixels; a printed photo or a phone screen
  // held still changes almost none. Thresholds: pixels whose brightness moved by more than
  // LIVE_PIXEL_DELTA (0-255) after a light blur, as a share of the centre region.
  const LIVE_PIXEL_DELTA = 18;
  const LIVE_MIN_SHARE = 0.015;     // 1.5% of the face area must move
  const LIVE_GAP_MS = 1200;

  function grabSmallGray(w, h) {
    const c = document.createElement("canvas");
    c.width = w; c.height = h;
    const ctx = c.getContext("2d", { willReadFrequently: true });
    ctx.filter = "blur(1px)";
    ctx.drawImage(video, 0, 0, w, h);
    const px = ctx.getImageData(0, 0, w, h).data;
    const g = new Uint8ClampedArray(w * h);
    for (let i = 0, j = 0; i < px.length; i += 4, j++) g[j] = (px[i] * 77 + px[i + 1] * 150 + px[i + 2] * 29) >> 8;
    return g;
  }

  function motionShare(a, b, w, h) {
    // centre 60% x 80% of the frame, where the face is
    const x0 = Math.floor(w * 0.2), x1 = Math.ceil(w * 0.8), y0 = Math.floor(h * 0.1), y1 = Math.ceil(h * 0.9);
    let moved = 0, total = 0;
    for (let y = y0; y < y1; y++) {
      for (let x = x0; x < x1; x++) {
        const i = y * w + x;
        if (Math.abs(a[i] - b[i]) > LIVE_PIXEL_DELTA) moved++;
        total++;
      }
    }
    return total ? moved / total : 0;
  }

  async function runLiveness() {
    const w = 160, h = Math.max(1, Math.round(160 * video.videoHeight / video.videoWidth));
    const first = grabSmallGray(w, h);
    let peak = 0;
    const steps = 6;
    for (let k = 1; k <= steps; k++) {
      await wait(LIVE_GAP_MS / steps);
      peak = Math.max(peak, motionShare(first, grabSmallGray(w, h), w, h));
    }
    return { status: peak >= LIVE_MIN_SHARE ? "PASS" : "FAIL", motion: Math.round(peak * 10000) / 100,
             threshold: LIVE_MIN_SHARE * 100, gap_ms: LIVE_GAP_MS };
  }

  async function capturePhoto() {
    const w = video.videoWidth;
    const h = video.videoHeight;
    if (!w || !h) {
      show(faceError, "The camera is not ready yet. Wait a second and try again.");
      return;
    }
    const captureBtn = $("camera-capture");
    if (captureBtn.disabled) return;
    captureBtn.disabled = true;
    hide(faceError);
    livePrompt.hidden = false;
    livePrompt.textContent = "Move your head slightly left or right…";
    let live;
    try {
      live = await runLiveness();
    } catch (_) {
      live = { status: "ERROR", motion: 0 };
    }
    livePrompt.hidden = true;
    captureBtn.disabled = false;
    if (!video.videoWidth) return;   // camera was turned off meanwhile
    const canvas = document.createElement("canvas");
    canvas.width = w;
    canvas.height = h;
    canvas.getContext("2d").drawImage(video, 0, 0, w, h);
    canvas.toBlob((blob) => {
      if (!blob) {
        show(faceError, "The photo could not be captured. Try again or use Upload photo.");
        return;
      }
      stopCamera();
      setFace(blob, "webcam", "webcam-capture.jpg");
      state.liveness = live;
      showLiveness(live);
    }, "image/jpeg", 0.92);
  }

  function showLiveness(live) {
    if (!live) { liveResult.hidden = true; return; }
    liveResult.hidden = false;
    liveResult.className = `live-result is-${live.status === "PASS" ? "pass" : "warn"}`;
    liveResult.textContent = live.status === "PASS"
      ? `Liveness passed: natural movement detected (${live.motion}% of the face area moved).`
      : "Liveness / spoof warning: no movement detected. A printed photo or a screen may have been shown. Retake and move your head slightly.";
  }

  cameraStartBtn.addEventListener("click", startCamera);
  $("camera-capture").addEventListener("click", capturePhoto);
  $("camera-stop").addEventListener("click", stopCamera);
  window.addEventListener("pagehide", stopCamera);

  // ------------------------------------------------------------------ verify button state
  function updateVerify() {
    const ready = Boolean(state.doc && state.face);
    verifyBtn.disabled = !ready || state.busy;
    if (state.busy) return;
    if (ready) verifyHint.textContent = "Ready. Screening takes about 1.5 to 2 seconds.";
    else if (!state.doc && !state.face) verifyHint.textContent = "Add a document and a face photo to continue.";
    else if (!state.doc) verifyHint.textContent = "Add the document image to continue.";
    else verifyHint.textContent = "Add a face photo, from the webcam or a file, to continue.";
  }

  // ------------------------------------------------------------------ test samples
  function populateSamples(cases) {
    state.samples = cases;
    while (sampleSelect.options.length > 1) sampleSelect.remove(1);
    sampleSelect.querySelectorAll("optgroup").forEach((g) => g.remove());
    const groups = [
      ["genuine", "Genuine Documents"],
      ["threat", "Forged / Tampered"],
    ];
    for (const [key, title] of groups) {
      const members = cases.filter((c) => (c.group || (c.expected === "REAL" ? "genuine" : "threat")) === key);
      if (!members.length) continue;
      const og = el("optgroup", { label: `${title} (${members.length})` });
      for (const c of members) {
        const num = String(c.id || "").slice(0, 2);
        const outcome = c.expected === "REAL" ? "expect REAL" : "expect FAKE";
        og.append(el("option", { value: c.id, text: `${/^\d\d$/.test(num) ? num + " · " : ""}${c.label} (${outcome})` }));
      }
      sampleSelect.append(og);
    }
  }

  async function loadSampleList(attempt) {
    try {
      const res = await fetch("/api/samples", { cache: "no-store" });
      if (!res.ok) throw new Error(String(res.status));
      const data = await res.json();
      if (data.ready && Array.isArray(data.cases)) {
        populateSamples(data.cases);
        sampleSelect.disabled = false;
        sampleStatus.textContent = "";
        return;
      }
      sampleSelect.disabled = true;
      if (data.status === "generating" && attempt < 45) {
        sampleStatus.textContent = "Preparing test samples…";
        setTimeout(() => loadSampleList(attempt + 1), 4000);
      } else {
        sampleStatus.textContent = "Test samples are not available on this server right now.";
      }
    } catch (_) {
      sampleSelect.disabled = true;
      if (attempt < 6) {
        sampleStatus.textContent = "Connecting…";
        setTimeout(() => loadSampleList(attempt + 1), 3000 * (attempt + 1));
      } else {
        sampleStatus.textContent = "Test samples could not be loaded.";
      }
    }
  }

  async function fetchBlob(url) {
    const res = await fetch(url, { cache: "no-store" });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return res.blob();
  }

  sampleSelect.addEventListener("change", async () => {
    const c = state.samples.find((s) => s.id === sampleSelect.value);
    if (!c) return;
    const docUrl = safeMediaUrl(c.document_url);
    const selfieUrl = safeMediaUrl(c.selfie_url);
    if (!docUrl || !selfieUrl) return;
    sampleSelect.disabled = true;
    sampleStatus.textContent = "Loading sample…";
    hide(verifyError);
    try {
      const [docBlob, selfieBlob] = await Promise.all([fetchBlob(docUrl), fetchBlob(selfieUrl)]);
      setDocument(docBlob, c.document);
      stopCamera();
      setMode("upload", true);
      setFace(selfieBlob, "sample", c.selfie);
      setDocMode(c.doc_mode || "passport");
      sampleStatus.textContent = `Loaded “${c.label}” in ${state.docMode === "general" ? "General Photo ID" : "Passport"} mode. Press Verify Identity.`;
    } catch (_) {
      sampleStatus.textContent = "That sample could not be loaded. Try again.";
    } finally {
      sampleSelect.value = "";
      sampleSelect.disabled = false;
    }
  });

  // ------------------------------------------------------------------ scan state (one indeterminate bar)
  // While /api/screen runs: a single indeterminate progress bar and an optical scanline across
  // the document preview. Both stop the moment the response arrives. No artificial delay.
  function startScan() {
    workspaceCard.classList.add("is-scanning");
    progress.hidden = false;
  }

  function stopScan() {
    workspaceCard.classList.remove("is-scanning");
    progress.hidden = true;
  }

  const wait = (ms) => new Promise((r) => setTimeout(r, ms));

  // ------------------------------------------------------------------ document mode + privacy shield
  function setDocMode(mode) {
    state.docMode = mode === "general" ? "general" : "passport";
    modeButtons.forEach((b) => {
      const on = b.dataset.docMode === state.docMode;
      b.classList.toggle("is-active", on);
      b.setAttribute("aria-pressed", on ? "true" : "false");
    });
    $("mode-hint").textContent = state.docMode === "general"
      ? "General photo ID: reads Name, DOB, ID number and Valid Thru from the printed card. No MRZ needed."
      : "Passport: full ICAO 9303 MRZ check-digit math, expiry, forensics, face match and watchlist.";
    const sub = $("doc-step-sub");
    if (sub) sub.textContent = state.docMode === "general"
      ? "Front of a driving licence, college ID, PAN or employee card"
      : "Passport data page with the two MRZ lines visible";
  }
  modeButtons.forEach((b) => b.addEventListener("click", () => setDocMode(b.dataset.docMode)));

  function setPrivacy(on) {
    state.privacy = Boolean(on);
    privacyToggle.setAttribute("aria-checked", state.privacy ? "true" : "false");
    privacyToggle.classList.toggle("is-on", state.privacy);
    privacyLabel.textContent = state.privacy ? "Privacy Shield: ON" : "Privacy Shield: OFF";
    const badge = $("ram-badge");
    if (badge) badge.hidden = !state.privacy;
  }
  privacyToggle.addEventListener("click", () => setPrivacy(!state.privacy));

  // ------------------------------------------------------------------ verification
  async function verify() {
    if (!state.doc || !state.face || state.busy) return;
    state.busy = true;
    hide(verifyError);
    verifyBtn.disabled = true;
    verifyBtn.textContent = "Verifying…";
    verifyHint.textContent = "";
    startScan();
    const slow = setTimeout(() => {
      verifyHint.textContent = "Still working. If the server was asleep it can take up to a minute to wake up.";
    }, 7000);

    const form = new FormData();
    form.append("document_image", state.doc, state.docLabel || "document.jpg");
    form.append("live_selfie", state.face, state.faceLabel || "face.jpg");
    if (state.faceSource === "webcam" && state.liveness) form.append("liveness", JSON.stringify(state.liveness));
    form.append("doc_mode", state.docMode);
    form.append("privacy_mode", state.privacy ? "true" : "false");

    try {
      const res = await fetch("/api/screen", { method: "POST", body: form });
      let data = null;
      try { data = await res.json(); } catch (_) { data = null; }
      if (!res.ok || !data) {
        const detail = data && typeof data.detail === "string" ? data.detail : null;
        throw new Error(detail || `Verification failed (error ${res.status}). Try again.`);
      }
      stopCamera();
      renderResult(data);
    } catch (err) {
      const msg = err instanceof TypeError
        ? "Could not reach the server. Check your connection and try again."
        : (err && err.message) || "Verification failed. Try again.";
      show(verifyError, msg);
    } finally {
      clearTimeout(slow);
      stopScan();
      state.busy = false;
      verifyBtn.replaceChildren("Verify Identity ", el("span", { class: "arrow", "aria-hidden": "true", text: "→" }));
      updateVerify();
    }
  }

  verifyBtn.addEventListener("click", verify);

  // ------------------------------------------------------------------ plain-English reasons
  const FIELD_NAMES = {
    document_number: "document number",
    date_of_birth: "date of birth",
    expiry_date: "expiry date",
    optional_data: "personal number",
  };
  const DOC_TYPE_LABELS = {
    PASSPORT: "Passport (TD3)", VISA: "Visa (MRV-A)",
    NATIONAL_ID: "National ID card (TD1)", DRIVING_LICENCE: "Driving licence", DL: "Driving licence",
    PHOTO_ID: "Photo ID card", COLLEGE_ID: "College / student ID", PAN_CARD: "PAN card", EMPLOYEE_ID: "Employee ID",
  };

  function joinWords(list) {
    if (list.length <= 1) return list.join("");
    return `${list.slice(0, -1).join(", ")} and ${list[list.length - 1]}`;
  }

  function watchlistReason(record) {
    const raw = String((record && record.reason) || "");
    const [head, ...rest] = raw.split(" - ");
    const tail = rest.join(" - ");
    return tail ? `${titleCase(head)}, ${tail}` : titleCase(head);
  }

  function reasonForFlag(flag, data) {
    const layers = data.layers || {};
    const mrz = layers.mrz || {};
    const bio = layers.biometric || {};
    const ela = layers.ela || {};
    const doc = data.document || {};
    const need = pct(bio.threshold || 0.5);

    switch (flag.code) {
      case "MRZ_CHECKSUM_FAILURE": {
        const details = mrz.checksum_details || {};
        const bad = Object.keys(FIELD_NAMES).filter((k) => details[k] && details[k].valid === false).map((k) => FIELD_NAMES[k]);
        if (bad.length) {
          return `The ${joinWords(bad)} printed on the document ${bad.length > 1 ? "do" : "does"} not match the document's machine-readable security code. This means the ${bad.length > 1 ? "fields were" : "field was"} most likely altered.`;
        }
        return "The machine-readable security code fails its check digits, which means the printed details were most likely altered.";
      }
      case "ELA_TAMPERING": {
        const n = (ela.suspicious_regions || []).length || 1;
        return `Part of the document image was digitally edited: ${n === 1 ? "one area was" : `${n} areas were`} saved differently from the rest of the page (outlined in the forensics heatmap).`;
      }
      case "ELA_MINOR_ANOMALY":
        return "A small part of the image compresses slightly differently from the rest. This is often harmless.";
      case "OCR_FAILURE":
        return "The document text could not be read. Use a sharp, well-lit photo of the whole data page.";
      case "NO_MRZ":
        return "No machine-readable zone was found, so the printed details could not be cross-checked.";
      case "NO_DOC_NUMBER":
        return "No document number could be found on the image.";
      case "ID_NUMBER_NOT_READ":
        return "The printed ID number could not be read clearly, so it was not checked against the watchlist. The other checks still ran.";
      case "EXPIRED_ID":
        return `The card's validity date (${fmtDate(doc.expiry_date)}) has passed. It may be genuine but needs renewal, so a person should check it.`;
      case "EXPIRED_DOCUMENT":
        return `The document expired on ${fmtDate(doc.expiry_date)}, so it is no longer valid.`;
      case "EXPIRING_SOON":
        return `The document expires soon, on ${fmtDate(doc.expiry_date)}.`;
      case "DATE_ANOMALY":
        return "The document contains an impossible date.";
      case "WATCHLIST_HIT": {
        const rec = (layers.watchlist && layers.watchlist.record) || {};
        return `Document number ${rec.doc_number || doc.doc_number || ""} is on the security watchlist: ${watchlistReason(rec)}.`;
      }
      case "BIOMETRIC_MISMATCH":
        return `The live face does not match the photo on the document (${pct(bio.similarity)}% match, ${need}% needed).`;
      case "BIOMETRIC_INCONCLUSIVE":
        return `The face match is not strong enough to confirm automatically (${pct(bio.similarity)}% match, ${need}% needed).`;
      case "DOC_FACE_FALLBACK":
        return "No face could be detected automatically in the document photo.";
      case "SELFIE_FACE_FALLBACK":
        return "No face was clearly detected in the live photo. Face the camera in good light.";
      case "MULTIPLE_IDENTITIES": {
        const nums = ((layers.multiple_identity && layers.multiple_identity.matches) || []).map((m) => m.doc_number).filter(Boolean);
        const list = nums.length ? ` (${joinWords(nums.slice(0, 3))})` : "";
        return `This face was already verified under ${nums.length > 1 ? "other document numbers" : "a different document number"}${list}. One person should not hold two identities.`;
      }
      case "EXIF_EDITING_SOFTWARE": {
        const meta = layers.metadata || {};
        return `The image file's metadata shows it was saved by editing software (${meta.software || (meta.editing_software || []).join(", ")}), not straight from a scanner or camera.`;
      }
      case "EXIF_MODIFIED":
        return "The image file was modified after it was captured, according to its metadata.";
      case "LICENCE_NUMBER_MISMATCH":
        return "The driving licence number does not match the printed name and date of birth, or its check digit is wrong. This means the licence details were most likely altered.";
      case "VISA_NOT_YET_VALID":
        return `The visa is not valid for entry until ${fmtDate(((data.document || {}).visa || {}).valid_from)}.`;
      case "LIVENESS_WARNING":
        return "Liveness / spoof warning: the webcam saw no natural movement, so a printed photo or a phone screen may have been shown instead of a live person.";
      case "LOW_IMAGE_QUALITY":
        return flag.detail || "The photo is too blurry or dark for reliable verification. Please retake or upload a clearer, well-lit photo.";
      case "MRZ_UNREADABLE":
      case "MRZ_MISSING":
      case "PRINTED_DATE_MISMATCH":
      case "GHOST_PORTRAIT_MISMATCH":
      case "GHOST_PORTRAIT_DOUBT":
      case "PHOTO_NOISE_MISMATCH":
      case "PASTED_PATCH":
        return flag.detail;
      case "BIOMETRIC_ERROR":
        return "The face comparison could not be completed.";
      default:
        return flag.title ? `${titleCase(flag.title)}.` : "A check did not pass.";
    }
  }

  function buildReasons(data) {
    const flags = Array.isArray(data.flags) ? data.flags : [];
    const layers = data.layers || {};
    const mrz = layers.mrz || {};
    const bio = layers.biometric || {};
    const ela = layers.ela || {};
    const watch = layers.watchlist || {};
    const doc = data.document || {};

    const items = [];
    for (const f of flags) {
      if (f.severity === "INFO") continue;
      const kind = f.severity === "CRITICAL" || f.severity === "HIGH" ? "fail" : "warn";
      items.push({ kind, text: reasonForFlag(f, data) });
    }

    if (data.quality_gate) return items.slice(0, 3);
    const passes = [];
    if (bio.status === "MATCH") {
      passes.push(`The live face matches the photo on the document (${pct(bio.similarity)}% match).`);
    }
    if (mrz.mrz_found && mrz.checksum_valid && !doc.is_expired) {
      passes.push(doc.expiry_date
        ? `Every check digit in the machine-readable zone is valid, and the document is in date until ${fmtDate(doc.expiry_date)}.`
        : "Every check digit in the machine-readable zone is valid.");
    } else if (doc.document_type === "DRIVING_LICENCE" && mrz.checksum_valid && !doc.is_expired) {
      passes.push(`The licence number matches the printed name and date of birth, its check digit is valid, and the licence is in date until ${fmtDate(doc.expiry_date)}.`);
    } else if (!mrz.mrz_found && (mrz.fields_found || []).length) {
      const names = { full_name: "name", surname: "name", dob: "date of birth", doc_number: "ID number", expiry_date: "valid-thru date" };
      const got = Array.from(new Set((mrz.fields_found || []).map((f) => names[f]).filter(Boolean)));
      passes.push(`The printed ${joinWords(got)} ${got.length > 1 ? "were" : "was"} read from the card${doc.expiry_date && !doc.is_expired ? `, which is valid until ${fmtDate(doc.expiry_date)}` : ""}. No machine-readable zone is needed for this type of ID.`);
    }
    const pasted = ["GHOST_PORTRAIT_MISMATCH", "GHOST_PORTRAIT_DOUBT", "PHOTO_NOISE_MISMATCH", "PASTED_PATCH", "PRINTED_DATE_MISMATCH"];
    const clean = !ela.tampered && !ela.error && !flags.some((f) => pasted.includes(f.code));
    const unlisted = !watch.hit && Boolean(doc.doc_number);
    if (clean && unlisted) passes.push("No signs of digital editing were found, and the document number is not on the watchlist.");
    else if (clean) passes.push("No signs of digital editing were found in the document image.");
    else if (unlisted) passes.push("The document number is not on the watchlist.");

    const out = items.slice(0, 4);
    for (const p of passes) {
      if (out.length >= 4) break;
      out.push({ kind: "pass", text: p });
    }
    return out;
  }

  // ------------------------------------------------------------------ result rendering
  function renderResult(data) {
    const kind = verdictKind(data.verdict_code || data.verdict);
    const v = VERDICTS[kind];

    const tier = verdictTier(data, kind);
    const verdictBox = $("verdict");
    verdictBox.className = `verdict is-${tier.cls}`;
    $("verdict-tier").textContent = tier.name;
    const hasScore = data.trust_score !== null && data.trust_score !== undefined;
    const score = hasScore ? Math.max(0, Math.min(100, Number(data.trust_score) || 0)) : 0;
    countTo($("verdict-score"), hasScore ? score : null);
    const meter = $("verdict-meter");
    meter.style.width = "0%";
    requestAnimationFrame(() => requestAnimationFrame(() => { meter.style.width = `${score}%`; }));
    const lowQuality = Boolean(data.quality_gate);
    $("verdict-label").textContent = lowQuality ? "CHECK AGAIN — LOW IMAGE QUALITY" : v.label;
    $("verdict-summary").textContent = lowQuality
      ? "The photo is too blurry or badly lit for a reliable check. No authenticity decision was made."
      : v.summary;
    state.lastScanId = data.scan_id || null;
    hide($("report-error"));

    const secs = Number(data.processing_time_ms) / 1000;
    $("verdict-meta").replaceChildren(
      "Checked in ", el("span", { class: "num", text: `${Number.isFinite(secs) ? secs.toFixed(2) : "—"} s` }),
      " · Mode ", el("strong", { text: data.doc_mode === "general" ? "General Photo ID" : "Passport (MRZ Check)" }),
      " · Reference ", el("span", { class: "num", text: data.scan_id || "—" }));

    const list = $("reasons");
    list.replaceChildren(...buildReasons(data).map((r) =>
      el("li", null, icon(r.kind, `reason-icon is-${r.kind}`), el("span", { text: r.text }))));

    $("proof").replaceChildren(...buildProof(data));
    $("identity").replaceChildren(buildIdentity(data));
    const priv = $("privacy-note");
    if (data.privacy_mode) show(priv, "Privacy Shield was on: both images were processed in memory only, nothing personal was saved, and the ID number is masked.");
    else hide(priv);

    const tech = $("tech");
    tech.open = false;
    tech.ontoggle = () => {
      if (!tech.open) return;
      requestAnimationFrame(() => tech.querySelectorAll(".meter-fill[data-width]").forEach((m) => { m.style.width = m.dataset.width; }));
    };
    $("tech-body").replaceChildren(...buildTechnical(data));

    workspace.hidden = true;
    resultView.hidden = false;
    window.scrollTo(0, 0);
    $("verdict-label").focus({ preventScroll: true });
  }

  // ------------------------------------------------------------------ side-by-side visual proof
  function proofImg(src, alt, cls) {
    const safe = safeImageSrc(src);
    return safe ? el("img", { class: cls || "", src: safe, alt })
                : el("div", { class: `proof-empty ${cls || ""}`, text: "Not available" });
  }

  function simBar(value, need, cls) {
    const fill = el("div", { class: `gauge-fill is-${cls}` });
    fill.style.width = "0%";
    requestAnimationFrame(() => requestAnimationFrame(() => { fill.style.width = `${Math.max(0, Math.min(100, value))}%`; }));
    const mark = el("div", { class: "gauge-mark", title: `${need}% needed` });
    mark.style.left = `${Math.max(0, Math.min(100, need))}%`;
    return el("div", { class: "gauge-track" }, fill, mark);
  }

  function livenessLine(live) {
    if (!live || live.status === "NOT_PERFORMED") return el("span", { class: "hint", text: "Liveness: not performed (uploaded photo, use the webcam for a 2-frame motion check)" });
    if (live.status === "PASS") return el("span", null, "Liveness: ", statusText("2-frame motion PASSED", "real"), el("span", { class: "hint", text: ` · ${live.motion_percent}% of the face moved` }));
    if (live.status === "FAIL") return el("span", null, "Liveness: ", statusText("No natural motion (possible photo or screen)", "fake"));
    return el("span", null, "Liveness: ", statusText("Invalid data", "review"));
  }

  function buildProof(data) {
    const proof = data.proof || {};
    const layers = data.layers || {};
    const bio = layers.biometric || {};
    const ela = layers.ela || {};
    const media = data.media || {};
    const out = [];
    if (!data.quality_gate) {
      const sim = pct(bio.similarity);
      const need = pct(bio.threshold || 0.5);
      const ft = faceTier(bio);
      out.push(el("section", { class: "proof-panel" },
        el("h3", { class: "proof-title", text: "Biometric Comparison" }),
        el("div", { class: "proof-pair proof-faces" },
          el("figure", null, proofImg(proof.document_face, "Portrait cropped from the ID", "proof-face"), el("figcaption", { text: "ID portrait" })),
          el("figure", null, proofImg(proof.selfie_face || media.selfie_url, "Live capture or selfie", "proof-face"), el("figcaption", { text: "Live capture" }))),
        el("div", { class: "sim-row" },
          el("div", { class: "gauge-row" }, el("span", { text: "Face similarity (cosine)" }),
            el("span", { class: `sim-badge is-${ft.cls}` }, el("b", { class: "mono", text: `${sim}%` }), ` ${ft.name}`)),
          simBar(sim, need, ft.cls),
          el("p", { class: "hint", text: `${need}% needed to pass` })),
        el("p", { class: "proof-score" }, livenessLine(layers.liveness))));
    }
    const regions = (ela.suspicious_regions || []).length;
    out.push(el("section", { class: "proof-panel" },
      el("h3", { class: "proof-title", text: "Pixel Tamper Forensics" }),
      el("div", { class: "proof-pair" },
        el("figure", null, proofImg(proof.document || media.aligned_url || media.document_url, "Uploaded document", "proof-doc"), el("figcaption", { text: "Uploaded document" })),
        el("figure", null, proofImg(proof.ela || media.ela_heatmap_url, "Error level analysis heatmap", "proof-doc"), el("figcaption", { text: "ELA heatmap" }))),
      el("p", { class: "proof-score" }, data.quality_gate
        ? el("span", { class: "hint", text: "Forensics were skipped because the photo quality was too low." })
        : ela.tampered
          ? el("span", null, statusText(`${regions} edited ${regions === 1 ? "region" : "regions"} outlined`, "fake"), el("span", { class: "hint", text: " · localized compression anomalies" }))
          : el("span", null, statusText("Uniform baseline", "real"), el("span", { class: "hint", text: " · no localized compression anomalies" }))),
      el("p", { class: "proof-explain", text: "The image is re-saved as JPEG and compared with the upload. Untouched areas change evenly; pasted or retouched areas change differently and appear bright in the heatmap." })));
    return out;
  }

  // ------------------------------------------------------------------ extracted identity fields
  // ID numbers arrive already masked from the server when Privacy Shield is on.
  function buildIdentity(data) {
    const layers = data.layers || {};
    const mrz = layers.mrz || {};
    const doc = data.document || {};
    if (data.quality_gate) return el("p", { class: "hint", text: "Not read: the photo quality was too low for reliable text extraction." });
    let checkDigits;
    if (doc.document_type === "DRIVING_LICENCE") {
      checkDigits = mrz.checksum_valid === true ? statusText("Licence number valid", "real")
        : mrz.checksum_valid === false ? statusText("Licence number mismatch", "fake")
        : statusText("Licence number not verified", "review");
    } else if (!mrz.mrz_found && data.doc_mode === "general") checkDigits = statusText("Not applicable (general photo ID)", "real");
    else if (!mrz.mrz_found) checkDigits = statusText("No machine-readable zone found (scored as general photo ID)", "review");
    else if (mrz.mrz_unreadable) checkDigits = statusText("Not readable, retake the photo", "review");
    else if (mrz.checksum_valid) checkDigits = statusText("All valid", "real");
    else checkDigits = statusText("Mismatch", "fake");

    return kvList([
      ["Full name", doc.full_name ? titleCase(doc.full_name) : "Not read"],
      [data.doc_mode === "general" ? "ID number" : "Document number", el("span", null,
        el("span", { class: "mono", text: doc.doc_number || "Not read" }),
        data.privacy_mode && doc.doc_number ? el("span", { class: "mask-tag", text: "Masked" }) : null)],
      ["Document type", DOC_TYPE_LABELS[doc.document_type] || "—"],
      ["Scan mode", `${data.doc_mode === "general" ? "General Photo ID" : "Passport (MRZ Check)"} · Privacy Shield ${data.privacy_mode ? "ON" : "OFF"}`],
      ["Gender", doc.gender ? `${doc.gender}${doc.sex ? ` (${doc.sex})` : ""}` : "Not read"],
      ["Nationality", doc.nationality || "—"],
      ["Date of birth", fmtDate(doc.dob)],
      ["Expiry date", doc.is_expired
        ? el("span", null, `${fmtDate(doc.expiry_date)} `, statusText("(expired)", "fake"))
        : fmtDate(doc.expiry_date)],
      [doc.document_type === "DRIVING_LICENCE" ? "Licence number check" : "MRZ check digits", checkDigits],
      ["Auto-alignment", alignValue(layers.alignment)],
    ]);
  }

  function kvList(rows) {
    const dl = el("dl", { class: "kv" });
    for (const [k, v] of rows) {
      dl.append(el("dt", { text: k }), v instanceof Node ? el("dd", null, v) : el("dd", { text: v }));
    }
    return dl;
  }

  function statusText(text, kind) {
    return el("span", { class: `status-text is-${kind}`, text });
  }

  function techSection(title, ...children) {
    return el("section", { class: "tech-section" }, el("h3", { text: title }), ...children);
  }

  function figure(url, caption, alt) {
    const safe = safeImageSrc(url);
    const frame = el("div", { class: "frame" },
      safe ? el("img", { src: safe, alt, loading: "lazy" }) : el("span", { class: "frame-empty", text: "Not available" }));
    return el("figure", null, frame, el("figcaption", { text: caption }));
  }

  function livenessValue(live) {
    if (!live || live.status === "NOT_PERFORMED") return "Not performed (uploaded photo)";
    if (live.status === "PASS") return el("span", null, statusText("Passed", "real"), ` · ${live.motion_percent}% of the face area moved in 1.2 s (${live.threshold_percent}% needed)`);
    if (live.status === "FAIL") return el("span", null, statusText("Spoof warning", "fake"), ` · ${live.motion_percent}% of the face area moved (${live.threshold_percent}% needed)`);
    return statusText("Invalid liveness data", "review");
  }

  function alignValue(al) {
    if (!al) return "—";
    if (al.applied) return el("span", null, statusText("Cropped and straightened", "real"), ` · document covered ${Math.round((al.coverage || 0) * 100)}% of the photo, tilt ${al.skew_degrees}°`);
    return al.reason ? al.reason.charAt(0).toUpperCase() + al.reason.slice(1) : "Not needed";
  }

  function metaValue(meta) {
    if (!meta || !meta.status) return "Not checked";
    const kind = meta.status === "CONSISTENT" ? "real" : meta.status === "NO METADATA" || meta.status === "UNREADABLE" ? "review" : "fake";
    const bits = [];
    if (meta.software) bits.push(`software: ${meta.software}`);
    if (meta.make || meta.model) bits.push([meta.make, meta.model].filter(Boolean).join(" "));
    if (meta.created) bits.push(`captured ${meta.created}`);
    if (meta.modified && meta.modified !== meta.created) bits.push(`modified ${meta.modified}`);
    return el("span", null, statusText(titleCase(meta.status), kind), bits.length ? ` · ${bits.join(" · ")}` : "");
  }

  function buildTechnical(data) {
    const layers = data.layers || {};
    const mrz = layers.mrz || {};
    const ela = layers.ela || {};
    const bio = layers.biometric || {};
    const watch = layers.watchlist || {};
    const multi = layers.multiple_identity || {};
    const doc = data.document || {};
    const media = data.media || {};
    const sections = [];

    // Image quality pre-check
    const quality = layers.quality || {};
    const qRow = (q) => {
      if (!q || q.ok === undefined) return "Not checked";
      const state = q.ok ? statusText("OK", "real") : statusText((q.problems || []).join(", ") || "Failed", "review");
      return el("span", null, state,
        ` · sharpness ${Number(q.sharpness || 0).toFixed(0)} (min ${Number(q.sharpness_min || 0).toFixed(0)}, ${q.sharpness_region || "image"})` +
        ` · brightness ${Number(q.brightness || 0).toFixed(0)} (45–235)`);
    };
    const qualitySection = techSection("Image quality check",
      kvList([["Document photo", qRow(quality.document)], ["Face photo", qRow(quality.selfie)]]),
      el("p", { class: "tech-note", text: "Sharpness is the variance of the Laplacian (edge strength), measured on the page or on the detected face. Brightness is the mean grey level." }));
    if (data.quality_gate) {
      sections.push(qualitySection);
      sections.push(el("div", { class: "figures", style: "margin-top:16px" },
        figure(media.document_url || (data.proof || {}).document, "Document photo", "Uploaded document"),
        figure(media.selfie_url || (data.proof || {}).selfie_face, "Face photo", "Uploaded face photo")));
      return sections;
    }

    // 0. Live engine transparency: the raw figures the verdict came from
    const eng = data.engine || {};
    const line = el("pre", { class: "engine-line", "aria-label": "Live engine transparency" });
    const addPart = (text) => {
      const m = /^(.*?:\s*)(.*)$/.exec(text || "");
      if (line.childNodes.length) line.append(document.createTextNode("\n"));
      if (!m) { line.append(document.createTextNode(text || "")); return; }
      const val = m[2];
      const cls = /\bFAIL\b|NOT FOUND/.test(val) ? "is-fail" : /\bPASS\b/.test(val) ? "is-pass" : "";
      line.append(el("span", { class: "is-key", text: m[1] }), el("span", { class: cls, text: val }));
    };
    if (eng.mrz) addPart(eng.mrz.summary);
    if (eng.ela) addPart(`${eng.ela.summary} (largest edited cluster: ${Number(eng.ela.largest_cluster_blocks || 0)} blocks)`);
    if (eng.metadata) addPart(eng.metadata.summary.replace(/: CONSISTENT/, ": PASS (CONSISTENT)").replace(/: EDITING SOFTWARE DETECTED/, ": FAIL (EDITING SOFTWARE)").replace(/: MODIFIED AFTER CAPTURE/, ": FAIL (MODIFIED AFTER CAPTURE)"));
    if (eng.biometric) addPart(`${eng.biometric.summary} (threshold ${Number(eng.biometric.threshold || 0).toFixed(2)}, ${eng.biometric.engine || "—"})`);
    if (eng.watchlist) addPart(eng.watchlist.summary);
    if (line.childNodes.length) {
      sections.push(techSection("Live engine transparency", line,
        el("p", { class: "tech-note", text: "Computed live for this upload: ICAO 9303 check digits, 32×32 JPEG error energy vs the page median, face-embedding cosine similarity, and SQLite watchlist and identity queries." })));
    }

    // 1. Check-digit detail (the identity fields themselves are in the result body)
    const extracted = [];
    const details = mrz.checksum_details || {};
    const checkNames = { ...FIELD_NAMES, composite: "overall", licence_check_digit: "licence check digit",
      licence_holder_encoding: "name and birth date encoded in the licence number" };
    const checks = Object.keys(checkNames).filter((k) => details[k]);
    if (checks.length) {
      extracted.push(el("ul", { class: "check-list", style: "margin-top:12px" },
        checks.map((k) => el("li", { class: details[k].valid ? "is-pass" : "is-fail",
          text: `${checkNames[k][0].toUpperCase()}${checkNames[k].slice(1)}: ${details[k].valid ? "valid" : `expected ${details[k].expected}, found ${details[k].found}`}` }))));
    }
    if (Array.isArray(mrz.mrz_lines) && mrz.mrz_lines.length) {
      extracted.push(el("pre", { class: "mrz-block", text: mrz.mrz_lines.join("\n") }));
    }
    const lic = doc.licence;
    if (lic) {
      extracted.push(el("h3", { class: "sub-h3", text: "Licence details" }), kvList([
        ["Categories", lic.categories || "Not read"],
        ["Issue date", fmtDate(lic.issue_date)],
      ]));
    }
    const visa = doc.visa;
    if (visa && !visa.error) {
      const entryKind = visa.entry_status === "VALID FOR ENTRY" ? "real" : visa.entry_status === "UNKNOWN" ? "review" : "fake";
      extracted.push(el("h3", { class: "sub-h3", text: "Visa details" }), kvList([
        ["Visa number", el("span", { class: "mono", text: visa.visa_number || "Not read" })],
        ["Visa type", visa.visa_type ? `${visa.visa_type}${visa.visa_type_label ? ` · ${visa.visa_type_label}` : ""}` : "Not read"],
        ["Entries", visa.entries || "Not read"],
        ["Duration of stay", visa.stay_duration_days ? `${visa.stay_duration_days} days` : "Not read"],
        ["Valid", `${fmtDate(visa.valid_from)} to ${fmtDate(visa.valid_until)}`],
        ["Entry validation", el("span", null, statusText(titleCase(visa.entry_status || "Unknown"), entryKind),
          visa.days_remaining !== null && visa.days_remaining !== undefined ? ` · ${visa.days_remaining} days left` : "",
          visa.printed_until_matches_mrz === false ? " · printed end date differs from the MRZ" : "")],
      ]));
    }
    if (extracted.length) sections.push(techSection("Document reading detail", ...extracted));

    // 2. Image forensics
    const regions = (ela.suspicious_regions || []).length;
    const elaStatus = ela.error
      ? statusText("Not available", "review")
      : ela.tampered
        ? statusText(`Edited ${regions === 1 ? "region" : "regions"} detected (${regions})`, "fake")
        : statusText("No edited regions detected", "real");
    sections.push(techSection("Image forensics (error level analysis)",
      el("div", { class: "figures" },
        figure(media.document_url || (data.proof || {}).document, "Original document", "Uploaded document"),
        figure(ela.heatmap_url || media.ela_heatmap_url || (data.proof || {}).ela, "Error level heatmap", "Error level analysis heatmap"),
        media.aligned_url ? figure(media.aligned_url, "Straightened copy used for OCR and face match", "Auto-aligned document") : null),
      kvList([
        ["Result", elaStatus],
        ["Anomalous area", `${Number(ela.anomaly_percent || 0).toFixed(2)}% of textured blocks`],
        ["Image integrity", `${Math.round(Number(ela.integrity_score || 0))}/100`],
        ["Metadata (EXIF)", metaValue(layers.metadata)],
      ]),
      el("p", { class: "tech-note", text: "The page is re-saved as a JPEG and compared with the upload. Areas pasted in from another image re-compress differently and light up as boxed hot spots." }),
    ));

    // 3. Face match
    const sim = pct(bio.similarity);
    const need = pct(bio.threshold || 0.5);
    const faceKind = bio.status === "MATCH" ? "real" : bio.status === "INCONCLUSIVE" ? "review" : "fake";
    const faceLabel = { MATCH: "Match", INCONCLUSIVE: "Inconclusive", MISMATCH: "No match", ERROR: "Error" }[bio.status] || "Unknown";
    const selfie = safeImageSrc(media.selfie_url) || safeImageSrc((data.proof || {}).selfie_face);
    const meter = el("div", { class: "meter", role: "img", "aria-label": `${sim}% match, ${need}% needed` },
      el("div", { class: `meter-fill is-${faceKind}`, style: "width:0", "data-width": `${Math.max(0, Math.min(100, sim))}%` }),
      el("div", { class: "meter-mark", style: `left:calc(${need}% - 1px)` }));
    const df = bio.document_face || {};
    const sf = bio.selfie_face || {};
    sections.push(techSection("Face match",
      el("div", { class: "match" },
        selfie ? el("img", { class: "match-photo", src: selfie, alt: "Live photo used for the match", loading: "lazy" })
               : el("div", { class: "match-photo" }),
        el("div", null,
          el("div", { class: "match-figure" }, `${sim}% `, statusText(faceLabel, faceKind)),
          meter,
          el("p", { class: "hint", text: `${need}% or more is needed to pass automatically. The black mark shows the threshold.` }))),
      el("div", { style: "margin-top:14px" }, kvList([
        ["Document portrait", df.detected ? `Face detected${df.eye_aligned ? ", eyes aligned" : ""}` : "Not detected (fallback crop used)"],
        ["Live photo", sf.detected ? `Face detected${sf.eye_aligned ? ", eyes aligned" : ""}` : "Not detected (fallback crop used)"],
        ["Liveness", livenessValue(layers.liveness)],
        ["Method", bio.engine === "sface"
          ? "YuNet face detector + SFace 128-D face embedding (OpenCV DNN), cosine similarity"
          : "Haar cascade face detection + LBP texture and structure descriptor, cosine similarity"],
      ])),
    ));

    sections.push(qualitySection);

    // 4. Database checks
    const rec = watch.record || {};
    const watchValue = watch.hit
      ? el("span", null, statusText("Listed", "fake"), ` · ${watchlistReason(rec)}${rec.alert_level ? ` · ${rec.alert_level} alert` : ""}${rec.flagged_date ? ` · since ${fmtDate(rec.flagged_date)}` : ""}`)
      : doc.doc_number ? statusText("Not listed", "real") : statusText("Not checked (no document number)", "review");
    const matches = multi.matches || [];
    const multiValue = multi.hit
      ? el("span", null, statusText("Same face seen with another document", "fake"),
          ` · ${matches.map((m) => `${m.doc_number} (${pct(m.similarity)}%)`).join(", ")}`)
      : statusText("No other document numbers for this face", "real");
    sections.push(techSection("Database checks", kvList([
      ["Watchlist", watchValue],
      ["Duplicate identity", multiValue],
    ])));

    // 5. All findings
    const flags = Array.isArray(data.flags) ? data.flags : [];
    const findings = flags.length
      ? el("div", { class: "table-wrap" }, el("table", { class: "table" },
          el("thead", null, el("tr", null, el("th", { text: "Check" }), el("th", { text: "Severity" }), el("th", { text: "Detail" }))),
          el("tbody", null, flags.map((f) => el("tr", null,
            el("td", { class: "nowrap mono", text: f.code || "" }),
            el("td", { class: `nowrap sev-${String(f.severity || "").toLowerCase()}`, text: f.severity || "" }),
            el("td", { text: f.detail || f.title || "" }))))))
      : el("p", { class: "hint", text: "No findings. Every check passed." });
    const t = data.timings || {};
    const timing = [["Decode", t.decode_ms], ["Quality", t.quality_ms], ["Forensics", t.ela_ms], ["OCR", t.ocr_ms !== undefined ? t.ocr_ms : t.mrz_ms], ["Face", t.biometric_ms], ["Database", t.database_ms]]
      .filter(([, ms]) => ms !== undefined).map(([k, ms]) => `${k} ${Math.round(ms)} ms`).join(" · ");
    sections.push(techSection("All findings", findings,
      el("p", { class: "tech-note", text: timing ? `Timing: ${timing}.` : "" }),
      el("p", { class: "tech-note", text: data.disclaimer || "" })));

    return sections;
  }

  // ------------------------------------------------------------------ PDF report (on demand only)
  const reportBtn = $("report-btn");
  reportBtn.addEventListener("click", async () => {
    const id = state.lastScanId;
    const errNode = $("report-error");
    hide(errNode);
    if (!id || reportBtn.getAttribute("aria-busy") === "true") return;
    reportBtn.setAttribute("aria-busy", "true");
    const label = reportBtn.textContent;
    reportBtn.textContent = "Preparing PDF…";
    try {
      const res = await fetch(`/api/report/${encodeURIComponent(id)}`, { cache: "no-store" });
      if (!res.ok) {
        let msg = "The report could not be created. Try again.";
        try { const j = await res.json(); if (j && j.detail) msg = j.detail; } catch (_) { /* not JSON */ }
        throw new Error(msg);
      }
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const a = el("a", { href: url, download: `VeriBorder_Report_${id}.pdf` });
      document.body.append(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 10000);
    } catch (e) {
      show(errNode, e.message || "The report could not be created. Try again.");
    } finally {
      reportBtn.textContent = label;
      reportBtn.removeAttribute("aria-busy");
    }
  });

  // ------------------------------------------------------------------ reset
  $("reset-btn").addEventListener("click", () => {
    resultView.hidden = true;
    workspace.hidden = false;
    clearDocument();
    clearFace();
    hide(verifyError);
    sampleStatus.textContent = "";
    $("tech-body").replaceChildren();
    $("proof").replaceChildren();
    window.scrollTo(0, 0);
    docDrop.focus({ preventScroll: true });
  });

  // ------------------------------------------------------------------ modals
  function openDialog(dialog) {
    if (typeof dialog.showModal === "function") dialog.showModal();
    else dialog.setAttribute("open", "");
    if (dialog.id === "watchlist-dialog") loadWatchlist();
    if (dialog.id === "history-dialog") loadHistory();
  }

  function closeDialog(dialog) {
    if (typeof dialog.close === "function") dialog.close();
    else dialog.removeAttribute("open");
  }

  document.querySelectorAll("[data-open]").forEach((btn) => {
    btn.addEventListener("click", () => openDialog($(btn.dataset.open)));
  });
  document.querySelectorAll("dialog.modal").forEach((dialog) => {
    dialog.querySelectorAll("[data-close]").forEach((b) => b.addEventListener("click", () => closeDialog(dialog)));
    dialog.addEventListener("click", (e) => { if (e.target === dialog) closeDialog(dialog); });  // backdrop
  });

  function loadingNote(text) { return el("p", { class: "empty", text }); }

  function table(headers, rows) {
    return el("div", { class: "table-wrap" }, el("table", { class: "table" },
      el("thead", null, el("tr", null, headers.map((h) => el("th", { text: h })))),
      el("tbody", null, rows)));
  }

  // Watchlist editing (officer actions). Removal uses a two-step confirm, never a browser dialog.
  const wlForm = $("watchlist-form");
  const wlError = $("wl-error");
  const wlStatus = $("wl-status");
  async function apiError(res, fallback) {
    try { const j = await res.json(); if (j && j.detail) return typeof j.detail === "string" ? j.detail : fallback; } catch (_) { /* not JSON */ }
    return fallback;
  }
  wlForm.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    hide(wlError);
    const doc = $("wl-doc").value.toUpperCase().replace(/[\s<]/g, "");
    const reason = $("wl-reason").value.trim();
    if (!/^[A-Z0-9]{5,15}$/.test(doc)) { show(wlError, "Enter a document number of 5 to 15 letters or digits."); $("wl-doc").focus(); return; }
    if (reason.length < 3) { show(wlError, "Enter a reason (at least 3 characters)."); $("wl-reason").focus(); return; }
    const btn = $("wl-add");
    btn.disabled = true;
    try {
      const res = await fetch("/api/watchlist", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ doc_number: doc, reason, alert_level: $("wl-level").value }) });
      if (!res.ok) throw new Error(await apiError(res, "The entry could not be added."));
      wlForm.reset();
      wlStatus.textContent = `${doc} added. Any verification of this number now fails.`;
      await loadWatchlist();
    } catch (e) {
      show(wlError, e.message || "The entry could not be added.");
    } finally {
      btn.disabled = false;
    }
  });
  $("watchlist-body").addEventListener("click", async (ev) => {
    const btn = ev.target.closest(".wl-remove");
    if (!btn) return;
    const doc = btn.getAttribute("data-doc");
    if (btn.dataset.armed !== "1") {
      btn.dataset.armed = "1";
      btn.textContent = "Confirm remove";
      btn.classList.add("is-danger");
      setTimeout(() => { if (btn.isConnected) { btn.dataset.armed = ""; btn.textContent = "Remove"; btn.classList.remove("is-danger"); } }, 4000);
      return;
    }
    hide(wlError);
    btn.disabled = true;
    try {
      const res = await fetch(`/api/watchlist/${encodeURIComponent(doc)}`, { method: "DELETE" });
      if (!res.ok) throw new Error(await apiError(res, "The entry could not be removed."));
      wlStatus.textContent = `${doc} removed from the watchlist.`;
      await loadWatchlist();
    } catch (e) {
      show(wlError, e.message || "The entry could not be removed.");
      btn.disabled = false;
    }
  });

  async function loadWatchlist() {
    const body = $("watchlist-body");
    body.replaceChildren(loadingNote("Loading…"));
    try {
      const res = await fetch("/api/blacklist", { cache: "no-store" });
      if (!res.ok) throw new Error();
      const data = await res.json();
      const entries = data.entries || [];
      if (!entries.length) { body.replaceChildren(loadingNote("The watchlist is empty.")); return; }
      body.replaceChildren(table(["Document", "Name", "Nationality", "Reason", "Level", "Since", ""],
        entries.map((e) => {
          const level = String(e.alert_level || "").toUpperCase();
          const levelKind = level === "RED" ? "fake" : level === "ORANGE" || level === "AMBER" || level === "YELLOW" ? "review" : "muted";
          return el("tr", null,
            el("td", { class: "nowrap mono", text: e.doc_number || "" }),
            el("td", { text: titleCase(e.holder_name) }),
            el("td", { class: "nowrap", text: e.nationality || "" }),
            el("td", { text: watchlistReason(e) }),
            el("td", null, el("span", { class: `tag is-${levelKind}`, text: level || "—" })),
            el("td", { class: "nowrap", text: fmtDate(e.flagged_date) }),
            el("td", { class: "nowrap" }, el("button", { type: "button", class: "textbtn wl-remove",
              "data-doc": e.doc_number || "", "aria-label": `Remove ${e.doc_number || ""} from the watchlist`, text: "Remove" })));
        })));
    } catch (_) {
      body.replaceChildren(loadingNote("The watchlist could not be loaded. Try again."));
    }
  }

  async function loadHistory() {
    const body = $("history-body");
    const summary = $("history-summary");
    body.replaceChildren(loadingNote("Loading…"));
    try {
      const res = await fetch("/api/logs?limit=50", { cache: "no-store" });
      if (!res.ok) throw new Error();
      const data = await res.json();
      const m = data.metrics || {};
      const total = Number(m.total_scanned) || 0;
      summary.textContent = total
        ? `${total} verification${total === 1 ? "" : "s"} on this server: ${m.cleared || 0} real, ${m.rejected || 0} fake, ${m.flagged || 0} check again.`
        : "Recent verifications on this server.";
      const scans = data.scans || [];
      if (!scans.length) { body.replaceChildren(loadingNote("No verifications yet.")); return; }
      body.replaceChildren(table(["Time", "Name", "Document", "Result", "Score"],
        scans.map((s) => {
          const kind = verdictKind(s.verdict);
          return el("tr", null,
            el("td", { class: "nowrap", text: fmtDateTime(s.timestamp) }),
            el("td", { text: s.holder_name ? titleCase(s.holder_name) : (s.doc_number ? "Not read" : "Not stored (Privacy Shield or unread)") }),
            el("td", { class: "nowrap mono", text: s.doc_number || "—" }),
            el("td", null, el("span", { class: `tag is-${kind}`, text: VERDICTS[kind].short })),
            el("td", { class: "nowrap", text: s.trust_score === null || s.trust_score === undefined ? "—" : `${Number(s.trust_score) || 0}/100` }));
        })));
    } catch (_) {
      body.replaceChildren(loadingNote("History could not be loaded. Try again."));
    }
  }

  // Two-step confirm instead of a browser dialog
  const clearBtn = $("history-clear");
  let clearArmed = null;
  clearBtn.addEventListener("click", async () => {
    if (!clearArmed) {
      clearBtn.textContent = "Click again to clear";
      clearBtn.classList.add("is-danger");
      clearArmed = setTimeout(() => {
        clearArmed = null;
        clearBtn.textContent = "Clear history";
        clearBtn.classList.remove("is-danger");
      }, 4000);
      return;
    }
    clearTimeout(clearArmed);
    clearArmed = null;
    clearBtn.textContent = "Clear history";
    clearBtn.classList.remove("is-danger");
    try {
      await fetch("/api/logs", { method: "DELETE" });
    } finally {
      loadHistory();
    }
  });

  // ------------------------------------------------------------------ motion
  const reduceMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  // Trust score count-up (tabular numbers, ~700 ms ease-out)
  function countTo(node, target) {
    if (target === null) { node.textContent = "—"; return; }
    if (reduceMotion) { node.textContent = String(target); return; }
    const t0 = performance.now();
    const dur = 700;
    const step = (t) => {
      const k = Math.min(1, (t - t0) / dur);
      node.textContent = String(Math.round(target * (1 - Math.pow(1 - k, 3))));
      if (k < 1) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  }

  // Staggered entrances (60 ms per element) on scroll and on every view switch
  document.documentElement.classList.add("js");
  const enterObserver = "IntersectionObserver" in window && !reduceMotion
    ? new IntersectionObserver((entries) => {
        entries.forEach((e) => {
          if (!e.isIntersecting) return;
          e.target.classList.add("is-in");
          enterObserver.unobserve(e.target);
        });
      }, { threshold: 0.08, rootMargin: "0px 0px -20px 0px" })
    : null;
  function enter(root) {
    const items = Array.from(root.querySelectorAll("[data-enter]"));
    items.forEach((node, i) => {
      node.classList.remove("is-in");
      node.style.transitionDelay = `${Math.min(i, 10) * 60}ms`;
      if (enterObserver) enterObserver.observe(node);
      else node.classList.add("is-in");
    });
  }

  // ------------------------------------------------------------------ home showcase animations
  // Count-up numbers inside a showcase card once it scrolls into view.
  function countDecimal(node) {
    const to = Number(node.dataset.to);
    const dec = Number(node.dataset.dec || 0);
    const suffix = node.dataset.suffix || "";
    if (!Number.isFinite(to)) return;
    if (reduceMotion) { node.textContent = to.toFixed(dec) + suffix; return; }
    const t0 = performance.now();
    const dur = 1400;
    const step = (t) => {
      const k = Math.min(1, (t - t0) / dur);
      node.textContent = (to * (1 - Math.pow(1 - k, 3))).toFixed(dec) + suffix;
      if (k < 1) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  }

  // MRZ check digit, step by step: ICAO 9303 weights 7-3-1, sum, modulo 10.
  // Genuine birth date 990514 (check digit 2) alternates with a tampered 990914 that keeps the old "2".
  const MRZ_CASES = [
    { name: "GENUINE", digits: "990514", printed: "2", edited: -1 },
    { name: "TAMPERED", digits: "990914", printed: "2", edited: 3 },
  ];
  const WEIGHTS = [7, 3, 1];
  let mrzTimer = null;
  let mrzVisible = false;
  let mrzCase = 0;
  function mrzCells(row, values, cls) {
    row.replaceChildren(...values.map((v, i) => (v === null ? el("span", { class: "gap", text: row.id === "mrz-digits" ? "|" : "" })
      : el("span", { class: `c ${cls ? cls(i) : ""}`, text: String(v) }))));
  }
  function mrzRender(caseIdx, upto) {
    const c = MRZ_CASES[caseIdx];
    const d = c.digits.split("").map(Number);
    const products = d.map((v, i) => v * WEIGHTS[i % 3]);
    const sum = products.slice(0, upto).reduce((a, b) => a + b, 0);
    const caseNode = $("mrz-case");
    caseNode.textContent = c.name === "GENUINE" ? "GENUINE · 14 MAY 1999" : "TAMPERED · MONTH 05 → 09";
    caseNode.classList.toggle("is-bad", c.name !== "GENUINE");
    mrzCells($("mrz-digits"), [...d, null, c.printed], (i) => [
      i === upto - 1 && upto <= 6 ? "is-active" : "", i === c.edited ? "is-edit" : "", i === 7 ? "is-check" : ""].join(" "));
    mrzCells($("mrz-weights"), [...d.map((_, i) => `×${WEIGHTS[i % 3]}`), null, "check"]);
    mrzCells($("mrz-products"), [...products, null, ""], (i) => (i < upto ? "is-on" : ""));
    $("mrz-sum").textContent = `Σ = ${products.slice(0, upto).join(" + ") || "0"}${upto ? ` = ${sum}` : ""}`;
    const out = $("mrz-out");
    if (upto >= 6) {
      const check = sum % 10;
      const ok = String(check) === c.printed;
      out.className = `mrz-out mono ${ok ? "is-ok" : "is-bad"}`;
      out.textContent = ok ? `${sum} mod 10 = ${check} = printed ${c.printed} · CHECKSUM VALID`
                           : `${sum} mod 10 = ${check} ≠ printed ${c.printed} · CHECK DIGIT MISMATCH`;
    } else {
      out.className = "mrz-out mono";
      out.textContent = "";
    }
  }
  function mrzLoop() {
    let step = 0;
    clearInterval(mrzTimer);
    mrzRender(mrzCase, 0);
    mrzTimer = setInterval(() => {
      if (!mrzVisible) return;
      step += 1;
      if (step <= 6) mrzRender(mrzCase, step);
      if (step >= 13) { mrzCase = (mrzCase + 1) % MRZ_CASES.length; step = 0; mrzRender(mrzCase, 0); }
    }, 420);
  }
  // Everything a page needs once its markup is in the document. Pages other than the one the visitor
  // opened arrive as <template> blocks, so this runs again the first time each of them is shown.
  function wirePage(root) {
    // Cursor-tracking border spotlight on .spotlight-card
    root.querySelectorAll(".spotlight-card").forEach((card) => {
      card.addEventListener("pointermove", (e) => {
        const r = card.getBoundingClientRect();
        card.style.setProperty("--mx", `${e.clientX - r.left}px`);
        card.style.setProperty("--my", `${e.clientY - r.top}px`);
      });
    });

    // Holographic sheen on the hero specimen document follows the cursor
    const docCard = root.querySelector("#doc-card");
    if (docCard) {
      docCard.addEventListener("pointermove", (e) => {
        const r = docCard.getBoundingClientRect();
        docCard.style.setProperty("--hx", `${((e.clientX - r.left) / r.width) * 100}%`);
        docCard.style.setProperty("--hy", `${((e.clientY - r.top) / r.height) * 100}%`);
      });
    }

    // 128-D embedding preview: 32 bars from a fixed pseudo-random sequence. The live-frame copy is
    // the same vector with small noise, which is what a genuine match looks like.
    root.querySelectorAll(".emb").forEach((box) => {
      let x = Number(box.dataset.seed || 1) * 9301;
      const rnd = () => { x = (x * 9301 + 49297) % 233280; return x / 233280; };
      const jitter = box.dataset.jitter ? 1 : 0;
      for (let i = 0; i < 32; i++) {
        const base = 0.18 + rnd() * 0.82;
        const noise = jitter ? (rnd() - 0.5) * 0.16 : (rnd(), 0);
        const bar = el("i");
        bar.style.setProperty("--h", `${Math.round(Math.max(0.06, Math.min(1, base + noise)) * 100)}%`);
        bar.style.setProperty("--i", String(i));
        box.append(bar);
      }
    });

    const mrzBox = root.querySelector('[data-anim="mrz"]');
    if (mrzBox) {
      mrzRender(0, 6);
      if (!reduceMotion && "IntersectionObserver" in window) {
        new IntersectionObserver((entries) => {
          entries.forEach((e) => {
            mrzVisible = e.isIntersecting;
            if (mrzVisible && !mrzTimer) mrzLoop();
          });
        }, { threshold: 0.3 }).observe(mrzBox);
      }
    }

    // Number count-ups start the first time their card is visible
    if ("IntersectionObserver" in window) {
      const countObserver = new IntersectionObserver((entries) => {
        entries.forEach((e) => {
          if (!e.isIntersecting) return;
          e.target.querySelectorAll("[data-to]").forEach(countDecimal);
          countObserver.unobserve(e.target);
        });
      }, { threshold: 0.35 });
      root.querySelectorAll('[data-anim="quality"], [data-anim="bio"]').forEach((card) => countObserver.observe(card));
    } else {
      root.querySelectorAll("[data-to]").forEach(countDecimal);
    }

    // "See How Detection Works": smooth scroll to the showcase on the same page
    root.querySelectorAll("[data-scroll]").forEach((a) => a.addEventListener("click", (e) => {
      const target = $(a.dataset.scroll);
      if (!target) return;
      e.preventDefault();
      const top = target.getBoundingClientRect().top + window.scrollY - 72;
      window.scrollTo({ top, behavior: reduceMotion ? "auto" : "smooth" });
    }));

    // Source markers (S1, S2...) scroll to their row.
    root.querySelectorAll("[data-src]").forEach((a) => a.addEventListener("click", (e) => {
      e.preventDefault();
      const row = $(a.dataset.src);
      document.querySelectorAll(".is-cited").forEach((n) => n.classList.remove("is-cited"));
      row.classList.add("is-cited");
      row.scrollIntoView({ block: "center", behavior: reduceMotion ? "auto" : "smooth" });
      row.querySelector("a").focus({ preventScroll: true });
    }));

    root.querySelectorAll("[data-view]").forEach((a) => a.addEventListener("click", (e) => {
      if (e.metaKey || e.ctrlKey || e.shiftKey) return;      // let "open in new tab" work
      e.preventDefault();
      showView(a.dataset.view, true);
    }));
    root.querySelectorAll("[data-install]").forEach((b) => b.addEventListener("click", installApp));
  }

  // ------------------------------------------------------------------ pages (Home | Live Scanner | ...)
  // Every page has its own address (data-path). Moving between pages swaps views without a reload,
  // so a scan in progress is not lost; each page's [data-enter] elements then rise in.
  const VIEWS = {};
  document.querySelectorAll("div.view").forEach((v) => { VIEWS[v.id.slice(5)] = v; });
  document.querySelectorAll("template[data-page]").forEach((t) => { VIEWS[t.dataset.page] = t.content.firstElementChild; });
  const viewAt = (path) => Object.keys(VIEWS).find((k) => VIEWS[k].dataset.path === path) || "home";
  let currentView = null;

  function showView(name, push) {
    const key = VIEWS[name] ? name : "home";
    const view = VIEWS[key];
    const waiting = document.querySelector(`template[data-page="${key}"]`);
    if (waiting) {
      waiting.replaceWith(view);
      wirePage(view);
    }
    for (const [k, v] of Object.entries(VIEWS)) v.hidden = k !== key;
    document.querySelectorAll(".nav-link, .tab").forEach((a) => {
      if (a.dataset.view === key) a.setAttribute("aria-current", "page");
      else a.removeAttribute("aria-current");
    });
    if ($("more-dialog").open) closeDialog($("more-dialog"));
    if (key !== "scanner") stopCamera();
    currentView = key;
    document.title = view.dataset.title;
    enter(view);
    if (push && location.pathname !== view.dataset.path) history.pushState(null, "", view.dataset.path);
    window.scrollTo(0, 0);
  }
  window.addEventListener("popstate", () => {
    const key = viewAt(location.pathname);
    if (key !== currentView) showView(key, false);
  });

  // ------------------------------------------------------------------ install as an app
  let installPrompt = null;
  window.addEventListener("beforeinstallprompt", (e) => { e.preventDefault(); installPrompt = e; });
  window.addEventListener("appinstalled", () => { installPrompt = null; });
  function installApp() {
    if ($("more-dialog").open) closeDialog($("more-dialog"));
    if (!installPrompt) { openDialog($("install-dialog")); return; }
    installPrompt.prompt();
    installPrompt = null;                       // a prompt can be used once; the browser sends a new one if needed
  }
  if ("serviceWorker" in navigator) navigator.serviceWorker.register("/sw.js").catch(() => { /* the site works without it */ });

  const nav = document.querySelector(".nav");
  const onScroll = () => nav && nav.classList.toggle("is-scrolled", window.scrollY > 8);
  window.addEventListener("scroll", onScroll, { passive: true });
  onScroll();

  // ------------------------------------------------------------------ start
  // Wake the server while the visitor reads. A free Render instance sleeps when idle, so say so if it is slow.
  const netbar = $("netbar");
  let serverReady = false;
  function netStatus() {
    if (!navigator.onLine) show(netbar, "No internet. Scans need a connection.");
    else if (!serverReady) show(netbar, "The free server is waking up. This can take about a minute.");
    else hide(netbar);
  }
  async function ping(attempt) {
    try {
      const res = await fetch("/api/health", { cache: "no-store" });
      serverReady = res.ok && (await res.json()).status === "ok";
    } catch (_) { serverReady = false; }
    if (serverReady) netStatus();
    else if (attempt < 20) setTimeout(() => ping(attempt + 1), 5000);
    else hide(netbar);                          // stop guessing; the scanner reports a real failure itself
  }
  if (!navigator.onLine) netStatus();
  ping(0);
  setTimeout(() => { if (!serverReady) netStatus(); }, 3000);
  window.addEventListener("offline", netStatus);
  window.addEventListener("online", netStatus);

  wirePage(document);
  const oldLink = location.hash.slice(1);       // links shared before pages had addresses, such as /#scanner
  if (location.pathname === "/" && VIEWS[oldLink]) {
    history.replaceState(null, "", VIEWS[oldLink].dataset.path);
    showView(oldLink, false);
  } else showView(viewAt(location.pathname), false);
  setDocMode("passport");
  setPrivacy(true);
  setMode("webcam", false);
  updateVerify();
  loadSampleList(0);
})();
