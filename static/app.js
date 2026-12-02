/* =====================================================================
   VeriBorder AI // Border Screening Terminal - client controller
   Vanilla JS, no build step. All server data is rendered with textContent
   (never innerHTML) because OCR output and DB rows are untrusted text.
   ===================================================================== */
(function () {
  "use strict";

  // ------------------------------------------------------------------ //
  // State
  // ------------------------------------------------------------------ //
  const state = {
    docFile: null,          // File | Blob for the document
    docName: "",
    docUrl: null,           // object URL for local preview
    selfieBlob: null,       // File | Blob for the live face
    selfieName: "",
    selfieUrl: null,
    selfieSource: "",       // "WEBCAM" | "UPLOAD" | "SAMPLE"
    stream: null,           // MediaStream from getUserMedia
    scanning: false,
    timerHandle: 0,
    scanStart: 0,
    lastResult: null,
    resetArmed: false,
    resetTimer: 0,
  };

  const $ = (id) => document.getElementById(id);

  const ui = {
    sysStatus: $("sysStatus"), sysStatusText: $("sysStatusText"), clock: $("clock"),
    cTotal: $("cTotal"), cCleared: $("cCleared"), cFlagged: $("cFlagged"), cRejected: $("cRejected"),
    btnWatchlist: $("btnWatchlist"),
    docInput: $("docInput"), docDrop: $("docDrop"), docPreview: $("docPreview"), docDropText: $("docDropText"),
    docMeta: $("docMeta"), docTag: $("docTag"),
    camFrame: $("camFrame"), camVideo: $("camVideo"), camCanvas: $("camCanvas"), camIdle: $("camIdle"),
    selfiePreview: $("selfiePreview"), camTag: $("camTag"), reticleLabel: $("reticleLabel"),
    btnCamStart: $("btnCamStart"), btnCapture: $("btnCapture"), btnRetake: $("btnRetake"),
    selfieInput: $("selfieInput"), selfieMeta: $("selfieMeta"),
    presetStatus: $("presetStatus"),
    btnExecute: $("btnExecute"), execLabel: $("execLabel"), execTimer: $("execTimer"), execError: $("execError"),
    verdictBanner: $("verdictBanner"), verdictText: $("verdictText"), trustScore: $("trustScore"),
    scoreFill: $("scoreFill"), scanId: $("scanId"), procTime: $("procTime"),
    flagList: $("flagList"), flagCount: $("flagCount"),
    inspector: $("inspector"), inspOriginal: $("inspOriginal"), inspEla: $("inspEla"),
    inspOriginalEmpty: $("inspOriginalEmpty"), inspElaEmpty: $("inspElaEmpty"),
    mrzBadge: $("mrzBadge"), mrzKv: $("mrzKv"), elaBadge: $("elaBadge"), elaKv: $("elaKv"),
    bioBadge: $("bioBadge"), bioKv: $("bioKv"), dbBadge: $("dbBadge"), dbKv: $("dbKv"),
    logBody: $("logBody"), logTag: $("logTag"), btnRefreshLogs: $("btnRefreshLogs"), btnResetLogs: $("btnResetLogs"),
    watchlistModal: $("watchlistModal"), watchlistBody: $("watchlistBody"), watchlistCount: $("watchlistCount"),
    btnCloseModal: $("btnCloseModal"),
  };

  // ------------------------------------------------------------------ //
  // DOM helpers
  // ------------------------------------------------------------------ //
  function el(tag, opts, children) {
    const node = document.createElement(tag);
    if (opts) {
      if (opts.cls) node.className = opts.cls;
      if (opts.text !== undefined && opts.text !== null) node.textContent = String(opts.text);
      if (opts.title) node.title = opts.title;
      if (opts.colspan) node.colSpan = opts.colspan;
    }
    if (children) children.forEach((c) => { if (c) node.appendChild(c); });
    return node;
  }

  function clear(node) {
    while (node.firstChild) node.removeChild(node.firstChild);
  }

  function show(node) { node.classList.remove("hidden"); }
  function hide(node) { node.classList.add("hidden"); }

  function fmtBytes(n) {
    if (!n && n !== 0) return "--";
    if (n < 1024) return n + " B";
    if (n < 1024 * 1024) return (n / 1024).toFixed(1) + " KB";
    return (n / (1024 * 1024)).toFixed(2) + " MB";
  }

  function fmtTime(iso) {
    if (!iso) return "--";
    const d = new Date(iso);
    if (isNaN(d.getTime())) return iso;
    const pad = (x) => String(x).padStart(2, "0");
    return pad(d.getDate()) + "/" + pad(d.getMonth() + 1) + " " + pad(d.getHours()) + ":" + pad(d.getMinutes()) + ":" + pad(d.getSeconds());
  }

  function val(v, fallback) {
    return v === null || v === undefined || v === "" ? (fallback === undefined ? "—" : fallback) : v;
  }

  function verdictCode(verdict) {
    const v = String(verdict || "").toUpperCase();
    if (v.startsWith("CLEAR")) return "CLEAR";
    if (v.startsWith("FLAG")) return "FLAG";
    if (v.startsWith("REJECT")) return "REJECT";
    return "";
  }

  function setBadge(node, text, kind) {
    node.textContent = text;
    node.className = "badge badge-" + kind;
  }

  function addKv(dl, key, value, cls) {
    dl.appendChild(el("dt", { text: key }));
    dl.appendChild(el("dd", { text: val(value), cls: cls || "" }));
  }

  function emptyKv(dl, msg) {
    clear(dl);
    dl.appendChild(el("div", { cls: "kv-empty", text: msg }));
  }

  async function apiJson(url, options) {
    const res = await fetch(url, options || {});
    let data = null;
    try { data = await res.json(); } catch (e) { data = null; }
    if (!res.ok) {
      const detail = data && (data.detail || data.message);
      throw new Error((detail ? (typeof detail === "string" ? detail : JSON.stringify(detail)) : "HTTP " + res.status));
    }
    return data;
  }

  // ------------------------------------------------------------------ //
  // Clock + system status
  // ------------------------------------------------------------------ //
  function tickClock() {
    const d = new Date();
    const pad = (x) => String(x).padStart(2, "0");
    ui.clock.textContent = pad(d.getHours()) + ":" + pad(d.getMinutes()) + ":" + pad(d.getSeconds()) + " LOCAL";
  }

  async function checkHealth() {
    try {
      const h = await apiJson("/api/health");
      const ok = h.status === "ok" && h.tesseract && h.face_cascades_loaded > 0;
      ui.sysStatus.className = "sys-dot " + (ok ? "sys-ok" : "sys-warn");
      ui.sysStatusText.textContent = ok
        ? "ONLINE // OCR " + h.tesseract + " // " + h.face_cascades_loaded + " FACE CASCADES"
        : "DEGRADED // " + (h.tesseract ? "" : "OCR ENGINE MISSING ") + (h.face_cascades_loaded ? "" : "NO FACE CASCADES");
    } catch (e) {
      ui.sysStatus.className = "sys-dot sys-down";
      ui.sysStatusText.textContent = "BACKEND UNREACHABLE";
    }
  }

  // ------------------------------------------------------------------ //
  // Document acquisition
  // ------------------------------------------------------------------ //
  function setDocument(file, name) {
    if (!file) return;
    if (file.type && !file.type.startsWith("image/")) {
      showError("DOCUMENT MUST BE AN IMAGE FILE (JPEG / PNG / WEBP / BMP / TIFF).");
      return;
    }
    if (state.docUrl) URL.revokeObjectURL(state.docUrl);
    state.docFile = file;
    state.docName = name || file.name || "document.jpg";
    state.docUrl = URL.createObjectURL(file);
    ui.docPreview.src = state.docUrl;
    show(ui.docPreview);
    hide(ui.docDropText);
    ui.docDrop.classList.add("has-image");
    ui.docTag.textContent = "LOADED";
    ui.docMeta.textContent = state.docName.toUpperCase() + " // " + fmtBytes(file.size) + " // " + (file.type || "image").toUpperCase();
    ui.docMeta.classList.add("ok");
    // Inspector shows the local original immediately; ELA appears after a scan
    ui.inspOriginal.src = state.docUrl;
    show(ui.inspOriginal);
    hide(ui.inspOriginalEmpty);
    hide(ui.inspEla);
    show(ui.inspElaEmpty);
    hideError();
    updateExecuteState();
  }

  ui.docInput.addEventListener("change", (e) => {
    const f = e.target.files && e.target.files[0];
    if (f) setDocument(f, f.name);
    clearPresetHighlight();
  });

  ["dragenter", "dragover"].forEach((evt) =>
    ui.docDrop.addEventListener(evt, (e) => { e.preventDefault(); ui.docDrop.classList.add("dragover"); }));
  ["dragleave", "drop"].forEach((evt) =>
    ui.docDrop.addEventListener(evt, (e) => { e.preventDefault(); ui.docDrop.classList.remove("dragover"); }));
  ui.docDrop.addEventListener("drop", (e) => {
    const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
    if (f) { setDocument(f, f.name); clearPresetHighlight(); }
  });

  // ------------------------------------------------------------------ //
  // Biometric acquisition: webcam + upload fallback
  // ------------------------------------------------------------------ //
  function setSelfie(blob, name, source) {
    if (!blob) return;
    if (state.selfieUrl) URL.revokeObjectURL(state.selfieUrl);
    state.selfieBlob = blob;
    state.selfieName = name || "live_selfie.jpg";
    state.selfieSource = source;
    state.selfieUrl = URL.createObjectURL(blob);
    ui.selfiePreview.src = state.selfieUrl;
    show(ui.selfiePreview);
    hide(ui.camIdle);
    hide(ui.camVideo);
    ui.camFrame.classList.add("captured");
    ui.reticleLabel.textContent = "FACE ACQUIRED // " + source;
    ui.camTag.textContent = "FACE LOCKED";
    ui.selfieMeta.textContent = "SOURCE: " + source + " // " + state.selfieName.toUpperCase() + " // " + fmtBytes(blob.size);
    ui.selfieMeta.classList.add("ok");
    ui.btnCapture.disabled = true;
    ui.btnRetake.disabled = false;
    hideError();
    updateExecuteState();
  }

  function clearSelfie() {
    if (state.selfieUrl) URL.revokeObjectURL(state.selfieUrl);
    state.selfieBlob = null;
    state.selfieUrl = null;
    state.selfieName = "";
    state.selfieSource = "";
    ui.selfiePreview.removeAttribute("src");
    hide(ui.selfiePreview);
    ui.camFrame.classList.remove("captured");
    ui.reticleLabel.textContent = "ALIGN FACE IN TARGET";
    ui.selfieMeta.textContent = "NO FACE ACQUIRED";
    ui.selfieMeta.classList.remove("ok");
    updateExecuteState();
  }

  async function startCamera() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showError("WEBCAM API UNAVAILABLE (REQUIRES HTTPS OR LOCALHOST). USE 'UPLOAD SELFIE IMAGE'.");
      return;
    }
    if (state.stream) {
      showLiveFeed();
      return;
    }
    ui.camTag.textContent = "REQUESTING CAMERA";
    try {
      state.stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 960 } },
        audio: false,
      });
      ui.camVideo.srcObject = state.stream;
      await ui.camVideo.play().catch(() => {});
      ui.btnCamStart.textContent = "STOP CAMERA";
      showLiveFeed();
    } catch (err) {
      ui.camTag.textContent = "CAMERA DENIED";
      showError("CAMERA ACCESS FAILED: " + (err && err.name ? err.name : err) + ". USE 'UPLOAD SELFIE IMAGE' INSTEAD.");
    }
  }

  function stopCamera() {
    if (state.stream) {
      state.stream.getTracks().forEach((t) => t.stop());
      state.stream = null;
    }
    ui.camVideo.srcObject = null;
    hide(ui.camVideo);
    ui.btnCamStart.textContent = "START CAMERA";
    ui.btnCapture.disabled = true;
    if (!state.selfieBlob) {
      show(ui.camIdle);
      ui.camTag.textContent = "CAMERA OFF";
    }
  }

  function showLiveFeed() {
    clearSelfie();
    hide(ui.camIdle);
    show(ui.camVideo);
    ui.camTag.textContent = "LIVE FEED";
    ui.btnCapture.disabled = false;
    ui.btnRetake.disabled = true;
  }

  function captureFrame() {
    const v = ui.camVideo;
    if (!state.stream || !v.videoWidth) {
      showError("CAMERA FEED NOT READY.");
      return;
    }
    const c = ui.camCanvas;
    c.width = v.videoWidth;
    c.height = v.videoHeight;
    const ctx = c.getContext("2d");
    // Store the un-mirrored sensor image (the preview is mirrored for the traveller only)
    ctx.drawImage(v, 0, 0, c.width, c.height);
    c.toBlob((blob) => {
      if (!blob) { showError("FRAME CAPTURE FAILED."); return; }
      setSelfie(blob, "webcam_capture.jpg", "WEBCAM");
    }, "image/jpeg", 0.92);
  }

  ui.btnCamStart.addEventListener("click", () => {
    if (state.stream && !ui.camVideo.classList.contains("hidden")) stopCamera();
    else startCamera();
  });
  ui.btnCapture.addEventListener("click", captureFrame);
  ui.btnRetake.addEventListener("click", () => {
    clearSelfie();
    if (state.stream) showLiveFeed();
    else { show(ui.camIdle); ui.camTag.textContent = "CAMERA OFF"; ui.btnRetake.disabled = true; startCamera(); }
  });
  ui.selfieInput.addEventListener("change", (e) => {
    const f = e.target.files && e.target.files[0];
    if (!f) return;
    if (f.type && !f.type.startsWith("image/")) { showError("SELFIE MUST BE AN IMAGE FILE."); return; }
    if (state.stream) stopCamera();
    setSelfie(f, f.name, "UPLOAD");
    ui.selfieInput.value = "";
    clearPresetHighlight();
  });

  // ------------------------------------------------------------------ //
  // QUICK DEMO PRESETS (synthetic files served from /samples)
  // ------------------------------------------------------------------ //
  const presetButtons = Array.from(document.querySelectorAll(".preset-btn"));
  const sampleCache = new Map();   // file name -> Blob, so repeat clicks are instant

  async function fetchSample(name) {
    if (sampleCache.has(name)) return sampleCache.get(name);
    const res = await fetch("/samples/" + encodeURIComponent(name));
    if (!res.ok) throw new Error(name + " not found on server (HTTP " + res.status + ")");
    const blob = await res.blob();
    sampleCache.set(name, blob);
    return blob;
  }

  function clearPresetHighlight() {
    presetButtons.forEach((b) => b.classList.remove("active"));
    ui.presetStatus.textContent = "1 CLICK = DOCUMENT + FACE LOADED";
    ui.presetStatus.className = "presets-hint";
  }

  async function loadPreset(btn) {
    const docName = btn.dataset.doc;
    const selfieName = btn.dataset.selfie;
    presetButtons.forEach((b) => b.classList.toggle("active", b === btn));
    ui.presetStatus.textContent = "LOADING " + btn.textContent + "…";
    ui.presetStatus.className = "presets-hint";
    try {
      const [docBlob, selfieBlob] = await Promise.all([fetchSample(docName), fetchSample(selfieName)]);
      if (state.stream) stopCamera();
      setDocument(new File([docBlob], docName, { type: "image/jpeg" }), docName);
      setSelfie(new File([selfieBlob], selfieName, { type: "image/jpeg" }), selfieName, "PRESET");
      ui.presetStatus.textContent = btn.textContent + " LOADED // EXPECT " + btn.dataset.expect;
      ui.presetStatus.className = "presets-hint ok";
    } catch (e) {
      btn.classList.remove("active");
      ui.presetStatus.textContent = "PRESET FAILED";
      ui.presetStatus.className = "presets-hint err";
      showError("COULD NOT LOAD PRESET: " + e.message);
    }
  }

  presetButtons.forEach((btn) => btn.addEventListener("click", () => loadPreset(btn)));

  // Warm the cache in the background so the first click is instant too
  (function prefetchSamples() {
    const names = new Set();
    presetButtons.forEach((b) => { names.add(b.dataset.doc); names.add(b.dataset.selfie); });
    names.forEach((n) => fetchSample(n).catch(() => {}));
  })();

  // ------------------------------------------------------------------ //
  // Screening execution
  // ------------------------------------------------------------------ //
  function updateExecuteState() {
    ui.btnExecute.disabled = state.scanning || !state.docFile || !state.selfieBlob;
  }

  function showError(msg) {
    ui.execError.textContent = msg;
    show(ui.execError);
  }

  function hideError() {
    ui.execError.textContent = "";
    hide(ui.execError);
  }

  function tickTimer() {
    const ms = Math.round(performance.now() - state.scanStart);
    ui.execTimer.textContent = ms + " ms";
    state.timerHandle = requestAnimationFrame(tickTimer);
  }

  async function executeScreening() {
    if (state.scanning || !state.docFile || !state.selfieBlob) return;
    state.scanning = true;
    updateExecuteState();
    hideError();
    ui.btnExecute.classList.add("running");
    ui.execLabel.textContent = "SCREENING IN PROGRESS…";
    ui.verdictBanner.dataset.state = "running";
    ui.verdictText.textContent = "ANALYSING…";
    state.scanStart = performance.now();
    tickTimer();

    const fd = new FormData();
    fd.append("document_image", state.docFile, state.docName || "document.jpg");
    fd.append("live_selfie", state.selfieBlob, state.selfieName || "live_selfie.jpg");

    try {
      const data = await apiJson("/api/screen", { method: "POST", body: fd });
      cancelAnimationFrame(state.timerHandle);
      ui.execTimer.textContent = Math.round(performance.now() - state.scanStart) + " ms";
      state.lastResult = data;
      renderResult(data);
      await refreshLogs();
    } catch (e) {
      cancelAnimationFrame(state.timerHandle);
      ui.verdictBanner.dataset.state = "idle";
      ui.verdictText.textContent = "SCAN FAILED";
      showError("SCREENING ERROR: " + e.message);
    } finally {
      state.scanning = false;
      ui.btnExecute.classList.remove("running");
      ui.execLabel.textContent = "EXECUTE AI SCREENING";
      updateExecuteState();
    }
  }

  ui.btnExecute.addEventListener("click", executeScreening);

  // ------------------------------------------------------------------ //
  // Result rendering
  // ------------------------------------------------------------------ //
  function renderResult(r) {
    const code = r.verdict_code || verdictCode(r.verdict);
    ui.verdictBanner.dataset.state = code || "idle";
    ui.verdictText.textContent = r.verdict || "UNKNOWN";
    ui.trustScore.textContent = val(r.trust_score, "--");
    ui.scoreFill.style.width = Math.max(0, Math.min(100, Number(r.trust_score) || 0)) + "%";
    ui.scanId.textContent = val(r.scan_id, "--");
    ui.procTime.textContent = r.processing_time_ms !== undefined ? Math.round(r.processing_time_ms) : "--";

    renderFlags(r.flags || []);
    renderInspector(r);
    const layers = r.layers || {};
    renderMrz(r.document || {}, layers.mrz || {});
    renderEla(layers.ela || {});
    renderBio(layers.biometric || {});
    renderDb(layers.watchlist || {}, layers.multiple_identity || {});
  }

  function renderFlags(flags) {
    clear(ui.flagList);
    ui.flagCount.textContent = flags.length + (flags.length === 1 ? " FLAG" : " FLAGS");
    if (!flags.length) {
      ui.flagList.appendChild(el("li", { cls: "flag flag-ok", text: "NO SECURITY FLAGS RAISED — ALL LAYERS NOMINAL" }));
      return;
    }
    flags.forEach((f) => {
      const li = el("li", { cls: "flag sev-" + (f.severity || "INFO") }, [
        el("span", { cls: "flag-sev", text: f.severity || "INFO" }),
        el("div", null, [
          el("div", { cls: "flag-title", text: (f.title || f.code || "FLAG") + "  [" + (f.layer || "-") + "]" }),
          el("div", { cls: "flag-detail", text: f.detail || "" }),
        ]),
        el("span", { cls: "flag-pen", text: f.penalty ? "-" + f.penalty + " PTS" : "" }),
      ]);
      ui.flagList.appendChild(li);
    });
  }

  function renderInspector(r) {
    const media = r.media || {};
    if (media.document_url) {
      ui.inspOriginal.src = media.document_url;
      show(ui.inspOriginal);
      hide(ui.inspOriginalEmpty);
    }
    if (media.ela_heatmap_url) {
      ui.inspEla.src = media.ela_heatmap_url + "?t=" + Date.now();
      show(ui.inspEla);
      hide(ui.inspElaEmpty);
    } else {
      hide(ui.inspEla);
      ui.inspElaEmpty.textContent = "HEATMAP UNAVAILABLE";
      show(ui.inspElaEmpty);
    }
  }

  function renderMrz(doc, mrz) {
    clear(ui.mrzKv);
    let kind = "na", label = "N/A";
    if (mrz.mrz_found) {
      if (mrz.checksum_valid) { kind = "ok"; label = "VALID"; } else { kind = "bad"; label = "FAILED"; }
    } else if (doc.doc_number) {
      kind = "warn"; label = "NO MRZ";
    } else {
      kind = "bad"; label = "UNREADABLE";
    }
    setBadge(ui.mrzBadge, label, kind);

    addKv(ui.mrzKv, "NAME", doc.full_name);
    addKv(ui.mrzKv, "DOC #", doc.doc_number);
    addKv(ui.mrzKv, "NATIONALITY", doc.nationality);
    addKv(ui.mrzKv, "DOB", doc.dob);
    addKv(ui.mrzKv, "EXPIRY", doc.expiry_date ? doc.expiry_date + (doc.is_expired ? "  [EXPIRED]" : "  [IN DATE]") : null,
      doc.is_expired ? "bad" : (doc.expiry_date ? "ok" : ""));
    addKv(ui.mrzKv, "PARSER", mrz.parser || (mrz.ocr_error ? "OCR ERROR" : null));
    if (mrz.mrz_found) {
      addKv(ui.mrzKv, "CHECKSUM", mrz.checksum_valid ? "VALID — ALL ICAO 9303 CHECK DIGITS MATCH" : (mrz.forgery_alert || "FAILED"),
        mrz.checksum_valid ? "ok" : "bad");
      const det = mrz.checksum_details || {};
      const names = { document_number: "  ↳ DOC NO.", date_of_birth: "  ↳ DOB", expiry_date: "  ↳ EXPIRY", composite: "  ↳ COMPOSITE" };
      Object.keys(names).forEach((k) => {
        const d = det[k];
        if (!d) return;
        addKv(ui.mrzKv, names[k], (d.valid ? "OK" : "MISMATCH") + "  found " + d.found + " / expected " + d.expected,
          d.valid ? "ok" : "bad");
      });
      (mrz.mrz_lines || []).forEach((line, i) => addKv(ui.mrzKv, "MRZ L" + (i + 1), line, "mono-small"));
    } else {
      addKv(ui.mrzKv, "CHECKSUM", "NOT AVAILABLE (NO MRZ)", "warn");
    }
    if (mrz.ocr_error) addKv(ui.mrzKv, "OCR ERROR", mrz.ocr_error, "bad");
  }

  function renderEla(ela) {
    clear(ui.elaKv);
    if (ela.error) {
      setBadge(ui.elaBadge, "ERROR", "warn");
      addKv(ui.elaKv, "ERROR", ela.error, "bad");
      return;
    }
    const tampered = !!ela.tampered;
    setBadge(ui.elaBadge, tampered ? "SPLICING DETECTED" : "CONSISTENT", tampered ? "bad" : "ok");
    const integ = Number(ela.integrity_score);
    addKv(ui.elaKv, "INTEGRITY SCORE", isNaN(integ) ? null : integ.toFixed(1) + " / 100",
      isNaN(integ) ? "" : (integ >= 75 ? "ok" : integ >= 45 ? "warn" : "bad"));
    addKv(ui.elaKv, "ANOMALY %", ela.anomaly_percent !== undefined ? Number(ela.anomaly_percent).toFixed(2) + " %" : null,
      tampered ? "bad" : "ok");
    addKv(ui.elaKv, "SPLICING", tampered ? "DETECTED" : "NONE DETECTED", tampered ? "bad" : "ok");
    addKv(ui.elaKv, "SUSPECT REGIONS", (ela.suspicious_regions || []).length);
    (ela.suspicious_regions || []).slice(0, 3).forEach((reg, i) => {
      addKv(ui.elaKv, "  ↳ REGION " + (i + 1), reg.w + "×" + reg.h + " px @ (" + reg.x + ", " + reg.y + ")", "bad");
    });
    addKv(ui.elaKv, "PROBE", "JPEG Q" + val(ela.jpeg_quality_probe, 90) + " // " + val(ela.chroma_subsampling, "?") +
      " // " + val(ela.source_format, "?"), "mono-small");
    if (ela.note) addKv(ui.elaKv, "NOTE", ela.note, "warn");
  }

  function renderBio(bio) {
    clear(ui.bioKv);
    const status = bio.status || "ERROR";
    const map = { MATCH: ["VERIFIED", "ok"], INCONCLUSIVE: ["INCONCLUSIVE", "warn"], MISMATCH: ["MISMATCH", "bad"], ERROR: ["ERROR", "warn"] };
    const [label, kind] = map[status] || ["UNKNOWN", "na"];
    setBadge(ui.bioBadge, label, kind);
    addKv(ui.bioKv, "MATCH STATUS", label, kind === "ok" ? "ok" : kind === "bad" ? "bad" : "warn");
    addKv(ui.bioKv, "CONFIDENCE", bio.confidence !== undefined ? Number(bio.confidence).toFixed(1) + " %" : null);
    addKv(ui.bioKv, "COSINE SIM", bio.similarity !== undefined ? Number(bio.similarity).toFixed(4) + "  (threshold " + val(bio.threshold) + ")" : null);
    const df = bio.document_face || {}, sf = bio.selfie_face || {};
    addKv(ui.bioKv, "DOC PORTRAIT", (df.detected ? "DETECTED" : "FALLBACK CROP") + " // " + val(df.method) + (df.eye_aligned ? " // EYE-ALIGNED" : ""),
      df.detected ? "" : "warn");
    addKv(ui.bioKv, "LIVE FACE", (sf.detected ? "DETECTED" : "FALLBACK CROP") + " // " + val(sf.method) + (sf.eye_aligned ? " // EYE-ALIGNED" : ""),
      sf.detected ? "" : "warn");
    addKv(ui.bioKv, "SIGNATURE", (bio.face_signature || []).length + "-D LBP + STRUCTURAL", "mono-small");
    if (bio.error) addKv(ui.bioKv, "ERROR", bio.error, "bad");
  }

  function renderDb(watch, multi) {
    clear(ui.dbKv);
    const hit = !!watch.hit;
    const dup = !!multi.hit;
    setBadge(ui.dbBadge, hit || dup ? "ALERT" : "CLEAR", hit || dup ? "bad" : "ok");
    addKv(ui.dbKv, "BLACKLIST DB", hit ? "HIT — DOCUMENT ON WATCHLIST" : "NO MATCH", hit ? "bad" : "ok");
    if (hit && watch.record) {
      const rec = watch.record;
      addKv(ui.dbKv, "  ↳ ALERT LEVEL", rec.alert_level, "bad");
      addKv(ui.dbKv, "  ↳ REASON", rec.reason, "bad");
      addKv(ui.dbKv, "  ↳ LISTED HOLDER", rec.holder_name);
      addKv(ui.dbKv, "  ↳ FLAGGED", rec.flagged_date);
    }
    addKv(ui.dbKv, "MULTI-IDENTITY", dup ? "ALERT — FACE SEEN ON OTHER PASSPORT(S)" : "NO CROSS-PASSPORT MATCH", dup ? "bad" : "ok");
    (multi.matches || []).slice(0, 3).forEach((m) => {
      addKv(ui.dbKv, "  ↳ " + val(m.doc_number), val(m.holder_name) + " // sim " + val(m.similarity) + " // " + fmtTime(m.timestamp), "bad");
    });
    addKv(ui.dbKv, "DUP THRESHOLD", val(multi.threshold, "0.82"), "mono-small");
  }

  function resetMatrix() {
    [[ui.mrzBadge, ui.mrzKv], [ui.elaBadge, ui.elaKv], [ui.bioBadge, ui.bioKv], [ui.dbBadge, ui.dbKv]].forEach(([b, kv]) => {
      setBadge(b, "N/A", "na");
      emptyKv(kv, "AWAITING SCAN");
    });
  }

  // ------------------------------------------------------------------ //
  // Inspector view toggle (instant)
  // ------------------------------------------------------------------ //
  document.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
      ui.inspector.dataset.view = btn.dataset.view;
    });
  });

  // ------------------------------------------------------------------ //
  // Audit log + counters
  // ------------------------------------------------------------------ //
  function renderMetrics(m) {
    if (!m) return;
    ui.cTotal.textContent = val(m.total_scanned, 0);
    ui.cCleared.textContent = val(m.cleared, 0);
    ui.cFlagged.textContent = val(m.flagged, 0);
    ui.cRejected.textContent = val(m.rejected, 0);
  }

  function renderLogs(scans) {
    clear(ui.logBody);
    ui.logTag.textContent = scans.length + (scans.length === 1 ? " RECORD" : " RECORDS");
    if (!scans.length) {
      ui.logBody.appendChild(el("tr", null, [el("td", { colspan: 8, cls: "empty-row", text: "NO SCREENING RECORDS" })]));
      return;
    }
    scans.forEach((s) => {
      const code = verdictCode(s.verdict);
      const flagCodes = (s.flags || []).map((f) => f.code).join(", ");
      ui.logBody.appendChild(el("tr", null, [
        el("td", { cls: "nowrap", text: fmtTime(s.timestamp) }),
        el("td", { cls: "nowrap", text: val(s.scan_id) }),
        el("td", { cls: "nowrap", text: val(s.doc_number) }),
        el("td", { text: val(s.holder_name) }),
        el("td", { text: val(s.nationality) }),
        el("td", { text: val(s.trust_score) }),
        el("td", null, [el("span", { cls: "v-pill v-" + (code || "NA"), text: code || val(s.verdict) })]),
        el("td", { cls: "flag-codes", text: flagCodes || "—" }),
      ]));
    });
  }

  async function refreshLogs() {
    try {
      const data = await apiJson("/api/logs?limit=15");
      renderMetrics(data.metrics);
      renderLogs(data.scans || []);
    } catch (e) {
      clear(ui.logBody);
      ui.logBody.appendChild(el("tr", null, [el("td", { colspan: 8, cls: "empty-row", text: "LOG FETCH FAILED: " + e.message })]));
    }
  }

  ui.btnRefreshLogs.addEventListener("click", refreshLogs);

  // Two-step reset (no browser dialogs): first click arms, second click within 4 s executes.
  ui.btnResetLogs.addEventListener("click", async () => {
    if (!state.resetArmed) {
      state.resetArmed = true;
      ui.btnResetLogs.classList.add("armed");
      ui.btnResetLogs.textContent = "CONFIRM RESET?";
      state.resetTimer = setTimeout(disarmReset, 4000);
      return;
    }
    disarmReset();
    try {
      const data = await apiJson("/api/logs", { method: "DELETE" });
      renderMetrics(data.metrics);
      renderLogs([]);
      // Uploaded originals / heatmaps were deleted server-side: drop stale result imagery
      if (state.lastResult) {
        state.lastResult = null;
        ui.verdictBanner.dataset.state = "idle";
        ui.verdictText.textContent = "AWAITING SCAN";
        ui.trustScore.textContent = "--";
        ui.scoreFill.style.width = "0%";
        ui.scanId.textContent = "--";
        ui.procTime.textContent = "--";
        clear(ui.flagList);
        ui.flagList.appendChild(el("li", { cls: "flag flag-none", text: "NO SCAN EXECUTED" }));
        ui.flagCount.textContent = "0 FLAGS";
        hide(ui.inspEla);
        ui.inspElaEmpty.textContent = "RUN A SCAN TO GENERATE HEATMAP";
        show(ui.inspElaEmpty);
        if (state.docUrl) ui.inspOriginal.src = state.docUrl;
        resetMatrix();
      }
    } catch (e) {
      showError("RESET FAILED: " + e.message);
    }
  });

  function disarmReset() {
    clearTimeout(state.resetTimer);
    state.resetArmed = false;
    ui.btnResetLogs.classList.remove("armed");
    ui.btnResetLogs.textContent = "RESET DEMO LOGS";
  }

  // ------------------------------------------------------------------ //
  // Watchlist modal
  // ------------------------------------------------------------------ //
  async function openWatchlist() {
    show(ui.watchlistModal);
    ui.btnCloseModal.focus();
    clear(ui.watchlistBody);
    ui.watchlistBody.appendChild(el("tr", null, [el("td", { colspan: 6, cls: "empty-row", text: "LOADING…" })]));
    try {
      const data = await apiJson("/api/blacklist");
      const entries = data.entries || [];
      ui.watchlistCount.textContent = entries.length + " ENTRIES";
      clear(ui.watchlistBody);
      if (!entries.length) {
        ui.watchlistBody.appendChild(el("tr", null, [el("td", { colspan: 6, cls: "empty-row", text: "WATCHLIST EMPTY" })]));
        return;
      }
      entries.forEach((e) => {
        ui.watchlistBody.appendChild(el("tr", null, [
          el("td", { cls: "nowrap", text: e.doc_number }),
          el("td", { text: e.holder_name }),
          el("td", { text: e.nationality }),
          el("td", null, [el("span", { cls: "alert-" + e.alert_level, text: e.alert_level })]),
          el("td", { text: e.reason }),
          el("td", { cls: "nowrap", text: e.flagged_date }),
        ]));
      });
    } catch (err) {
      clear(ui.watchlistBody);
      ui.watchlistBody.appendChild(el("tr", null, [el("td", { colspan: 6, cls: "empty-row", text: "FAILED: " + err.message })]));
    }
  }

  function closeWatchlist() {
    hide(ui.watchlistModal);
    ui.btnWatchlist.focus();
  }

  ui.btnWatchlist.addEventListener("click", openWatchlist);
  ui.btnCloseModal.addEventListener("click", closeWatchlist);
  ui.watchlistModal.addEventListener("click", (e) => { if (e.target === ui.watchlistModal) closeWatchlist(); });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !ui.watchlistModal.classList.contains("hidden")) closeWatchlist();
  });

  window.addEventListener("beforeunload", () => {
    if (state.stream) state.stream.getTracks().forEach((t) => t.stop());
  });

  // ------------------------------------------------------------------ //
  // Boot
  // ------------------------------------------------------------------ //
  resetMatrix();
  tickClock();
  setInterval(tickClock, 1000);
  checkHealth();
  refreshLogs();
  setInterval(checkHealth, 60000);
})();
