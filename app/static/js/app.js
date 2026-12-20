(() => {
  "use strict";

  // ---- constants & helpers ---------------------------------------------------------
  const $ = (sel) => document.querySelector(sel);
  const shell = $(".shell");
  const API_URL = shell.dataset.api;
  const MAX_MB = Number(shell.dataset.maxMb);
  const ALLOWED_TYPES = new Set(["image/jpeg", "image/png", "image/webp", "image/bmp"]);
  const LIVE_INTERVAL_MS = 500;   // minimum time between live requests
  const LIVE_MAX_SIDE = 640;      // frames are downscaled before upload
  const SMOOTHING_WINDOW = 5;     // live verdict = mean of the last N frames

  const VERDICT_TEXT = { fake: "Likely fake", real: "Likely real", uncertain: "Inconclusive", no_face: "No face found" };
  const FACE_TEXT = { fake: "Fake", real: "Real", uncertain: "Uncertain" };

  const alertBox = $("#alert");
  const showError = (message) => { alertBox.textContent = message; alertBox.hidden = false; };
  const clearError = () => { alertBox.hidden = true; alertBox.textContent = ""; };

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  // Mirrors deepfake.pipeline.classify_probability (used to smooth the live verdict).
  function verdictFor(p, threshold, band) {
    if (p >= threshold + band) return "fake";
    if (p <= threshold - band) return "real";
    return "uncertain";
  }

  // ---- API -------------------------------------------------------------------------
  async function detect(blob, filename, signal) {
    const form = new FormData();
    form.append("file", blob, filename);
    let response;
    try {
      response = await fetch(API_URL, { method: "POST", body: form, signal });
    } catch (err) {
      if (err.name === "AbortError") throw err;
      throw new Error("Could not reach the server. Is it still running?");
    }
    let payload = null;
    try { payload = await response.json(); } catch { /* non-JSON error page */ }
    if (!response.ok || !payload || payload.ok !== true) {
      throw new Error((payload && payload.error) || `Request failed (${response.status}).`);
    }
    return payload;
  }

  // ---- rendering -------------------------------------------------------------------
  function renderLoading(container) {
    const row = el("div", "loading");
    row.append(el("span", "spinner"), el("span", "", "Analysing…"));
    container.replaceChildren(row);
  }

  function renderResult(container, result, opts = {}) {
    const overall = opts.overall || result.overall;
    const { threshold } = result.meta;
    const wrap = el("div");

    const verdict = el("div", "verdict");
    verdict.append(el("span", `chip ${overall.label}`, VERDICT_TEXT[overall.label]));
    if (overall.fake_probability !== null) {
      verdict.append(el("span", "verdict-p", `Fake probability ${Math.round(overall.fake_probability * 100)}%`));
    }
    wrap.append(verdict);

    if (overall.fake_probability !== null) {
      const meter = el("div", "meter");
      meter.style.setProperty("--c", `var(--${overall.label})`);
      const fill = el("div", "meter-fill");
      fill.style.width = `${Math.round(overall.fake_probability * 100)}%`;
      const tick = el("div", "meter-tick");
      tick.style.left = `${threshold * 100}%`;
      tick.title = `Decision threshold ${threshold.toFixed(2)}`;
      meter.append(fill, tick);
      const legend = el("div", "meter-legend");
      legend.append(el("span", "", "0% (real)"), el("span", "", "100% (fake)"));
      wrap.append(meter, legend);
    }

    if (overall.label === "no_face") {
      wrap.append(el("p", "note", "No face was found. Try a sharper, front-facing photo where the face is clearly visible and not too small."));
    } else if (overall.label === "uncertain") {
      wrap.append(el("p", "note", "The score is too close to the decision threshold to call either way."));
    }
    if (opts.smoothed > 1) {
      wrap.append(el("p", "note", `Verdict averaged over the last ${opts.smoothed} frames.`));
    }

    if (result.faces.length > 1) {
      const list = el("ol", "faces");
      result.faces.forEach((face, i) => {
        const item = el("li");
        item.append(el("span", "", `Face ${i + 1} · fake probability ${Math.round(face.fake_probability * 100)}%`));
        item.append(el("span", `chip small ${face.label}`, FACE_TEXT[face.label]));
        list.append(item);
      });
      wrap.append(list);
    }

    const m = result.meta;
    wrap.append(el("p", "note", `Analysed in ${Math.round(m.detect_ms + m.classify_ms)} ms · ${m.detector} detector · threshold ${m.threshold.toFixed(2)}`));
    container.replaceChildren(wrap);
  }

  function isLight(hex) {
    const m = /^#?([0-9a-f]{6})$/i.exec(hex);
    if (!m) return false;
    const n = parseInt(m[1], 16);
    const lum = 0.299 * ((n >> 16) & 255) + 0.587 * ((n >> 8) & 255) + 0.114 * (n & 255);
    return lum > 150;
  }

  // Boxes arrive normalised (0..1), so they stay correct at any displayed size.
  function drawOverlay(canvas, result) {
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth, h = canvas.clientHeight;
    canvas.width = Math.max(1, Math.round(w * dpr));
    canvas.height = Math.max(1, Math.round(h * dpr));
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    if (!result) return;

    const styles = getComputedStyle(document.documentElement);
    ctx.lineWidth = 3;
    ctx.font = "600 13px system-ui, sans-serif";
    ctx.textBaseline = "middle";
    for (const face of result.faces) {
      const color = styles.getPropertyValue(`--${face.label}`).trim() || "#3552d6";
      const { x, y, w: bw, h: bh } = face.box;
      const px = x * w, py = y * h;
      ctx.strokeStyle = color;
      ctx.strokeRect(px, py, bw * w, bh * h);

      const text = `${FACE_TEXT[face.label]} · ${Math.round(face.fake_probability * 100)}% fake`;
      const pillW = ctx.measureText(text).width + 12, pillH = 22;
      // Keep the label fully visible even for faces at the image edge.
      const pillX = Math.max(0, Math.min(px - 1.5, w - pillW));
      const pillY = Math.max(0, Math.min(py - pillH >= 0 ? py - pillH : py, h - pillH));
      ctx.fillStyle = color;
      ctx.fillRect(pillX, pillY, pillW, pillH);
      ctx.fillStyle = isLight(color) ? "#0b0f14" : "#ffffff";
      ctx.fillText(text, pillX + 6, pillY + pillH / 2);
    }
  }

  // ---- tabs ------------------------------------------------------------------------
  const tabs = [...document.querySelectorAll('[role="tab"]')];
  function selectTab(tab) {
    for (const t of tabs) {
      const selected = t === tab;
      t.setAttribute("aria-selected", String(selected));
      t.tabIndex = selected ? 0 : -1;
      document.getElementById(t.getAttribute("aria-controls")).hidden = !selected;
    }
    if (tab.id !== "tab-webcam") stopCamera();
    clearError();
    requestAnimationFrame(() => { redrawUpload(); redrawLive(); });
  }
  tabs.forEach((tab, i) => {
    tab.addEventListener("click", () => selectTab(tab));
    tab.addEventListener("keydown", (e) => {
      if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
      const next = tabs[(i + (e.key === "ArrowRight" ? 1 : tabs.length - 1)) % tabs.length];
      next.focus();
      selectTab(next);
    });
  });

  // ---- upload flow -----------------------------------------------------------------
  const fileInput = $("#file-input");
  const dropzone = $("#dropzone");
  const preview = $("#preview");
  const uploadStage = $("#upload-stage");
  const uploadOverlay = $("#upload-overlay");
  const uploadResult = $("#upload-result");
  const upload = { url: null, controller: null, result: null };

  const redrawUpload = () => drawOverlay(uploadOverlay, upload.result);

  async function analyseUpload(file) {
    const controller = new AbortController();
    upload.controller = controller;
    renderLoading(uploadResult);
    try {
      const result = await detect(file, file.name, controller.signal);
      upload.result = result;
      renderResult(uploadResult, result);
      redrawUpload();
    } catch (err) {
      if (err.name === "AbortError") return;
      uploadResult.replaceChildren();
      showError(err.message);
    }
  }

  function handleFile(file) {
    clearError();
    if (!file) return;
    if (!ALLOWED_TYPES.has(file.type)) {
      showError("Unsupported file type. Please choose a JPEG, PNG, WebP or BMP image (HEIC photos need converting first).");
      return;
    }
    if (file.size > MAX_MB * 1024 * 1024) {
      showError(`That file is ${(file.size / 1048576).toFixed(1)} MB; the limit is ${MAX_MB} MB.`);
      return;
    }
    if (upload.controller) upload.controller.abort();
    if (upload.url) URL.revokeObjectURL(upload.url);
    upload.url = URL.createObjectURL(file);
    upload.result = null;
    preview.src = upload.url;
    uploadStage.hidden = false;
    redrawUpload();
    analyseUpload(file);
  }

  fileInput.addEventListener("change", () => { handleFile(fileInput.files[0]); fileInput.value = ""; });
  ["dragenter", "dragover"].forEach((type) => dropzone.addEventListener(type, (e) => { e.preventDefault(); dropzone.classList.add("is-over"); }));
  ["dragleave", "drop"].forEach((type) => dropzone.addEventListener(type, () => dropzone.classList.remove("is-over")));
  dropzone.addEventListener("drop", (e) => { e.preventDefault(); handleFile(e.dataTransfer.files[0]); });
  preview.addEventListener("load", redrawUpload);
  new ResizeObserver(redrawUpload).observe(uploadStage);

  // ---- webcam flow -----------------------------------------------------------------
  const video = $("#video");
  const videoStage = $("#video-stage");
  const videoOverlay = $("#video-overlay");
  const videoEmpty = $("#video-empty");
  const liveResult = $("#live-result");
  const camToggle = $("#cam-toggle");
  const camSnap = $("#cam-snap");
  const liveToggle = $("#live-toggle");
  const live = { stream: null, timer: null, controller: null, busy: false, history: [], last: null, errors: 0 };
  const captureCanvas = document.createElement("canvas");

  const redrawLive = () => drawOverlay(videoOverlay, live.last);
  new ResizeObserver(redrawLive).observe(videoStage);

  function cameraErrorMessage(err) {
    switch (err && err.name) {
      case "NotAllowedError":
      case "SecurityError": return "Camera access was blocked. Allow camera permission for this site in your browser and try again.";
      case "NotFoundError":
      case "OverconstrainedError": return "No camera was found on this device.";
      case "NotReadableError": return "The camera is being used by another application.";
      default: return `Could not start the camera: ${(err && err.message) || err}`;
    }
  }

  async function startCamera() {
    clearError();
    if (!window.isSecureContext || !navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showError("Camera access needs a secure connection: use HTTPS, or open the app at http://localhost.");
      return;
    }
    camToggle.disabled = true;
    try {
      live.stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } },
        audio: false,
      });
      video.srcObject = live.stream;
      await video.play();
      if (video.videoWidth) videoStage.style.setProperty("--ar", `${video.videoWidth} / ${video.videoHeight}`);
      videoEmpty.hidden = true;
      camToggle.textContent = "Stop camera";
      camSnap.disabled = false;
      live.history = [];
      if (liveToggle.checked) scheduleLive(0);
    } catch (err) {
      stopCamera();
      showError(cameraErrorMessage(err));
    } finally {
      camToggle.disabled = false;
    }
  }

  function stopCamera() {
    clearTimeout(live.timer);
    if (live.controller) live.controller.abort();
    if (live.stream) live.stream.getTracks().forEach((t) => t.stop());
    live.stream = null; live.busy = false; live.history = []; live.last = null; live.errors = 0;
    video.srcObject = null;
    videoEmpty.hidden = false;
    camToggle.textContent = "Start camera";
    camSnap.disabled = true;
    liveResult.replaceChildren();
    redrawLive();
  }

  function captureFrame() {
    const vw = video.videoWidth, vh = video.videoHeight;
    if (!vw || !vh) return Promise.resolve(null);
    const scale = Math.min(1, LIVE_MAX_SIDE / Math.max(vw, vh));
    captureCanvas.width = Math.round(vw * scale);
    captureCanvas.height = Math.round(vh * scale);
    captureCanvas.getContext("2d").drawImage(video, 0, 0, captureCanvas.width, captureCanvas.height);
    return new Promise((resolve) => captureCanvas.toBlob(resolve, "image/jpeg", 0.85));
  }

  function renderLive(result) {
    live.last = result;
    drawOverlay(videoOverlay, result);
    const p = result.overall.fake_probability;
    if (p === null) {
      live.history = [];
      renderResult(liveResult, result);
      return;
    }
    live.history.push(p);
    if (live.history.length > SMOOTHING_WINDOW) live.history.shift();
    const mean = live.history.reduce((a, b) => a + b, 0) / live.history.length;
    const { threshold, uncertain_band: band } = result.meta;
    renderResult(liveResult, result, {
      overall: { label: verdictFor(mean, threshold, band), fake_probability: mean },
      smoothed: live.history.length,
    });
  }

  // Analyses one frame; resolves to true only if a result was rendered.
  async function analyseFrame() {
    if (!live.stream || live.busy) return false;
    live.busy = true;
    const controller = new AbortController();
    live.controller = controller;
    try {
      const blob = await captureFrame();
      if (!blob) return false;
      const result = await detect(blob, "frame.jpg", controller.signal);
      if (!live.stream) return false;          // camera was stopped meanwhile
      clearError();
      renderLive(result);
      live.errors = 0;
      return true;
    } catch (err) {
      if (err.name === "AbortError") return false;
      live.errors += 1;
      showError(err.message);
      return false;
    } finally {
      live.busy = false;
    }
  }

  function scheduleLive(delay) {
    clearTimeout(live.timer);
    live.timer = setTimeout(liveTick, delay);
  }

  async function liveTick() {
    if (!live.stream || !liveToggle.checked) return;
    if (document.hidden) { scheduleLive(1000); return; }   // don't burn CPU in background tabs
    const started = performance.now();
    await analyseFrame();
    if (!live.stream || !liveToggle.checked) return;
    const backoff = Math.min(5000, live.errors * 1000);    // slow down after failures
    scheduleLive(Math.max(backoff, LIVE_INTERVAL_MS - (performance.now() - started)));
  }

  camToggle.addEventListener("click", () => (live.stream ? stopCamera() : startCamera()));
  camSnap.addEventListener("click", async () => {
    if (live.busy) return;                       // a live request is already in flight
    clearTimeout(live.timer);
    renderLoading(liveResult);
    if (!(await analyseFrame()) && live.stream) liveResult.replaceChildren();
    if (live.stream && liveToggle.checked) scheduleLive(LIVE_INTERVAL_MS);
  });
  liveToggle.addEventListener("change", () => {
    if (liveToggle.checked && live.stream) scheduleLive(0);
    else clearTimeout(live.timer);
  });
  window.addEventListener("pagehide", stopCamera);
})();
