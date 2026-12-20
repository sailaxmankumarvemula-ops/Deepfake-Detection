// The analyzer: image upload and live webcam, wired to the viewfinder overlay and the result rail.
import { $, $$, el, reducedMotion } from "../lib/dom.js";
import { createGauge } from "../ui/gauge.js";
import { toast, clearToasts } from "../ui/toast.js";
import { FACE_TEXT, VERDICT_BLURB, VERDICT_TEXT, verdictFor } from "../lib/verdict.js";
import { detect } from "./api.js";
import { Overlay } from "./overlay.js";

const ALLOWED_TYPES = new Set(["image/jpeg", "image/png", "image/webp", "image/bmp"]);
const LIVE_INTERVAL_MS = 500;   // minimum gap between live requests
const LIVE_MAX_SIDE = 640;      // frames are downscaled before upload
const SMOOTHING_WINDOW = 5;     // live verdict = mean of the last few frames
const MIN_SCAN_MS = 650;        // let the scan animation read as a deliberate beat for one-off uploads

const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

export function initScanner(boot) {
  const scope = $("#scope");
  const threshold = boot.model ? boot.model.threshold : 0.5;
  const band = boot.model ? boot.model.band : 0.1;
  const maxBytes = boot.maxUploadMb * 1024 * 1024;
  const gauge = createGauge($("#gauge"), { threshold, band });

  const rail = {
    chip: $("#verdict-chip"), text: $("#verdict-text"), faces: $("#face-list"), status: $("#scope-status"),
    detect: $("#t-detect"), classify: $("#t-classify"), count: $("#t-faces"), threshold: $("#t-threshold"),
  };

  // ---- shared state rendering --------------------------------------------------------------
  function setState(state, label = "") {
    scope.dataset.state = state;
    scope.dataset.verdict = label;
    if (label) scope.style.setProperty("--vc", `var(--${label})`); else scope.style.removeProperty("--vc");
  }
  function setChip(label, text) {
    rail.chip.dataset.label = label;
    rail.chip.textContent = text;
    rail.chip.classList.remove("pop");
    void rail.chip.offsetWidth;   // restart the animation
    rail.chip.classList.add("pop");
  }
  function resetTelemetry() {
    rail.detect.textContent = rail.classify.textContent = rail.count.textContent = "—";
    rail.faces.replaceChildren();
  }
  function renderIdle(status = "Ready") {
    gauge.idle(mode === 1 ? "Start the camera" : "Awaiting an image");
    setState("idle");
    setChip("idle", "Waiting");
    rail.text.textContent = VERDICT_BLURB.idle;
    rail.status.textContent = status;
    resetTelemetry();
  }
  function renderScanning() {
    gauge.scanning();
    setState("scanning");
    setChip("scanning", "Scanning");
    rail.text.textContent = VERDICT_BLURB.scanning;
    rail.status.textContent = "Scanning…";
    rail.faces.replaceChildren();
  }
  function renderFaces(faces) {
    rail.faces.replaceChildren();
    if (faces.length < 2) return;   // a single face is already shown by the gauge
    faces.forEach((face, i) => {
      const row = el("li");
      row.style.setProperty("--c", `var(--${face.label})`);
      const bar = el("div", "bar");
      const fill = el("i");
      bar.append(fill);
      const chip = el("span", "chip small", FACE_TEXT[face.label]);
      chip.dataset.label = face.label;
      row.append(el("span", "idx mono", `#${i + 1}`), bar, el("span", "mono", `${Math.round(face.fake_probability * 100)}%`), chip);
      rail.faces.append(row);
      requestAnimationFrame(() => requestAnimationFrame(() => fill.style.setProperty("--w", `${face.fake_probability * 100}%`)));
    });
  }
  function renderResult(result, { overall = result.overall, live = false } = {}) {
    const label = overall.label;
    gauge.setThresholds(result.meta.threshold, result.meta.uncertain_band);
    setState("done", label);
    if (rail.chip.dataset.label !== label) setChip(label, VERDICT_TEXT[label]);
    rail.text.textContent = VERDICT_BLURB[label];
    if (overall.fake_probability === null) gauge.none("No face found");
    else gauge.show(overall.fake_probability, label, { duration: live ? 320 : 950 });
    renderFaces(result.faces);
    rail.detect.textContent = `${result.meta.detect_ms.toFixed(0)} ms`;
    rail.classify.textContent = `${result.meta.classify_ms.toFixed(0)} ms`;
    rail.count.textContent = String(result.faces.length);
    rail.threshold.textContent = result.meta.threshold.toFixed(2);
    const n = result.faces.length;
    rail.status.textContent = `${live ? "Live" : "Done"} · ${n} ${n === 1 ? "face" : "faces"}`;
  }
  function showError(message) {
    toast(message);
    rail.status.textContent = "Needs attention";
  }

  // ---- modes (tabs) ------------------------------------------------------------------------
  let mode = 0;   // 0 = image, 1 = webcam
  const seg = $("#seg");
  const tabs = $$('[role="tab"]', seg);
  function selectMode(index) {
    if (index === mode) return;
    mode = index;
    tabs.forEach((tab, i) => {
      const on = i === index;
      tab.setAttribute("aria-selected", String(on));
      tab.tabIndex = on ? 0 : -1;
      $(`#${tab.getAttribute("aria-controls")}`).hidden = !on;
    });
    seg.dataset.index = String(index);
    clearToasts();
    if (index === 1) { renderIdle(); }
    else {
      stopCamera(false);
      if (upload.result) { renderResult(upload.result); } else renderIdle();
    }
    requestAnimationFrame(() => { uploadOverlay.resize(); videoOverlay.resize(); });
  }
  tabs.forEach((tab, i) => {
    tab.addEventListener("click", () => selectMode(i));
    tab.addEventListener("keydown", (e) => {
      if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
      const next = (i + (e.key === "ArrowRight" ? 1 : tabs.length - 1)) % tabs.length;
      tabs[next].focus();
      selectMode(next);
    });
  });
  $$("[data-go]").forEach((link) => link.addEventListener("click", () => selectMode(link.dataset.go === "webcam" ? 1 : 0)));

  // ---- image upload ------------------------------------------------------------------------
  const vfUpload = $("#vf-upload");
  const dropzone = $("#dropzone");
  const fileInput = $("#file-input");
  const preview = $("#preview");
  const uploadFrame = $("#upload-frame");
  const uploadToolbar = $("#upload-toolbar");
  const uploadOverlay = new Overlay($("#upload-overlay"));
  const upload = { url: null, controller: null, result: null };

  function showUpload(has) {
    uploadFrame.hidden = !has;
    uploadToolbar.hidden = !has;
    dropzone.hidden = has;
  }
  function resetUpload() {
    if (upload.controller) upload.controller.abort();
    if (upload.url) URL.revokeObjectURL(upload.url);
    Object.assign(upload, { url: null, controller: null, result: null });
    preview.removeAttribute("src");
    uploadOverlay.clear();
    showUpload(false);
    renderIdle();
  }

  async function handleFile(file) {
    if (!file) return;
    if (!ALLOWED_TYPES.has(file.type)) {
      showError("That file type isn't supported. Choose a JPEG, PNG, WebP or BMP image (HEIC photos need converting first).");
      return;
    }
    if (file.size > maxBytes) {
      showError(`That file is ${(file.size / 1048576).toFixed(1)} MB and the limit is ${boot.maxUploadMb} MB. Try a smaller or more compressed copy.`);
      return;
    }
    clearToasts();
    if (upload.controller) upload.controller.abort();
    if (upload.url) URL.revokeObjectURL(upload.url);
    const controller = new AbortController();
    Object.assign(upload, { url: URL.createObjectURL(file), controller, result: null });
    preview.src = upload.url;
    showUpload(true);
    uploadOverlay.clear();
    renderScanning();
    try {
      const [result] = await Promise.all([
        detect(file, file.name || "image", controller.signal),
        reducedMotion() ? Promise.resolve() : wait(MIN_SCAN_MS),
        preview.decode().catch(() => {}),
      ]);
      if (controller.signal.aborted) return;
      upload.result = result;
      uploadOverlay.resize();
      uploadOverlay.setResult(result);
      renderResult(result);
    } catch (err) {
      if (err.name === "AbortError") return;
      renderIdle("Needs attention");
      showError(err.message);
    }
  }

  fileInput.addEventListener("change", () => { handleFile(fileInput.files[0]); fileInput.value = ""; });
  $("#upload-replace").addEventListener("click", () => fileInput.click());
  $("#upload-clear").addEventListener("click", resetUpload);
  ["dragenter", "dragover"].forEach((type) => vfUpload.addEventListener(type, (e) => { e.preventDefault(); vfUpload.classList.add("is-over"); }));
  ["dragleave", "drop"].forEach((type) => vfUpload.addEventListener(type, () => vfUpload.classList.remove("is-over")));
  vfUpload.addEventListener("drop", (e) => { e.preventDefault(); handleFile(e.dataTransfer.files[0]); });
  document.addEventListener("paste", (e) => {
    if (mode !== 0 || /^(INPUT|TEXTAREA)$/.test(e.target.tagName)) return;
    const item = [...(e.clipboardData ? e.clipboardData.items : [])].find((i) => i.type.startsWith("image/"));
    if (item) { e.preventDefault(); handleFile(item.getAsFile()); }
  });
  new ResizeObserver(() => uploadOverlay.resize()).observe(uploadFrame);

  // ---- live webcam -------------------------------------------------------------------------
  const camIdle = $("#cam-idle");
  const videoFrame = $("#video-frame");
  const video = $("#video");
  const webcamToolbar = $("#webcam-toolbar");
  const videoOverlay = new Overlay($("#video-overlay"));
  const liveToggle = $("#live-toggle");
  const camSnap = $("#cam-snap");
  const live = { stream: null, timer: 0, controller: null, busy: false, history: [], errors: 0 };
  const captureCanvas = document.createElement("canvas");

  new ResizeObserver(() => videoOverlay.resize()).observe(videoFrame);

  function cameraMessage(err) {
    switch (err && err.name) {
      case "NotAllowedError":
      case "SecurityError": return "Camera access was blocked. Allow the camera for this site in your browser's address bar, then start again.";
      case "NotFoundError":
      case "OverconstrainedError": return "No camera was found on this device. Plug one in or use the Image tab.";
      case "NotReadableError": return "Another app is using the camera. Close it and start again.";
      default: return `The camera couldn't start: ${(err && err.message) || err}`;
    }
  }

  async function startCamera() {
    clearToasts();
    if (!window.isSecureContext || !navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showError("Browsers only allow camera access on HTTPS or localhost. Open the app at http://localhost:5000 or serve it over HTTPS.");
      return;
    }
    const startButton = $("#cam-start");
    startButton.disabled = true;
    try {
      live.stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } }, audio: false });
      video.srcObject = live.stream;
      await video.play();
      if (video.videoWidth) videoFrame.style.setProperty("--ar", (video.videoWidth / video.videoHeight).toFixed(4));
      camIdle.hidden = true;
      videoFrame.hidden = false;
      webcamToolbar.hidden = false;
      scope.dataset.live = "true";
      live.history = [];
      renderScanning();
      videoOverlay.resize();
      if (liveToggle.checked) scheduleLive(250);
    } catch (err) {
      stopCamera(false);
      showError(cameraMessage(err));
    } finally {
      startButton.disabled = false;
    }
  }

  function stopCamera(rerender = true) {
    clearTimeout(live.timer);
    if (live.controller) live.controller.abort();
    if (live.stream) live.stream.getTracks().forEach((t) => t.stop());
    Object.assign(live, { stream: null, busy: false, history: [], errors: 0, controller: null });
    video.srcObject = null;
    videoFrame.hidden = true;
    webcamToolbar.hidden = true;
    camIdle.hidden = false;
    delete scope.dataset.live;
    videoOverlay.clear();
    if (rerender && mode === 1) renderIdle();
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
    videoOverlay.setResult(result, { track: true });
    const p = result.overall.fake_probability;
    if (p === null) { live.history = []; renderResult(result, { live: true }); return; }
    live.history.push(p);
    if (live.history.length > SMOOTHING_WINDOW) live.history.shift();
    const mean = live.history.reduce((a, b) => a + b, 0) / live.history.length;
    const smoothed = { label: verdictFor(mean, result.meta.threshold, result.meta.uncertain_band), fake_probability: mean };
    renderResult(result, { overall: smoothed, live: true });
  }

  // Resolves true only when a result was rendered.
  async function analyseFrame() {
    if (!live.stream || live.busy) return false;
    live.busy = true;
    const controller = (live.controller = new AbortController());
    try {
      const blob = await captureFrame();
      if (!blob) return false;
      const result = await detect(blob, "frame.jpg", controller.signal);
      if (!live.stream) return false;
      clearToasts();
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
    if (document.hidden) { scheduleLive(1000); return; }   // don't burn CPU in a background tab
    const started = performance.now();
    await analyseFrame();
    if (!live.stream || !liveToggle.checked) return;
    const backoff = Math.min(5000, live.errors * 1000);    // slow down after failures
    scheduleLive(Math.max(backoff, LIVE_INTERVAL_MS - (performance.now() - started)));
  }

  $("#cam-start").addEventListener("click", startCamera);
  $("#cam-stop").addEventListener("click", () => stopCamera());
  camSnap.addEventListener("click", async () => {
    if (live.busy) return;
    clearTimeout(live.timer);
    renderScanning();
    const ok = await analyseFrame();
    if (!ok && live.stream && live.history.length === 0) renderIdle("Needs attention");
    if (live.stream && liveToggle.checked) scheduleLive(LIVE_INTERVAL_MS);
  });
  liveToggle.addEventListener("change", () => {
    if (liveToggle.checked && live.stream) scheduleLive(0); else clearTimeout(live.timer);
  });
  window.addEventListener("pagehide", () => stopCamera(false));

  // ---- engine offline ----------------------------------------------------------------------
  if (!boot.ready) {
    scope.classList.add("is-offline");
    $(".scope-main").setAttribute("inert", "");
    setChip("idle", "Offline");
    rail.text.textContent = boot.error || "The model isn't loaded yet.";
    rail.status.textContent = "Engine offline";
  } else {
    renderIdle();
  }

  return { selectMode };
}
