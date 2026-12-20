// Animated 270° gauge: shows the fake probability against the model's real decision zones.
import { clamp, el, reducedMotion, tween } from "../lib/dom.js";

const NS = "http://www.w3.org/2000/svg";
const R = 88, CX = 110, CY = 110;
const C = 2 * Math.PI * R;
const ARC = 0.75 * C;

const svg = (tag, attrs = {}) => {
  const node = document.createElementNS(NS, tag);
  Object.entries(attrs).forEach(([k, v]) => node.setAttribute(k, String(v)));
  return node;
};

export function createGauge(host, { threshold = 0.5, band = 0.1 } = {}) {
  const rotate = `rotate(135 ${CX} ${CY})`;   // start the arc at the bottom-left, gap at the bottom
  const root = svg("svg", { viewBox: "0 0 220 220", "aria-hidden": "true" });
  const reticle = svg("circle", { class: "g-reticle", cx: CX, cy: CY, r: 106 });
  const zones = ["real", "unc", "fake"].map((name) => svg("circle", { class: `g-zone ${name}`, cx: CX, cy: CY, r: R, transform: rotate }));
  const glow = svg("circle", { class: "g-glow", cx: CX, cy: CY, r: R, transform: rotate });   // soft halo without CSS filters
  const value = svg("circle", { class: "g-value", cx: CX, cy: CY, r: R, transform: rotate });
  const tick = svg("line", { class: "g-tick", x1: CX + R - 15, y1: CY, x2: CX + R + 15, y2: CY });
  const halo = svg("circle", { class: "g-halo", r: 15 });
  const knob = svg("circle", { class: "g-knob", r: 7 });
  root.append(reticle, ...zones, glow, value, tick, halo, knob);

  const num = el("div", "g-num");
  const numText = document.createTextNode("—");
  const unit = el("small", "", "");
  num.append(numText, unit);
  const caption = el("div", "g-cap", "Awaiting an image");
  const center = el("div", "g-center");
  center.append(num, caption);
  host.replaceChildren(root, center);
  host.dataset.state = "idle";

  let current = 0, cancel = () => {}, flicker = 0;

  const setZone = (node, start, length) => {
    node.style.strokeDasharray = `${Math.max(0, length)} ${C}`;
    node.style.strokeDashoffset = String(-start);
  };
  const layout = (t, b) => {
    const lo = clamp(t - b, 0, 1), hi = clamp(t + b, 0, 1);
    setZone(zones[0], 0, ARC * lo);
    setZone(zones[1], ARC * lo, ARC * (hi - lo));
    setZone(zones[2], ARC * hi, ARC * (1 - hi));
    tick.setAttribute("transform", `rotate(${135 + 270 * t} ${CX} ${CY})`);
  };
  const drawValue = (v) => {
    const dash = `${Math.max(0.01, ARC * v)} ${C}`;
    value.style.strokeDasharray = dash;
    glow.style.strokeDasharray = dash;
    const angle = ((135 + 270 * v) * Math.PI) / 180;
    const x = String(CX + R * Math.cos(angle)), y = String(CY + R * Math.sin(angle));
    knob.setAttribute("cx", x); knob.setAttribute("cy", y);
    halo.setAttribute("cx", x); halo.setAttribute("cy", y);
    numText.nodeValue = String(Math.round(v * 100));
    unit.textContent = "%";
  };
  const showArc = (visible) => {
    value.style.opacity = glow.style.opacity = knob.style.opacity = halo.style.opacity = visible ? "" : "0";
  };
  const stopFlicker = () => { clearInterval(flicker); flicker = 0; };

  layout(threshold, band);
  showArc(false);

  return {
    setThresholds(t, b) { layout(t, b); },
    idle(text = "Awaiting an image") {
      cancel(); stopFlicker(); current = 0;
      host.dataset.state = "idle"; showArc(false);
      numText.nodeValue = "—"; unit.textContent = ""; caption.textContent = text;
    },
    scanning() {
      cancel(); stopFlicker(); current = 0;
      host.dataset.state = "scanning"; showArc(false);
      caption.textContent = "Scanning…";
      unit.textContent = "";
      if (reducedMotion()) { numText.nodeValue = "…"; return; }
      flicker = setInterval(() => { numText.nodeValue = String(10 + Math.floor(Math.random() * 90)); }, 70);
    },
    /** probability 0..1, label: real | fake | uncertain. Animates from the previous value. */
    show(probability, label, { duration = 900 } = {}) {
      cancel(); stopFlicker();
      host.dataset.state = "done";
      host.style.setProperty("--vc", `var(--${label})`);
      showArc(true);
      caption.textContent = "fake probability";
      const from = current;
      cancel = tween({ from, to: probability, duration, onUpdate: (v) => { current = v; drawValue(v); } });
    },
    /** A result with no score (e.g. no face found). */
    none(text) {
      cancel(); stopFlicker(); current = 0;
      host.dataset.state = "idle"; showArc(false);
      host.style.setProperty("--vc", "var(--no_face)");
      numText.nodeValue = "—"; unit.textContent = ""; caption.textContent = text;
    },
  };
}
