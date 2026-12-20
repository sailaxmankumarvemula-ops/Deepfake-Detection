// Draws face boxes on top of an image or video. Boxes are smoothed between detections,
// "lock on" with a short tightening animation, and fade out when a face disappears.
import { clamp, easeOutCubic, lerp, reducedMotion } from "../lib/dom.js";

const cssColor = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim() || "#3fd8ff";
const rgba = (hex, alpha) => {
  const m = /^#?([0-9a-f]{6})$/i.exec(hex);
  if (!m) return hex;
  const n = parseInt(m[1], 16);
  return `rgba(${(n >> 16) & 255}, ${(n >> 8) & 255}, ${n & 255}, ${alpha})`;
};

export class Overlay {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.faces = [];
    this.raf = 0;
    this.w = 0; this.h = 0; this.dpr = 1;
    this.colors = {};
  }

  resize() {
    this.dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.w = this.canvas.clientWidth;
    this.h = this.canvas.clientHeight;
    this.canvas.width = Math.max(1, Math.round(this.w * this.dpr));
    this.canvas.height = Math.max(1, Math.round(this.h * this.dpr));
    this.draw();
  }

  clear() {
    this.faces = [];
    cancelAnimationFrame(this.raf);
    this.raf = 0;
    this.ctx.setTransform(1, 0, 0, 1, 0, 0);
    this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
  }

  /** `track` keeps existing boxes and glides them to the new positions (live video). */
  setResult(result, { track = false } = {}) {
    const now = performance.now();
    if (!track) this.faces = [];
    const free = new Set(this.faces.map((_, i) => i));
    for (const face of result.faces) {
      const target = { ...face.box };
      const cx = target.x + target.w / 2, cy = target.y + target.h / 2;
      let best = -1, bestDist = 0.2;
      free.forEach((i) => {
        const f = this.faces[i];
        const d = Math.hypot(f.target.x + f.target.w / 2 - cx, f.target.y + f.target.h / 2 - cy);
        if (d < bestDist) { best = i; bestDist = d; }
      });
      if (best >= 0) {
        free.delete(best);
        Object.assign(this.faces[best], { target, label: face.label, p: face.fake_probability, dying: false, fade: 1 });
      } else {
        this.faces.push({ cur: { ...target }, target, label: face.label, p: face.fake_probability, born: now, intro: 0, fade: 1, dying: false });
      }
    }
    free.forEach((i) => { this.faces[i].dying = true; });
    if (reducedMotion()) {
      this.faces = this.faces.filter((f) => !f.dying);
      this.faces.forEach((f) => { f.cur = { ...f.target }; f.intro = 1; });
      this.draw();
      return;
    }
    if (!this.raf) this.raf = requestAnimationFrame((t) => this.frame(t));
  }

  frame(now) {
    this.raf = 0;
    let busy = false;
    for (const f of this.faces) {
      for (const k of ["x", "y", "w", "h"]) {
        const d = f.target[k] - f.cur[k];
        if (Math.abs(d) > 0.0004) { f.cur[k] += d * 0.3; busy = true; } else f.cur[k] = f.target[k];
      }
      const age = clamp((now - f.born) / 520, 0, 1);
      f.intro = easeOutCubic(age);
      if (age < 1) busy = true;
      if (f.dying) { f.fade -= 0.09; busy = true; }
    }
    this.faces = this.faces.filter((f) => !(f.dying && f.fade <= 0));
    this.draw();
    if (busy) this.raf = requestAnimationFrame((t) => this.frame(t));
  }

  draw() {
    const { ctx, w, h, dpr } = this;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    for (const f of this.faces) {
      const color = this.colors[f.label] || (this.colors[f.label] = cssColor(`--${f.label}`));
      const alpha = clamp(f.fade, 0, 1) * clamp(f.intro * 1.4, 0, 1);
      const grow = lerp(0.14, 0, f.intro);
      let bw = f.cur.w * w, bh = f.cur.h * h;
      let x = f.cur.x * w - bw * grow, y = f.cur.y * h - bh * grow;
      bw *= 1 + grow * 2; bh *= 1 + grow * 2;

      ctx.globalAlpha = alpha;
      ctx.fillStyle = rgba(color, 0.08);
      ctx.fillRect(x, y, bw, bh);
      ctx.strokeStyle = rgba(color, 0.35);
      ctx.lineWidth = 1;
      ctx.strokeRect(x + 0.5, y + 0.5, bw, bh);

      const arm = clamp(Math.min(bw, bh) * 0.24, 12, 42);
      ctx.strokeStyle = color; ctx.lineWidth = 3; ctx.lineCap = "round"; ctx.lineJoin = "round";
      ctx.shadowColor = color; ctx.shadowBlur = 14;
      ctx.beginPath();
      [[x, y, 1, 1], [x + bw, y, -1, 1], [x, y + bh, 1, -1], [x + bw, y + bh, -1, -1]].forEach(([cx, cy, dx, dy]) => {
        ctx.moveTo(cx + dx * arm, cy); ctx.lineTo(cx, cy); ctx.lineTo(cx, cy + dy * arm);
      });
      ctx.stroke();
      ctx.shadowBlur = 0;

      this.pill(`${Math.round(f.p * 100)}% fake`, x, y, color);
    }
    ctx.globalAlpha = 1;
  }

  pill(text, x, y, color) {
    const { ctx, w, h } = this;
    ctx.font = "600 12px ui-monospace, SFMono-Regular, Consolas, monospace";
    ctx.textBaseline = "middle";
    const height = 26, width = ctx.measureText(text).width + 32;
    const px = clamp(x, 4, Math.max(4, w - width - 4));
    const py = clamp(y - height - 6 >= 4 ? y - height - 6 : y + 6, 4, Math.max(4, h - height - 4));
    ctx.fillStyle = "rgba(6, 7, 12, 0.82)";
    ctx.beginPath();
    if (ctx.roundRect) ctx.roundRect(px, py, width, height, 13); else ctx.rect(px, py, width, height);
    ctx.fill();
    ctx.strokeStyle = rgba(color, 0.7); ctx.lineWidth = 1; ctx.stroke();
    ctx.fillStyle = color;
    ctx.beginPath(); ctx.arc(px + 14, py + height / 2, 3.5, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = "#eef0f7";
    ctx.fillText(text, px + 25, py + height / 2 + 0.5);
  }
}
