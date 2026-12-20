// Hero visual: a 3D point-cloud head that assembles on load, is swept by a scan plane, then
// "locks on" with landmarks and corner brackets. Pure canvas 2D; purely illustrative (no real data).
import { clamp, easeOutCubic, lerp, reducedMotion, watchVisible } from "../lib/dom.js";

const CYCLE = 7.5;            // seconds per scan + lock loop
const SCAN_PORTION = 0.5;     // first half of the loop is the scan sweep

function shape(sx, sy, sz) {
  // Turn a point on the unit sphere into a head: slimmer sides, tapered jaw, nose, brow, eye sockets, mouth.
  let x = sx * 0.72, y = sy, z = sz * 0.8;
  if (y < -0.1) { const k = 1 - 0.34 * clamp((-y - 0.1) / 0.9, 0, 1); x *= k; z *= k; }
  if (z > 0) {
    z += 0.17 * Math.exp(-((x * x) / 0.011 + ((y + 0.04) ** 2) / 0.05));
    z += 0.05 * Math.exp(-((y - 0.3) ** 2) / 0.01) * clamp(1 - Math.abs(x) * 1.2, 0, 1);
    for (const s of [-1, 1]) z -= 0.07 * Math.exp(-(((x - s * 0.27) ** 2) / 0.018 + ((y - 0.2) ** 2) / 0.011));
    z -= 0.045 * Math.exp(-((x * x) / 0.05 + ((y + 0.43) ** 2) / 0.004));
  }
  return { x, y, z };
}

function buildPoints(count) {
  const pts = [];
  const golden = Math.PI * (3 - Math.sqrt(5));
  for (let i = 0; i < count; i++) {
    const y = 1 - (i / (count - 1)) * 2;
    const r = Math.sqrt(Math.max(0, 1 - y * y));
    const th = golden * i;
    const p = shape(Math.cos(th) * r, y, Math.sin(th) * r);
    p.ox = (Math.random() - 0.5) * 3; p.oy = (Math.random() - 0.5) * 3; p.oz = (Math.random() - 0.5) * 3;
    pts.push(p);
  }
  return pts;
}

function buildEdges(pts, k = 3) {
  const seen = new Set(), edges = [];
  for (let i = 0; i < pts.length; i++) {
    const near = [];
    for (let j = 0; j < pts.length; j++) {
      if (j === i) continue;
      const dx = pts[i].x - pts[j].x, dy = pts[i].y - pts[j].y, dz = pts[i].z - pts[j].z;
      near.push([dx * dx + dy * dy + dz * dz, j]);
    }
    near.sort((a, b) => a[0] - b[0]);
    for (let n = 0; n < k; n++) {
      const j = near[n][1];
      const key = i < j ? i * pts.length + j : j * pts.length + i;
      if (!seen.has(key)) { seen.add(key); edges.push([i, j]); }
    }
  }
  return edges;
}

function landmarkOnSphere(sx, sy) {
  const sz = Math.sqrt(Math.max(0, 1 - sx * sx - sy * sy));
  return shape(sx, sy, sz);
}

export function initLens(canvas, pointerHost) {
  const ctx = canvas.getContext("2d");
  const pts = buildPoints(760);
  const edges = buildEdges(pts, 3);
  const landmarks = [[-0.42, 0.2], [0.42, 0.2], [0, -0.02], [-0.3, -0.43], [0.3, -0.43], [0, -0.86], [-0.7, 0.1], [0.7, 0.1]].map(([x, y]) => landmarkOnSphere(x, y));
  const px = new Float32Array(pts.length), py = new Float32Array(pts.length), pz = new Float32Array(pts.length);
  const buckets = [[], [], [], []];
  const state = { yaw: 0, pitch: 0, ty: 0, tp: 0, w: 0, h: 0, dpr: 1 };
  let visible = true, raf = 0, t0 = performance.now();

  const resize = () => {
    state.dpr = Math.min(window.devicePixelRatio || 1, 2);
    state.w = canvas.clientWidth; state.h = canvas.clientHeight;
    canvas.width = Math.max(1, Math.round(state.w * state.dpr));
    canvas.height = Math.max(1, Math.round(state.h * state.dpr));
  };

  function project(x, y, z, cx, cy, scale) {
    const cyaw = Math.cos(state.yaw), syaw = Math.sin(state.yaw), cp = Math.cos(state.pitch), sp = Math.sin(state.pitch);
    const X = x * cyaw + z * syaw;
    let Z = -x * syaw + z * cyaw;
    const Y = y * cp - Z * sp;
    Z = y * sp + Z * cp;
    const persp = 3.6 / (3.6 - Z);
    return [cx + X * scale * persp, cy - Y * scale * persp, Z];
  }

  function draw(now) {
    const t = (now - t0) / 1000;
    const { w, h, dpr } = state;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const cx = w / 2, cy = h * 0.47, scale = Math.min(w, h) * 0.405;

    const assemble = easeOutCubic(clamp(t / 2.2, 0, 1));
    state.yaw = lerp(state.yaw, state.ty + Math.sin(t * 0.55) * 0.32, 0.07);
    state.pitch = lerp(state.pitch, state.tp, 0.07);

    const tc = t - 2.0;                                     // the scan loop starts once the head has assembled
    const phase = tc > 0 ? (tc % CYCLE) / CYCLE : -1;
    const scanning = phase >= 0 && phase < SCAN_PORTION;
    const scanY = 1.2 - (phase / SCAN_PORTION) * 2.5;       // sweeps from above the crown to below the chin
    const lock = clamp((phase - SCAN_PORTION - 0.04) / 0.18, 0, 1) * (1 - clamp((phase - 0.94) / 0.06, 0, 1));

    let minX = 1e9, minY = 1e9, maxX = -1e9, maxY = -1e9;
    for (let i = 0; i < pts.length; i++) {
      const p = pts[i];
      const [sx, sy, sz] = project(lerp(p.ox, p.x, assemble), lerp(p.oy, p.y, assemble), lerp(p.oz, p.z, assemble), cx, cy, scale);
      px[i] = sx; py[i] = sy; pz[i] = sz;
      if (assemble > 0.98) { if (sx < minX) minX = sx; if (sx > maxX) maxX = sx; if (sy < minY) minY = sy; if (sy > maxY) maxY = sy; }
    }
    const scanned = (i) => (phase < 0 ? false : scanning ? pts[i].y > scanY : true);

    // edges, bucketed by (scanned? front?)
    buckets.forEach((b) => (b.length = 0));
    for (let e = 0; e < edges.length; e++) {
      const [i, j] = edges[e];
      const front = pz[i] + pz[j] > -0.1;
      const done = scanned(i) && scanned(j);
      buckets[(done ? 0 : 2) + (front ? 0 : 1)].push(e);
    }
    const edgeStyle = [["rgba(63,216,255,0.34)", 0.9], ["rgba(63,216,255,0.07)", 0.6], ["rgba(127,107,255,0.22)", 0.8], ["rgba(127,107,255,0.05)", 0.6]];
    buckets.forEach((list, b) => {
      ctx.strokeStyle = edgeStyle[b][0]; ctx.lineWidth = edgeStyle[b][1];
      ctx.beginPath();
      for (const e of list) { const [i, j] = edges[e]; ctx.moveTo(px[i], py[i]); ctx.lineTo(px[j], py[j]); }
      ctx.stroke();
    });

    // points
    for (let i = 0; i < pts.length; i++) {
      const front = pz[i] > -0.05;
      const near = scanning && Math.abs(pts[i].y - scanY) < 0.07;
      const done = scanned(i);
      if (near) ctx.fillStyle = "rgba(235,252,255,0.98)";
      else if (done) ctx.fillStyle = front ? "rgba(90,225,255,0.9)" : "rgba(90,225,255,0.22)";
      else ctx.fillStyle = front ? "rgba(160,150,255,0.75)" : "rgba(160,150,255,0.18)";
      const s = near ? 3.2 : front ? 2 + pz[i] * 0.8 : 1.3;
      ctx.fillRect(px[i] - s / 2, py[i] - s / 2, s, s);
    }

    // scan plane highlight
    if (scanning) {
      const ly = project(0, scanY, 0, cx, cy, scale)[1];
      const grad = ctx.createLinearGradient(cx - scale * 1.1, 0, cx + scale * 1.1, 0);
      grad.addColorStop(0, "rgba(63,216,255,0)"); grad.addColorStop(0.5, "rgba(63,216,255,0.9)"); grad.addColorStop(1, "rgba(63,216,255,0)");
      ctx.fillStyle = grad;
      ctx.fillRect(cx - scale * 1.1, ly - 1, scale * 2.2, 2);
    }

    // lock-on: landmarks, brackets, readout
    if (lock > 0.01 && assemble > 0.98) {
      ctx.lineWidth = 1.4;
      landmarks.forEach((m, n) => {
        const [mx, my, mz] = project(m.x, m.y, m.z, cx, cy, scale);
        if (mz < -0.1) return;
        const r = 5 + 3 * Math.sin(t * 4 + n);
        ctx.strokeStyle = `rgba(63,216,255,${(0.9 * lock).toFixed(3)})`;
        ctx.beginPath(); ctx.arc(mx, my, r * lock, 0, Math.PI * 2); ctx.stroke();
        ctx.fillStyle = `rgba(255,255,255,${(0.95 * lock).toFixed(3)})`;
        ctx.fillRect(mx - 1.5, my - 1.5, 3, 3);
      });
      const pad = lerp(46, 16, easeOutCubic(lock));
      const bx = minX - pad, by = minY - pad, bw = maxX - minX + pad * 2, bh = maxY - minY + pad * 2;
      const arm = Math.min(bw, bh) * 0.16;
      ctx.strokeStyle = `rgba(63,216,255,${lock.toFixed(3)})`; ctx.lineWidth = 2.2; ctx.shadowColor = "rgba(63,216,255,0.8)"; ctx.shadowBlur = 12;
      ctx.beginPath();
      [[bx, by, 1, 1], [bx + bw, by, -1, 1], [bx, by + bh, 1, -1], [bx + bw, by + bh, -1, -1]].forEach(([x, y, dx, dy]) => {
        ctx.moveTo(x + dx * arm, y); ctx.lineTo(x, y); ctx.lineTo(x, y + dy * arm);
      });
      ctx.stroke();
      ctx.shadowBlur = 0;
      ctx.font = "600 11px ui-monospace, SFMono-Regular, Consolas, monospace";
      ctx.textBaseline = "bottom";
      const label = "FACE 01 · LOCKED";
      const tw = ctx.measureText(label).width + 14;
      ctx.fillStyle = `rgba(6,7,12,${(0.85 * lock).toFixed(3)})`; ctx.fillRect(bx, by - 22, tw, 20);
      ctx.fillStyle = `rgba(63,216,255,${lock.toFixed(3)})`; ctx.fillText(label, bx + 7, by - 6);
    } else if (scanning && assemble > 0.98) {
      ctx.font = "600 11px ui-monospace, SFMono-Regular, Consolas, monospace";
      ctx.fillStyle = "rgba(63,216,255,0.85)";
      ctx.textBaseline = "top";
      ctx.fillText(`SCANNING ${String(Math.round(clamp((phase / SCAN_PORTION), 0, 1) * 100)).padStart(3, "0")}%`, 14, 14);
    }
  }

  const loop = (now) => { raf = 0; if (visible && !document.hidden) { draw(now); raf = requestAnimationFrame(loop); } };
  const kick = () => { if (!raf && !reducedMotion()) raf = requestAnimationFrame(loop); };

  (pointerHost || canvas).addEventListener("pointermove", (event) => {
    const r = (pointerHost || canvas).getBoundingClientRect();
    state.ty = clamp((event.clientX - r.left) / r.width - 0.5, -0.5, 0.5) * 0.9;
    state.tp = clamp((event.clientY - r.top) / r.height - 0.5, -0.5, 0.5) * 0.3;
  }, { passive: true });
  window.addEventListener("resize", () => { resize(); if (reducedMotion()) draw(t0 + (2.0 + CYCLE * (SCAN_PORTION + 0.3)) * 1000); });
  document.addEventListener("visibilitychange", kick);
  watchVisible(canvas, (v) => { visible = v; if (v) kick(); });

  resize();
  if (reducedMotion()) draw(t0 + (2.0 + CYCLE * (SCAN_PORTION + 0.3)) * 1000);   // one still frame, mid lock-on
  else kick();
}
