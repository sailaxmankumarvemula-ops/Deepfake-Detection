// Small DOM, math and animation helpers shared by every module.

export const $ = (selector, root = document) => root.querySelector(selector);
export const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];

export const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
export const lerp = (a, b, t) => a + (b - a) * t;
export const easeOutCubic = (t) => 1 - Math.pow(1 - t, 3);
export const easeInOutCubic = (t) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);

const motionQuery = window.matchMedia("(prefers-reduced-motion: reduce)");
export const reducedMotion = () => motionQuery.matches;
export const finePointer = window.matchMedia("(hover: hover) and (pointer: fine)");

export function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

/** Animate a number. Returns a cancel function. Jumps straight to the end when motion is reduced. */
export function tween({ from, to, duration = 700, ease = easeOutCubic, onUpdate, onDone }) {
  if (reducedMotion() || duration <= 0 || from === to) {
    onUpdate(to);
    if (onDone) onDone();
    return () => {};
  }
  let raf = 0;
  const start = performance.now();
  const step = (now) => {
    const t = clamp((now - start) / duration, 0, 1);
    onUpdate(lerp(from, to, ease(t)));
    if (t < 1) raf = requestAnimationFrame(step);
    else if (onDone) onDone();
  };
  raf = requestAnimationFrame(step);
  return () => cancelAnimationFrame(raf);
}

/** Calls back with true/false as the node enters or leaves the viewport. */
export function watchVisible(node, callback, options = {}) {
  const io = new IntersectionObserver((entries) => callback(entries[entries.length - 1].isIntersecting), options);
  io.observe(node);
  return () => io.disconnect();
}

export const percent = (p) => Math.round(p * 100);
