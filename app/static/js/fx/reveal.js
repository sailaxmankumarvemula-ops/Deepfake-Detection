// Scroll reveals and the pipeline's scroll-linked connector.
import { $, $$, clamp, reducedMotion } from "../lib/dom.js";

export function initReveal() {
  $$("[data-stagger]").forEach((parent) => {
    $$(":scope > .reveal", parent).forEach((child, i) => child.style.setProperty("--d", `${i * 110}ms`));
  });
  const items = $$(".reveal");
  if (reducedMotion()) { items.forEach((n) => n.classList.add("is-in")); return; }
  const io = new IntersectionObserver((entries) => {
    entries.forEach((entry) => {
      if (entry.isIntersecting) { entry.target.classList.add("is-in"); io.unobserve(entry.target); }
    });
  }, { threshold: 0.12, rootMargin: "0px 0px -6% 0px" });
  items.forEach((n) => io.observe(n));
}

/** Lights the pipeline steps one by one as the section scrolls into view. */
export function initPipeline() {
  const pipe = $("#pipe");
  if (!pipe) return;
  const steps = $$(".step", pipe);
  const update = () => {
    const rect = pipe.getBoundingClientRect();
    const vh = window.innerHeight;
    // 0 when the list's top is at 85% of the viewport, 1 when its bottom reaches 70%.
    const progress = clamp((vh * 0.85 - rect.top) / (rect.height + vh * 0.15), 0, 1);
    pipe.style.setProperty("--p", progress.toFixed(3));
    steps.forEach((step, i) => step.classList.toggle("is-lit", progress >= (i + 0.35) / steps.length));
  };
  if (reducedMotion()) { pipe.style.setProperty("--p", "1"); steps.forEach((s) => s.classList.add("is-lit")); return; }
  let ticking = false;
  const onScroll = () => { if (!ticking) { ticking = true; requestAnimationFrame(() => { update(); ticking = false; }); } };
  window.addEventListener("scroll", onScroll, { passive: true });
  window.addEventListener("resize", onScroll);
  update();
}
