// Pointer-driven effects: card spotlight, magnetic buttons, hero tilt.
import { $$, clamp, finePointer, reducedMotion } from "../lib/dom.js";

export function initPointerFx() {
  // Spotlight follows the cursor on every .spot card (cheap, works on touch too: no hover, so no-op).
  document.addEventListener("pointermove", (event) => {
    const card = event.target.closest && event.target.closest(".spot");
    if (!card) return;
    const rect = card.getBoundingClientRect();
    card.style.setProperty("--mx", `${event.clientX - rect.left}px`);
    card.style.setProperty("--my", `${event.clientY - rect.top}px`);
  }, { passive: true });

  if (!finePointer.matches || reducedMotion()) return;

  $$("[data-magnetic]").forEach((node) => {
    node.addEventListener("pointermove", (event) => {
      const rect = node.getBoundingClientRect();
      const x = (event.clientX - rect.left - rect.width / 2) * 0.22;
      const y = (event.clientY - rect.top - rect.height / 2) * 0.28;
      node.style.transform = `translate(${x.toFixed(1)}px, ${y.toFixed(1)}px)`;
    });
    node.addEventListener("pointerleave", () => { node.style.transform = ""; });
  });

  $$("[data-tilt]").forEach((node) => {
    const host = node.closest(".hero") || node;
    host.addEventListener("pointermove", (event) => {
      const rect = host.getBoundingClientRect();
      const nx = clamp((event.clientX - rect.left) / rect.width, 0, 1) - 0.5;
      const ny = clamp((event.clientY - rect.top) / rect.height, 0, 1) - 0.5;
      node.style.setProperty("--ry", `${(nx * 9).toFixed(2)}deg`);
      node.style.setProperty("--rx", `${(-ny * 7).toFixed(2)}deg`);
    });
    host.addEventListener("pointerleave", () => { node.style.setProperty("--rx", "0deg"); node.style.setProperty("--ry", "0deg"); });
  });
}
