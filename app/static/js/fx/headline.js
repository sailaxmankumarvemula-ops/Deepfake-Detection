// Splits headings into masked words so they can slide up one by one.
import { $$, reducedMotion } from "../lib/dom.js";

function splitNode(node, startIndex) {
  const text = node.textContent.trim().replace(/\s+/g, " ");
  node.textContent = "";
  let i = startIndex;
  text.split(" ").forEach((word, n, all) => {
    const mask = document.createElement("span");
    mask.className = "w";
    const inner = document.createElement("span");
    inner.className = "wi";
    inner.textContent = word;
    inner.style.setProperty("--i", String(i++));
    mask.append(inner);
    node.append(mask);
    if (n < all.length - 1) node.append(" ");
  });
  return i;
}

/** Keeps a gradient continuous across the words of a line (each word is its own clipped box). */
function syncGradient(line) {
  const width = line.getBoundingClientRect().width;
  line.querySelectorAll(".wi").forEach((word) => {
    const box = word.getBoundingClientRect();
    const offset = box.left - line.getBoundingClientRect().left;
    word.style.backgroundSize = `${width}px 100%`;
    word.style.backgroundPosition = `${-offset}px 0`;
  });
}

export function initHeadlines() {
  const targets = $$("[data-split]");
  targets.forEach((heading) => {
    const label = heading.textContent.trim().replace(/\s+/g, " ");
    heading.setAttribute("aria-label", label);
    const lines = $$(".line", heading);
    let index = 0;
    if (lines.length) {
      lines.forEach((line) => {
        index = splitNode(line, index);
        line.classList.add("is-split-line");
        line.querySelectorAll(".w").forEach((w) => w.setAttribute("aria-hidden", "true"));
      });
    } else {
      splitNode(heading, 0);
      heading.querySelectorAll(".w").forEach((w) => w.setAttribute("aria-hidden", "true"));
    }
    heading.classList.add("is-split");
  });

  const grads = $$(".display .line.grad");
  const sync = () => grads.forEach(syncGradient);
  sync();
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(sync);
  let t = 0;
  window.addEventListener("resize", () => { clearTimeout(t); t = setTimeout(sync, 120); });

  const reveal = (heading, base = 0) => { heading.style.setProperty("--base", `${base}ms`); heading.classList.add("is-in"); };
  if (reducedMotion()) { targets.forEach((h) => reveal(h)); return; }

  const hero = targets.find((h) => h.matches(".hero h1"));
  if (hero) requestAnimationFrame(() => reveal(hero, 200));   // the page-load moment
  const io = new IntersectionObserver((entries) => {
    entries.forEach((entry) => {
      if (entry.isIntersecting) { reveal(entry.target); io.unobserve(entry.target); }
    });
  }, { threshold: 0.35 });
  targets.filter((h) => h !== hero).forEach((h) => io.observe(h));
}
