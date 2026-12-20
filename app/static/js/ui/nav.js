// Sticky navigation: glass background once scrolled, scroll progress, active section, mobile menu.
import { $, $$, clamp } from "../lib/dom.js";

export function initNav() {
  const nav = $("#nav");
  const progress = $(".scroll-progress");
  const burger = $("#burger");
  const links = $$("#nav-links a");

  let ticking = false;
  const update = () => {
    ticking = false;
    nav.classList.toggle("is-stuck", window.scrollY > 8);
    const max = document.documentElement.scrollHeight - window.innerHeight;
    progress.style.setProperty("--p", max > 0 ? clamp(window.scrollY / max, 0, 1).toFixed(4) : "0");
  };
  window.addEventListener("scroll", () => { if (!ticking) { ticking = true; requestAnimationFrame(update); } }, { passive: true });
  update();

  const sections = links.map((a) => $(a.getAttribute("href"))).filter(Boolean);
  const io = new IntersectionObserver((entries) => {
    entries.forEach((entry) => {
      if (!entry.isIntersecting) return;
      links.forEach((a) => a.classList.toggle("is-active", a.getAttribute("href") === `#${entry.target.id}`));
    });
  }, { rootMargin: "-45% 0px -50% 0px" });
  sections.forEach((s) => io.observe(s));

  const setMenu = (open) => {
    // Let the panel start just below the header, wherever it currently sits (a status bar may be above it).
    if (open) nav.style.setProperty("--menu-top", `${Math.max(68, Math.round(nav.getBoundingClientRect().bottom))}px`);
    document.body.classList.toggle("menu-open", open);
    burger.setAttribute("aria-expanded", String(open));
    burger.setAttribute("aria-label", open ? "Close menu" : "Open menu");
  };
  burger.addEventListener("click", () => setMenu(!document.body.classList.contains("menu-open")));
  links.forEach((a) => a.addEventListener("click", () => setMenu(false)));
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") setMenu(false); });
}
