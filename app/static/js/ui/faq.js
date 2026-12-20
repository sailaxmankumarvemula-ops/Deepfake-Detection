// Accordion: one answer open at a time; height animates via a CSS grid-row transition.
import { $, $$ } from "../lib/dom.js";

export function initFaq() {
  const items = $$(".faq-item");
  items.forEach((item) => {
    const button = $("button", item);
    button.addEventListener("click", () => {
      const open = !item.classList.contains("is-open");
      items.forEach((other) => {
        if (other === item || !other.classList.contains("is-open")) return;
        other.classList.remove("is-open");
        $("button", other).setAttribute("aria-expanded", "false");
      });
      item.classList.toggle("is-open", open);
      button.setAttribute("aria-expanded", String(open));
    });
  });
}
