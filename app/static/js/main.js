// Entry point: reads the engine status the server embedded in the page and starts every module.
import { $, reducedMotion } from "./lib/dom.js";
import { initHeadlines } from "./fx/headline.js";
import { initReveal, initPipeline } from "./fx/reveal.js";
import { initPointerFx } from "./fx/pointer.js";
import { initShader } from "./fx/shader.js";
import { initLens } from "./fx/lens.js";
import { initNav } from "./ui/nav.js";
import { initFaq } from "./ui/faq.js";
import { initMetrics, initExplorer } from "./ui/model.js";
import { initScanner } from "./workbench/scanner.js";

function readBoot() {
  try { return JSON.parse($("#boot").textContent); } catch { return { ready: false, error: "Page data is missing.", detector: "n/a", model: null, maxUploadMb: 8, version: "" }; }
}

function start() {
  const boot = readBoot();
  document.documentElement.classList.add("js");

  initHeadlines();
  initReveal();
  initPipeline();
  initPointerFx();
  initNav();
  initFaq();
  initMetrics(boot);
  initExplorer(boot);
  initScanner(boot);

  // Hero visuals are decorative: if they fail, the page still works.
  try { initLens($("#lens-canvas"), $(".hero")); } catch (err) { console.warn("Hero visual unavailable:", err); }
  try { initShader($("#hero-bg"), $(".hero")); } catch (err) { console.warn("Hero background unavailable:", err); }
  if (reducedMotion()) document.documentElement.classList.add("reduced-motion");
}

if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start); else start();
