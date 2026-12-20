// The "model" section: real evaluation numbers (when available) and the threshold explorer.
import { $, clamp, el, tween, watchVisible } from "../lib/dom.js";
import { VERDICT_TEXT, verdictFor } from "../lib/verdict.js";

const pct = (v, digits = 1) => `${(v * 100).toFixed(digits)}%`;

function emptyCard(card, boot) {
  const box = el("div", "empty");
  box.append(el("h3", "card-title", "No accuracy numbers yet"));
  box.append(el("p", "card-sub", boot.ready
    ? "Measure the model on photos it has never seen and the results show up here."
    : "The model isn't loaded, so there is nothing to measure yet."));
  const run = el("p", "card-sub");
  run.append("Run ", el("code", "", "python -m ml.evaluate --save"), ", then restart the app.");
  box.append(run);
  card.replaceChildren(box);
}

export function initMetrics(boot) {
  const card = $("#metrics-card");
  if (!card) return;
  const metrics = (boot.model && boot.model.metrics) || {};
  const split = metrics.test ? "test" : metrics.val ? "val" : null;
  if (!split) return emptyCard(card, boot);
  const m = metrics[split];

  const head = el("div", "metrics-head");
  head.append(el("h3", "card-title", "Measured accuracy"));
  head.append(el("span", "src", split === "test"
    ? `On ${m.n.toLocaleString()} test photos it never trained on`
    : `On ${m.n.toLocaleString()} validation photos (no separate test set yet)`));

  const rows = [
    ["Accuracy", m.accuracy],
    ["Fakes caught", m.recall],
    ["Real faces cleared", m.specificity],
    ["Fake calls correct", m.precision],
    ["Ranking quality (AUC)", m.auc],
  ].filter(([, v]) => typeof v === "number");

  const list = el("dl");
  const bars = [], values = [];
  rows.forEach(([label, v]) => {
    const row = el("div", "metric");
    const bar = el("div", "bar");
    const fill = el("i");
    bar.append(fill);
    const out = el("dd", "mono", "0.0%");
    row.append(el("dt", "", label), bar, out);
    list.append(row);
    bars.push([fill, v]); values.push([out, v]);
  });
  card.replaceChildren(head, list);

  if (m.confusion) {
    const { tn, fp, fn, tp } = m.confusion;
    const wrap = el("div", "cm-wrap");
    wrap.append(el("p", "cm-title", "What it got right and wrong"));
    const grid = el("div", "cm");
    const cell = (count, caption, color, total) => {
      const c = el("div", "c");
      c.style.setProperty("--k", `var(--${color})`);
      c.style.setProperty("--a", String(total ? clamp(count / total, 0, 1) : 0));
      c.append(el("b", "mono", count.toLocaleString()), el("span", "", caption));
      return c;
    };
    const realTotal = tn + fp, fakeTotal = fn + tp;
    grid.append(el("span", "h"), el("span", "h", "Said real"), el("span", "h", "Said fake"));
    grid.append(el("span", "h", "Was real"), cell(tn, "correct", "real", realTotal), cell(fp, "false alarm", "fake", realTotal));
    grid.append(el("span", "h", "Was fake"), cell(fn, "missed", "fake", fakeTotal), cell(tp, "caught", "real", fakeTotal));
    wrap.append(grid);
    card.append(wrap);
  }

  // Bars fill and numbers count up the first time the card scrolls into view.
  const stop = watchVisible(card, (visible) => {
    if (!visible) return;
    stop();
    bars.forEach(([fill, v], i) => {
      fill.parentElement.style.setProperty("--w", "0%");
      fill.style.setProperty("--w", `${(v * 100).toFixed(1)}%`);
      tween({ from: 0, to: v, duration: 1100 + i * 120, onUpdate: (x) => { values[i][0].textContent = pct(x); } });
    });
  }, { threshold: 0.25 });
}

export function initExplorer(boot) {
  const t = boot.model ? boot.model.threshold : 0.5;
  const b = boot.model ? boot.model.band : 0.1;
  const lo = clamp(t - b, 0, 1), hi = clamp(t + b, 0, 1);
  const zones = $("#zones");
  $(".z-real", zones).style.setProperty("--w", `${lo * 100}%`);
  $(".z-unc", zones).style.setProperty("--w", `${(hi - lo) * 100}%`);
  $(".z-fake", zones).style.setProperty("--w", `${(1 - hi) * 100}%`);

  const range = $("#explore-range");
  const tick = $("#zone-tick");
  const out = $("#explore-out");
  const sentence = {
    fake: `Above ${pct(hi, 0)}, so it reads as fake.`,
    real: `Below ${pct(lo, 0)}, so it reads as real.`,
    uncertain: `Between ${pct(lo, 0)} and ${pct(hi, 0)}, too close to the ${pct(t, 0)} threshold to call.`,
  };
  const render = () => {
    const v = Number(range.value) / 100;
    tick.style.setProperty("--x", `${v * 100}%`);
    const label = verdictFor(v, t, b);
    const chip = el("span", "chip", VERDICT_TEXT[label]);
    chip.dataset.label = label;
    out.replaceChildren(el("span", "big mono", `${Math.round(v * 100)}%`), chip, el("span", "", sentence[label]));
  };
  range.addEventListener("input", render);
  render();
}
