"use strict";
// ---------------------------------------------------------------- basics
const root = document.documentElement;
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => Array.from(el.querySelectorAll(s));
const fmt = n => Math.round(n).toLocaleString("en-US");
const pct = (v, d = 1) => (100 * v).toFixed(d) + "%";
const sg = (v, d = 0) => (v < 0 ? "−" : "+") + Math.abs(v).toFixed(d);
const CL = DATA.classes, DG = DATA.digits, FULL = DATA.full, RAD = Math.PI / 180;
const cls = k => `${CL[k]} (digit ${DG[CL[k]]})`;
const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
const argmax = a => { let m = 0; for (let i = 1; i < a.length; i++) if (a[i] > a[m]) m = i; return m; };

// Theme: inside T3 the frame provides --foreground etc.; opened as a file the page styles itself.
(function theme() {
  const standalone = !getComputedStyle(root).getPropertyValue("--foreground").trim();
  root.classList.toggle("standalone", standalone);
  const probe = document.createElement("canvas").getContext("2d", { willReadFrequently: true });
  function detect() {
    let dark;
    if (standalone) dark = matchMedia("(prefers-color-scheme: dark)").matches;
    else {
      probe.clearRect(0, 0, 1, 1); probe.fillStyle = "#000"; probe.fillStyle = getComputedStyle(document.body).color;
      probe.fillRect(0, 0, 1, 1);
      const [r, g, b] = probe.getImageData(0, 0, 1, 1).data;
      dark = 0.2126 * r + 0.7152 * g + 0.0722 * b > 128; // light text means a dark surface
    }
    const want = dark ? "dark" : "light";
    if (root.dataset.theme !== want) root.dataset.theme = want;
  }
  detect();
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", detect);
  new MutationObserver(detect).observe(root, { attributes: true, attributeFilter: ["class", "style", "data-appearance", "data-mode"] });
})();

const tipEl = $("#tip");
function showTip(html, e) {
  tipEl.innerHTML = html; tipEl.style.display = "block";
  const w = tipEl.offsetWidth, h = tipEl.offsetHeight;
  tipEl.style.left = Math.max(4, Math.min(e.clientX + 14, innerWidth - w - 4)) + "px";
  tipEl.style.top = Math.max(4, e.clientY - h - 12) + "px";
}
const hideTip = () => { tipEl.style.display = "none"; };
function seg(el, onChange) {
  el.addEventListener("click", e => {
    const b = e.target.closest("button"); if (!b) return;
    $$("button", el).forEach(x => x.setAttribute("aria-pressed", x === b));
    onChange(b.dataset.v);
  });
}
// Run fn(true/false) when the element enters or leaves the viewport (animations only run while visible).
function whenVisible(el, fn) {
  if (!("IntersectionObserver" in window)) { fn(true); return; }
  new IntersectionObserver(es => es.forEach(e => fn(e.isIntersecting)), { rootMargin: "80px" }).observe(el);
}
const ease = t => (t < 0.5 ? 2 * t * t : 1 - (-2 * t + 2) ** 2 / 2);

// ---------------------------------------------------------------- colour maps for image-like data
function ramp(stops) {
  return t => {
    t = Math.max(0, Math.min(1, t)) * (stops.length - 1);
    const i = Math.min(stops.length - 2, Math.floor(t)), f = t - i, a = stops[i], b = stops[i + 1];
    return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
  };
}
const SEQ = ramp([[13, 15, 22], [16, 66, 129], [42, 120, 214], [134, 182, 239], [236, 244, 255]]); // one hue, dark = 0
const NEG = ramp([[24, 24, 26], [28, 92, 171], [134, 182, 239]]), POS = ramp([[24, 24, 26], [190, 60, 40], [250, 190, 160]]);
const PAPER = t => { const v = 255 * (1 - Math.max(0, Math.min(1, t))); return [v, v, v]; };
const DIV = t => (t < 0 ? NEG(-t) : POS(t)); // t in [-1, 1], dark neutral at 0
function paint(canvas, data, colour, lo, hi) {
  if (canvas.width !== 32) { canvas.width = 32; canvas.height = 32; }
  const ctx = canvas.getContext("2d"), im = ctx.createImageData(32, 32), span = hi - lo || 1;
  for (let i = 0; i < 1024; i++) {
    const c = colour((data[i] - lo) / span);
    im.data[4 * i] = c[0]; im.data[4 * i + 1] = c[1]; im.data[4 * i + 2] = c[2]; im.data[4 * i + 3] = 255;
  }
  ctx.putImageData(im, 0, 0);
}
const peakOf = g => { let m = 1e-6; for (let i = 0; i < g.length; i++) if (g[i] > m) m = g[i]; return m; };
const paintDigit = (canvas, g, peak) => paint(canvas, g, PAPER, 0, peak || peakOf(g));
const paintSpec = (canvas, x) => paint(canvas, x, SEQ, 0, 1);

// ---------------------------------------------------------------- data: two networks, 36 validation digits
const NET = { source: Engine.load({ ...DATA, weights: DATA.models.source }), none: Engine.load({ ...DATA, weights: DATA.models.none }) };
const IMG = Engine.bytes(DATA.images), RAWS = Engine.bytes(DATA.sources);
const SRC = new Float32Array(RAWS.buffer, RAWS.byteOffset, RAWS.byteLength / 4);
const PER = DATA.samples.length / CL.length;
const given = i => Float32Array.from(IMG.subarray(i * 1024, (i + 1) * 1024), v => v / 255);
const source = i => SRC.subarray(i * 1024, (i + 1) * 1024);
const predict = (net, x) => { const p = Engine.forward(net, x).probs, k = argmax(p); return { p, k }; };
const baseCache = {};
// The digit redrawn without any change, and its spectrum: the reference for "what changed".
function base(i) {
  if (!baseCache[i]) { const d = Aug.redraw(source(i), {}, null); baseCache[i] = { d, x: Aug.spectrum(d), peak: peakOf(source(i)) }; }
  return baseCache[i];
}
const describe = p => `turn ${sg(p.theta / RAD, 1)}° · slant ${sg(p.shear, 2)} · size ${sg(100 * (Math.exp(p.size) - 1), 1)}% · stretch ${sg(100 * (Math.exp(p.aspect) - 1), 1)}% · bend ${p.amp.toFixed(2)} px`;

// One shared choice of digit for every demo on the page.
const S = { i: CL.indexOf("c") * PER };
const sampleSubs = [];
const onSample = fn => sampleSubs.push(fn);
function setSample(i) {
  S.i = i;
  $$("[data-picker] button.d").forEach(b => b.setAttribute("aria-pressed", +b.dataset.k === Math.floor(i / PER)));
  sampleSubs.forEach(fn => fn());
}
$$("[data-picker]").forEach(el => {
  el.innerHTML = `<span class="lbl">Digit:</span>` + CL.map((c, k) => `<button class="d" data-k="${k}" aria-pressed="${k === Math.floor(S.i / PER)}" title="class ${c}">${DG[c]}</button>`).join("")
    + `<button class="more" title="Another validation image of this digit">Another example</button>`;
  el.addEventListener("click", e => {
    const b = e.target.closest("button"); if (!b) return;
    const k = Math.floor(S.i / PER);
    setSample(b.classList.contains("more") ? k * PER + (S.i % PER + 1) % PER : +b.dataset.k * PER);
  });
});

// ---------------------------------------------------------------- chart colours and small helpers
const REG = { none: { name: "no augmentation", color: "var(--k-plain)" }, rotation: { name: "rotate the spectrum ±10°", color: "var(--s2)" },
  source: { name: "source-domain augmentation", color: "var(--s1)" } };
const REGS = ["none", "rotation", "source"];
const path = pts => pts.map((p, i) => (i ? "L" : "M") + p[0].toFixed(1) + "," + p[1].toFixed(1)).join("");
const keyHTML = items => items.map(([color, text, dash]) => `<span><i style="border-color:${color}${dash ? ";border-top-style:dashed" : ""}"></i>${text}</span>`).join("");
const R = DATA.run;
$("#f-run").textContent = DATA.run_id;
