"use strict";
// ---------------------------------------------------------------- basics
const root = document.documentElement;
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => Array.from(el.querySelectorAll(s));
const fmt = n => Math.round(n).toLocaleString("en-US");
const pct = (v, d = 1) => (100 * v).toFixed(d) + "%";
const CL = DATA.classes, DG = { a: 0, b: 2, c: 3, d: 4, e: 5, f: 6, g: 7, h: 8, k: 9 };
const clsName = k => `${CL[k]} (digit ${DG[CL[k]]})`;
const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
const SVGNS = "http://www.w3.org/2000/svg";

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
      dark = 0.2126 * r + 0.7152 * g + 0.0722 * b > 128;
    }
    const want = dark ? "dark" : "light";
    if (root.dataset.theme !== want) root.dataset.theme = want;
  }
  detect();
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", detect);
  new MutationObserver(detect).observe(root, { attributes: true, attributeFilter: ["class", "style", "data-appearance", "data-mode"] });
})();
const cssVar = n => getComputedStyle(root).getPropertyValue(n).trim();

const tipEl = $("#tip");
function showTip(html, e) {
  tipEl.innerHTML = html; tipEl.style.display = "block";
  const w = tipEl.offsetWidth, h = tipEl.offsetHeight;
  tipEl.style.left = Math.max(4, Math.min(e.clientX + 14, innerWidth - w - 4)) + "px";
  tipEl.style.top = Math.max(4, e.clientY - h - 12) + "px";
}
const hideTip = () => { tipEl.style.display = "none"; };
function tipOn(el, html) { el.addEventListener("mousemove", e => showTip(typeof html === "function" ? html() : html, e)); el.addEventListener("mouseleave", hideTip); }

function seg(el, onChange) {
  el.addEventListener("click", e => {
    const b = e.target.closest("button"); if (!b) return;
    $$("button", el).forEach(x => x.setAttribute("aria-pressed", x === b));
    onChange(b.dataset.v);
  });
}
function svgEl(tag, attrs = {}, parent) {
  const el = document.createElementNS(SVGNS, tag);
  for (const k in attrs) el.setAttribute(k, attrs[k]);
  if (parent) parent.appendChild(el);
  return el;
}
const svgText = (parent, x, y, text, attrs = {}) => { const t = svgEl("text", { x, y, ...attrs }, parent); t.textContent = text; return t; };

// ---------------------------------------------------------------- colour maps for image-like data
function ramp(stops) {
  return t => {
    t = Math.max(0, Math.min(1, t)) * (stops.length - 1);
    const i = Math.min(stops.length - 2, Math.floor(t)), f = t - i, a = stops[i], b = stops[i + 1];
    return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
  };
}
const SEQ = ramp([[13, 15, 22], [16, 66, 129], [42, 120, 214], [134, 182, 239], [236, 244, 255]]); // spectra
const INK = ramp([[13, 15, 22], [70, 60, 52], [176, 150, 120], [246, 238, 226]]);                    // pictures (warm ink)
const NEG = ramp([[24, 24, 26], [28, 92, 171], [134, 182, 239]]), POS = ramp([[24, 24, 26], [190, 60, 40], [250, 190, 160]]);
const DIV = t => (t < 0 ? NEG(-t) : POS(t));
function paint(canvas, data, colour, lo, hi) {
  const W = 32, H = 32;
  if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; }
  if (lo === undefined) { lo = Infinity; hi = -Infinity; for (const v of data) { if (v < lo) lo = v; if (v > hi) hi = v; } }
  const ctx = canvas.getContext("2d"), im = ctx.createImageData(W, H), span = hi - lo || 1;
  for (let i = 0; i < W * H; i++) {
    const c = colour((data[i] - lo) / span);
    im.data[4 * i] = c[0]; im.data[4 * i + 1] = c[1]; im.data[4 * i + 2] = c[2]; im.data[4 * i + 3] = 255;
  }
  ctx.putImageData(im, 0, 0);
}
const maxOf = a => { let m = 0; for (const v of a) if (v > m) m = v; return m; };
const drawPic = (c, g) => paint(c, g, INK, 0, Math.max(maxOf(g), 1e-6));
const drawSpec = (c, x) => paint(c, x, SEQ, 0, 1);
function drawDiv(c, m) { let a = 1e-9; for (const v of m) a = Math.max(a, Math.abs(v)); paint(c, m, t => DIV(2 * t - 1), -a, a); }

// ---------------------------------------------------------------- data
const f32 = s => { const b = atob(s), u = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) u[i] = b.charCodeAt(i); return new Float32Array(u.buffer); };
const EX = DATA.examples.map(e => ({ ...e, x: f32(e.x), src: f32(e.src), s0: f32(e.s0), srec: f32(e.srec) }));
const RND = DATA.rnd_starts.map(f32);
const argmax = a => a.indexOf(Math.max(...a));
const WHY = {
  typical: "a typical, easy example of this class",
  b2_wins: "B2 is right here and the submitted CNN is wrong",
  cnn_wins: "the submitted CNN is right here and B2 is wrong",
  bad_fit: "the Fixer's rebuild fits poorly (top 3% fit score)",
  junk: "a junk image: a spectrum of the digit 1 with a random label",
};

// ---------------------------------------------------------------- shared state: the current example
const S = { k: 0 };
const views = [];
const onExample = fn => views.push(fn);
function pick(k) {
  S.k = k; const e = EX[k];
  $$("#pk-row .pk").forEach(b => b.setAttribute("aria-pressed", +b.dataset.k === k));
  $("#pk-cap").innerHTML = `· true class <b>${clsName(e.label)}</b> · ${WHY[e.why]}`;
  views.forEach(fn => fn(e));
}
(function picker() {
  const row = $("#pk-row");
  EX.forEach((e, k) => {
    if (k > 0 && e.why !== EX[k - 1].why) row.appendChild(Object.assign(document.createElement("span"), { className: "pk-gap" }));
    const b = document.createElement("button");
    b.className = "pk"; b.dataset.k = k; b.setAttribute("aria-pressed", "false");
    b.title = `${clsName(e.label)}: ${WHY[e.why]}`;
    const cv = document.createElement("canvas"); cv.width = cv.height = 32; drawSpec(cv, e.x);
    const mark = { b2_wins: "win", cnn_wins: "lose", junk: "junk", bad_fit: "fit" }[e.why];
    b.append(cv, Object.assign(document.createElement("span"), { textContent: CL[e.label] }));
    if (mark) b.appendChild(Object.assign(document.createElement("i"), { className: mark }));
    b.onclick = () => pick(k);
    row.appendChild(b);
  });
})();

// probability bars (shared)
function bars(el, p, truth, colour) {
  if (!el.dataset.built) {
    el.innerHTML = CL.map((c, k) => `<div class="row" data-k="${k}"><span class="lab"><b>${c}</b>${el.classList.contains("mini") ? "" : " · " + DG[c]}</span><span class="track"><span class="fill" style="display:block"></span></span><span class="val"></span></div>`).join("");
    el.dataset.built = 1;
  }
  const top = argmax(p);
  $$(".row", el).forEach((row, k) => {
    const f = $(".fill", row);
    f.style.width = (100 * p[k]).toFixed(1) + "%"; f.classList.toggle("top", k === top);
    if (colour) f.style.background = colour;
    $(".val", row).textContent = p[k] < 0.001 ? "0" : (100 * p[k]).toFixed(p[k] < 0.1 ? 1 : 0) + "%";
    row.classList.toggle("truth", k === truth);
  });
}
