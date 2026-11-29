// node src/measure.js : the measured numbers on the page, from the B2 page's JavaScript HIO port (the same rule as
// p1.phase and B2's layer) on the 14 non-junk examples. Writes src_data/measure.json (about a minute).
const fs = require("fs"), path = require("path");
const B2 = path.join(__dirname, "..", "..", "neurohio-b2-explained");
const HIO = require(path.join(B2, "src", "hio.js"));
const D = JSON.parse(fs.readFileSync(path.join(B2, "src_data", "page_data.json")));
const f32 = s => { const b = Buffer.from(s, "base64"); return new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4).slice(); };
// The readout: the current picture with ink outside the box and negative ink set to 0 (what ER would keep).
const proj = g => Float32Array.from(g, (v, i) => (HIO.SUPPORT[i] && v > 0 ? v : 0));
const ex = D.examples.filter(e => !e.junk);
const GOOD = 0.02; // p1.phase.MAX_ROUND_TRIP
const q = (arr, p) => { const s = [...arr].sort((a, b) => a - b); return s[Math.min(s.length - 1, Math.floor(p * s.length))]; };

// 1. ER only vs 800 HIO + 100 ER (the submitted pipeline's schedule), same random starts, M = the retrieved value
const marks = Array.from({ length: 90 }, (_, i) => (i + 1) * 10);
function curve(x, M, g0, nh, ne) { const st = HIO.solver(g0, x, M, nh, ne, 0.9); let k = 0; return marks.map(m => { st.step(m - k); k = m; return HIO.fitError(proj(st.g), x); }); }
const runs = { er: [], hio: [] }, img = [];
for (const e of ex) {
  const x = f32(e.x); let okE = 0, okH = 0;
  for (let s = 1; s <= 4; s++) {
    const g0 = HIO.randomStart(1000 + s), a = curve(x, e.m_true, g0, 0, 900), b = curve(x, e.m_true, g0, 800, 100);
    runs.er.push(a); runs.hio.push(b); okE += a[89] < GOOD; okH += b[89] < GOOD;
  }
  img.push({ label: e.label, okE, okH });
}
const band = k => ({ p25: marks.map((_, i) => q(runs[k].map(r => r[i]), .25)), p50: marks.map((_, i) => q(runs[k].map(r => r[i]), .5)),
  p75: marks.map((_, i) => q(runs[k].map(r => r[i]), .75)), ok: runs[k].filter(r => r[89] < GOOD).length, n: runs[k].length });
const out = { marks, er: band("er"), hio: band("hio"), img };

// 2. a wrong M: best of 3 random starts, 800 HIO + 100 ER, per offset
out.dM = [-0.3, -0.2, -0.1, 0, 0.1, 0.2, 0.3].map(d => {
  const errs = ex.map(e => Math.min(...[1, 2, 3].map(s => { const st = HIO.solver(HIO.randomStart(2000 + s), f32(e.x), e.m_true + d, 800, 100, 0.9).step(1e9); return HIO.fitError(st.picture(), f32(e.x)); })));
  return { d, median: q(errs, .5), good: errs.filter(v => v < GOOD).length, n: errs.length };
});

// 3. start from B2's Guesser drawing vs from random noise: HIO iterations until the picture fits (checked every 5)
function itersToFit(x, M, g0) { const st = HIO.solver(g0, x, M, 2000, 0, 0.9); for (let k = 5; k <= 2000; k += 5) { st.step(5); if (HIO.fitError(proj(st.g), x) < GOOD) return k; } return null; }
const gi = ex.map(e => itersToFit(f32(e.x), e.m_true, f32(e.s0))), ri = ex.map(e => itersToFit(f32(e.x), e.m_true, HIO.randomStart(11)));
const medIt = a => q(a.map(v => (v === null ? Infinity : v)), .5);
out.start = { guess: gi, random: ri, guessMedian: medIt(gi), randomMedian: medIt(ri) };

fs.writeFileSync(path.join(__dirname, "..", "src_data", "measure.json"), JSON.stringify(out));
console.log("ER good", out.er.ok, "/", out.er.n, " HIO+ER good", out.hio.ok, "/", out.hio.n);
console.log("images with >=1 good of 4: ER", img.filter(i => i.okE).length, " HIO", img.filter(i => i.okH).length, "of", img.length);
console.log("final medians ER", out.er.p50[89].toFixed(4), "HIO+ER", out.hio.p50[89].toFixed(4));
console.log("dM", out.dM.map(r => `${r.d}: ${r.median.toFixed(4)} (${r.good}/${r.n})`).join("  "));
console.log("start", JSON.stringify(out.start));
