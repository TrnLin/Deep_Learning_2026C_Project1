// node src/test_aug.js  (after build.py): checks the JavaScript ports against TensorFlow reference values.
const fs = require("fs"), path = require("path");
const Engine = require("./engine.js"), Aug = require("./aug.js");
const dir = path.join(__dirname, "..", "src_data");
const DATA = JSON.parse(fs.readFileSync(path.join(dir, "page_data.json"))), REF = JSON.parse(fs.readFileSync(path.join(dir, "test_ref.json")));
const raw = Engine.bytes(DATA.sources), SRC = new Float32Array(raw.buffer, raw.byteOffset, raw.byteLength / 4);
const IMG = Engine.bytes(DATA.images);
const source = i => SRC.slice(i * 1024, (i + 1) * 1024), given = i => Float32Array.from(IMG.subarray(i * 1024, (i + 1) * 1024), v => v / 255);
const maxDiff = (a, b) => a.reduce((m, v, i) => Math.max(m, Math.abs(v - b[i])), 0);
let fail = 0;
const check = (name, value, limit) => { const ok = value <= limit; if (!ok) fail++; console.log(`${ok ? "ok  " : "FAIL"} ${name}: ${value.toExponential(2)} (limit ${limit})`); };

// 1. forward model and redraw against TensorFlow
let dSpec = 0, dRedraw = 0, dSpec2 = 0, dProb = 0;
const net = Engine.load({ ...DATA, weights: DATA.models.source });
for (let k = 0; k < REF.redrawn.length; k++) {
  dSpec = Math.max(dSpec, maxDiff(Aug.spectrum(source(k)), REF.spectrum_of_source[k]));
  const p = { theta: REF.theta[k], shear: REF.shear[k], size: REF.size[k], aspect: REF.aspect[k], amp: REF.amp[k] };
  const field = { row: REF.field[k].slice(0, 1024), col: REF.field[k].slice(1024) };
  const out = Aug.redraw(source(k), p, field);
  dRedraw = Math.max(dRedraw, maxDiff(out, REF.redrawn[k]));
  const spec = Aug.spectrum(out);
  dSpec2 = Math.max(dSpec2, maxDiff(spec, REF.spectrum[k]));
  dProb = Math.max(dProb, maxDiff(Engine.forward(net, spec).probs, REF.probs_source_model[k]));
}
check("spectrum(digit) vs TensorFlow, max abs", dSpec, 2e-4);
check("redraw (turn, slant, size, stretch, bend) vs TensorFlow, max abs", dRedraw, 2e-4);
check("spectrum(redrawn) vs TensorFlow, max abs", dSpec2, 2e-3);
check("model probabilities on redrawn spectra vs Keras, max abs", dProb, 2e-3);

// 2. both embedded models against Keras on the given spectra
for (const [key, field] of [["none", "pn"], ["source", "ps"]]) {
  const m = Engine.load({ ...DATA, weights: DATA.models[key] });
  let d = 0, same = 0;
  DATA.samples.forEach((s, i) => { const p = Engine.forward(m, given(i)).probs; d = Math.max(d, maxDiff(p, s[field])); same += p.indexOf(Math.max(...p)) === s[field].indexOf(Math.max(...s[field])); });
  check(`model '${key}' probabilities vs Keras (${same}/${DATA.samples.length} same top class), max abs`, d, 1e-4);
}

// 3. displacement field statistics
const f = Aug.makeField(Aug.rng(1));
let ss = 0; for (let i = 0; i < 1024; i++) ss += f.row[i] ** 2 + f.col[i] ** 2;
check("random field RMS - 1", Math.abs(Math.sqrt(ss / 2048) - 1), 1e-6);

// 4. phase retrieval in JavaScript: one random start each, and the best of 8 as in the project
const t0 = Date.now();
let single = 0, best8 = 0, runs = 0, match = 0, worst = 0;
DATA.samples.forEach((s, i) => {
  const x = given(i);
  let best = Infinity, bestG = null;
  for (let r = 0; r < 8; r++) {
    const st = Aug.hioStep(Aug.hioStart(x, s.M, Aug.rng(1000 * i + r)), 900);
    const err = Aug.rms(Aug.spectrum(Aug.positive(st.g)), x);
    runs++; single += err <= 0.02;
    if (err < best) { best = err; bestG = Aug.positive(st.g); }
  }
  best8 += best <= 0.02; worst = Math.max(worst, best);
  const c = Aug.centre(bestG), ref = source(i);
  const near = g => { let m = Infinity; for (let dr = -1; dr <= 1; dr++) for (let dc = -1; dc <= 1; dc++) m = Math.min(m, Aug.rms(Aug.roll(g, dr, dc), ref)); return m; };
  const d = Math.min(near(c), near(Aug.centre(Aug.turn180(c))));
  let peak = 0; for (const v of ref) peak = Math.max(peak, v);
  match += d < 0.1 * peak;
});
const ms = (Date.now() - t0) / runs;
console.log(`phase retrieval: ${single}/${runs} single starts within 0.02, ${best8}/${DATA.samples.length} best-of-8 within 0.02 (worst ${worst.toFixed(4)}), ` +
  `${match}/${DATA.samples.length} equal to the cached digit up to a shift or a 180° turn, ${ms.toFixed(0)} ms per start`);
if (best8 < DATA.samples.length - 1) { fail++; console.log("FAIL best-of-8 retrieval"); }
console.log(fail ? `${fail} check(s) failed` : "all checks passed");
process.exit(fail ? 1 : 0);
