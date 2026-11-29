// node src/test_hio.js : checks the JavaScript port of B2's fixed stage against the TensorFlow outputs in page_data.json.
const fs = require("fs"), path = require("path");
const HIO = require("./hio.js");
const DATA = JSON.parse(fs.readFileSync(path.join(__dirname, "..", "src_data", "page_data.json")));
const f32 = s => { const b = Buffer.from(s, "base64"); return new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4).slice(); };
const rnd = DATA.rnd_starts.map(f32);
let fail = 0;
const check = (name, ok, detail) => { if (!ok) fail++; console.log(`${ok ? "ok  " : "FAIL"} ${name}: ${detail}`); };

// 1. forward model: the spectrum of the recovered source reproduces the given spectrum (its stored round-trip error)
let worst = 0;
for (const e of DATA.examples) worst = Math.max(worst, Math.abs(HIO.fitError(f32(e.src), f32(e.x)) - e.src_err));
check("spectrum(source) error vs the stored round-trip error, max abs difference", worst < 2e-4, worst.toExponential(2));

// 2. the whole fixed stage from the stored Stage-1 guess. HIO amplifies rounding (float64 here, float32 on the GPU),
//    so this checks that both reach an equally good answer, not bit-equal pictures.
const t0 = Date.now();
let close = 0, sameQuality = 0;
const rows = DATA.examples.map(e => {
  const x = f32(e.x), out = HIO.layer(x, f32(e.s0), e.m_hat, DATA.hio_cfg, rnd);
  const d = HIO.twinRms(out.out, f32(e.srec)), peak = Math.max(...f32(e.srec));
  close += d / peak < 0.1; sameQuality += out.err < 2 * e.rt_err + 0.002;
  return `${e.why.padEnd(8)} js err ${out.err.toFixed(4)}  tf err ${e.rt_err.toFixed(4)}  picture diff ${(d / peak * 100).toFixed(1)}% of peak`;
});
const ms = (Date.now() - t0) / DATA.examples.length;
rows.forEach(r => console.log("     " + r));
check("fit error about as good as TensorFlow's (within 2x + 0.002) on all but 2", sameQuality >= DATA.examples.length - 2, `${sameQuality}/${DATA.examples.length}`);
check("same picture as TensorFlow (twin-aware RMS < 10% of peak)", close >= DATA.examples.length - 2, `${close}/${DATA.examples.length}`);
console.log(`     ${ms.toFixed(0)} ms per image for the full fixed stage in JavaScript`);

// 3. a 180-degree turn leaves the spectrum unchanged
const g = f32(DATA.examples[0].src);
check("spectrum(turn180(g)) == spectrum(g)", HIO.rms(HIO.spectrum(HIO.turn180(g)), HIO.spectrum(g)) < 1e-6, "");
check("spectrum(flip180(g)) == spectrum(g)", HIO.rms(HIO.spectrum(HIO.flip180(g)), HIO.spectrum(g)) < 1e-6, "");
process.exit(fail ? 1 : 0);
