// node src/test_engine.js  (after build.py): checks the JavaScript network against Keras.
const fs = require("fs"), path = require("path");
const Engine = require("./engine.js");
const data = JSON.parse(fs.readFileSync(path.join(__dirname, "../src_data/page_data.json")));
const net = Engine.load(data);
const img = Engine.bytes(data.images), src = Engine.bytes(data.sources);
const image = i => Float32Array.from(img.subarray(i * 1024, (i + 1) * 1024), v => v / 255);

const first = Engine.forward(net, image(0));
let worst = 0;
for (const [name, ref] of Object.entries(data.reference)) {
  const a = first.acts[name].data;
  let sum = 0, absmax = 0;
  for (const v of a) { sum += v; absmax = Math.max(absmax, Math.abs(v)); }
  const rel = Math.abs(sum - ref.sum) / Math.max(1, Math.abs(ref.sum));
  worst = Math.max(worst, rel, Math.abs(absmax - ref.absmax) / Math.max(1, ref.absmax));
}
console.log("layer sums and maxima vs Keras, worst relative difference:", worst.toExponential(2));

let maxDiff = 0, agree = 0, ms = 0, rms = [];
data.samples.forEach((s, i) => {
  const out = Engine.forward(net, image(i));
  ms += out.ms;
  s.p.forEach((p, k) => maxDiff = Math.max(maxDiff, Math.abs(p - out.probs[k])));
  agree += out.probs.indexOf(Math.max(...out.probs)) === s.p.indexOf(Math.max(...s.p));
  // recovered digit -> spectrum should give the dataset image back
  const d = src.subarray(i * 1024, (i + 1) * 1024);
  let total = 0; for (const v of d) total += v;
  const spec = Engine.spectrum(Float32Array.from(d, v => v * s.ink / total)), x = image(i);
  let e = 0; for (let j = 0; j < 1024; j++) e += (spec[j] - x[j]) ** 2;
  rms.push(Math.sqrt(e / 1024));
});
rms.sort((a, b) => a - b);
console.log(`probabilities vs Keras over ${data.samples.length} images: max |difference| ${maxDiff.toExponential(2)}, same top class ${agree}/${data.samples.length}`);
console.log(`forward pass: ${(ms / data.samples.length).toFixed(1)} ms per image`);
console.log(`spectrum(recovered digit) vs dataset image, RMS: median ${rms[rms.length >> 1].toFixed(4)}, max ${rms[rms.length - 1].toFixed(4)}`);
process.exit(worst < 1e-3 && maxDiff < 1e-3 && agree === data.samples.length ? 0 : 1);
