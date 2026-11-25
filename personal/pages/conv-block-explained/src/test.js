// node src/test.js : checks the JavaScript arithmetic of the page against numbers Keras produced for image 0.
const fs = require("fs"), path = require("path");
const Core = require("./core.js");
const D = JSON.parse(fs.readFileSync(path.join(__dirname, "data.json"), "utf8"));
const K1 = Core.f32(D.k1), K2 = Core.f32(D.k2), BN1 = Core.bnParams(Core.f32(D.bn1));
const img = Core.bytes(D.images), x = Float32Array.from(img.subarray(0, 1024), v => v / 255);
const sum = a => a.reduce((s, v) => s + v, 0);

const conv = Core.conv3x3(x, 1, 32, 32, K1, 32), { bn, relu } = Core.bnRelu(conv, BN1);
const conv2 = Core.conv3x3(relu, 32, 32, 32, K2, 32);
let worst = 0;
for (const [name, got] of [["conv2d", conv], ["batch_normalization", bn], ["re_lu", relu], ["conv2d_1", conv2]]) {
  const want = D.ref[name].sum, rel = Math.abs(sum(got) - want) / Math.abs(want);
  worst = Math.max(worst, rel);
  console.log(`${name.padEnd(22)} sum ${sum(got).toFixed(3).padStart(11)}  Keras ${want.toFixed(3).padStart(11)}  rel. diff ${rel.toExponential(2)}`);
}
// merging batch norm into the kernel must give the same numbers
let fold = 0;
for (let f = 0; f < 32; f++) {
  const { a, b } = Core.affine(BN1, f), k = Float32Array.from(K1.subarray(f * 9, f * 9 + 9), v => v * a);
  const y = Core.conv3x3(x, 1, 32, 32, k, 1);
  for (let i = 0; i < 1024; i++) fold = Math.max(fold, Math.abs(y[i] + b - bn[f * 1024 + i]));
}
console.log(`merged kernel vs conv + batch norm: largest difference ${fold.toExponential(2)}`);
if (worst > 1e-5 || fold > 1e-5) { console.error("FAILED"); process.exit(1); }
console.log("ok");
