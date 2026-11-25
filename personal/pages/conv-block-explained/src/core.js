// The arithmetic of one block, in plain JavaScript, exactly as Keras does it at prediction time:
// Conv2D 3x3 'same' without bias, BatchNormalization with the stored statistics (epsilon 1e-3), ReLU.
const Core = (() => {
  const EPS = 1e-3;

  function bytes(b64) {
    if (typeof atob === "function") {
      const s = atob(b64), out = new Uint8Array(s.length);
      for (let i = 0; i < s.length; i++) out[i] = s.charCodeAt(i);
      return out;
    }
    return new Uint8Array(Buffer.from(b64, "base64"));
  }
  function f32(b64) { const b = bytes(b64); return new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4); }

  // x: [cin, H, W] flattened; kernel: [cout, cin, 3, 3] flattened. Returns [cout, H, W].
  function conv3x3(x, cin, H, W, kernel, cout) {
    const PW = W + 2, PH = H + 2, plane = PW * PH;
    const pad = new Float32Array(cin * plane); // the zero border is the 'same' padding
    for (let c = 0; c < cin; c++)
      for (let r = 0; r < H; r++)
        pad.set(x.subarray(c * H * W + r * W, c * H * W + (r + 1) * W), c * plane + (r + 1) * PW + 1);
    const out = new Float32Array(cout * H * W);
    for (let co = 0; co < cout; co++) {
      const o0 = co * H * W;
      for (let ci = 0; ci < cin; ci++) {
        const k = (co * cin + ci) * 9, p0 = ci * plane;
        const k0 = kernel[k], k1 = kernel[k + 1], k2 = kernel[k + 2], k3 = kernel[k + 3], k4 = kernel[k + 4],
          k5 = kernel[k + 5], k6 = kernel[k + 6], k7 = kernel[k + 7], k8 = kernel[k + 8];
        for (let r = 0; r < H; r++) {
          let a = p0 + r * PW, b = a + PW, c = b + PW, o = o0 + r * W;
          for (let col = 0; col < W; col++, a++, b++, c++, o++)
            out[o] += k0 * pad[a] + k1 * pad[a + 1] + k2 * pad[a + 2]
              + k3 * pad[b] + k4 * pad[b + 1] + k5 * pad[b + 2]
              + k6 * pad[c] + k7 * pad[c + 1] + k8 * pad[c + 2];
        }
      }
    }
    return out;
  }

  const bnParams = a => ({ gamma: a.subarray(0, 32), beta: a.subarray(32, 64), mean: a.subarray(64, 96), variance: a.subarray(96, 128) });
  const sigma = (B, f) => Math.sqrt(B.variance[f] + EPS);
  // y = a * x + b for filter f; gamma and beta can be overridden (the sliders on the page).
  function affine(B, f, gamma = B.gamma[f], beta = B.beta[f]) {
    const a = gamma / sigma(B, f);
    return { a, b: beta - a * B.mean[f] };
  }
  // conv: [32, n] flattened -> batch norm and ReLU of every filter with the learned values.
  function bnRelu(conv, B) {
    const n = conv.length / 32, bn = new Float32Array(conv.length), relu = new Float32Array(conv.length);
    for (let f = 0; f < 32; f++) {
      const { a, b } = affine(B, f);
      for (let i = f * n; i < (f + 1) * n; i++) { const y = a * conv[i] + b; bn[i] = y; relu[i] = y > 0 ? y : 0; }
    }
    return { bn, relu };
  }

  return { EPS, bytes, f32, conv3x3, bnParams, sigma, affine, bnRelu };
})();
if (typeof module !== "undefined") module.exports = Core;
