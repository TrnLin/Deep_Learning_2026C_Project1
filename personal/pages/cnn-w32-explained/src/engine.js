// The network, re-implemented in plain JavaScript. It reads the trained weights embedded in the page and
// runs the same arithmetic as Keras: Conv2D 3x3 'same' (no bias) -> BatchNormalization (inference mode,
// moving statistics, epsilon 1e-3) -> ReLU, MaxPooling2D(2), Flatten, Dense + softmax.
const Engine = (() => {
  const BN_EPS = 1e-3;

  function bytes(b64) {
    if (typeof atob === "function") {
      const s = atob(b64), out = new Uint8Array(s.length);
      for (let i = 0; i < s.length; i++) out[i] = s.charCodeAt(i);
      return out;
    }
    return new Uint8Array(Buffer.from(b64, "base64"));
  }

  function load(data) {
    const raw = bytes(data.weights);
    const w = new Float32Array(raw.buffer, raw.byteOffset, raw.byteLength / 4);
    let at = 0, conv = 0;
    const take = n => { const a = w.subarray(at, at + n); at += n; return a; };
    const layers = [];
    let shape = [1, 32, 32]; // channels, rows, columns
    for (const meta of data.layers) {
      const L = { name: meta.name, kind: meta.kind, trainable: meta.trainable, frozen: meta.frozen };
      if (meta.kind === "Conv2D") {
        const { cin, cout } = data.convs[conv++];
        L.cin = cin; L.cout = cout; L.kernel = take(cout * cin * 9);
        shape = [cout, shape[1], shape[2]];
      } else if (meta.kind === "BatchNormalization") {
        const c = shape[0];
        L.gamma = take(c); L.beta = take(c); L.mean = take(c); L.variance = take(c);
      } else if (meta.kind === "MaxPooling2D") {
        shape = [shape[0], shape[1] / 2, shape[2] / 2];
      } else if (meta.kind === "Flatten") {
        shape = [shape[0] * shape[1] * shape[2], 1, 1];
      } else if (meta.kind === "Dense") {
        L.units = 9; L.inputs = shape[0]; L.kernel = take(9 * shape[0]); L.bias = take(9);
        shape = [9, 1, 1];
      } else if (meta.kind === "Dropout") {
        L.rate = meta.rate;
      }
      L.shape = shape.slice();
      layers.push(L);
    }
    if (at !== w.length) throw new Error("weights: read " + at + " of " + w.length);
    return { layers };
  }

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

  function batchNorm(x, C, L) {
    const n = x.length / C, out = new Float32Array(x.length);
    for (let c = 0; c < C; c++) {
      const scale = L.gamma[c] / Math.sqrt(L.variance[c] + BN_EPS), shift = L.beta[c] - L.mean[c] * scale;
      for (let i = c * n; i < (c + 1) * n; i++) out[i] = x[i] * scale + shift;
    }
    return out;
  }

  function relu(x) {
    const out = new Float32Array(x.length);
    for (let i = 0; i < x.length; i++) out[i] = x[i] > 0 ? x[i] : 0;
    return out;
  }

  function maxPool(x, C, H, W) {
    const h = H / 2, w = W / 2, out = new Float32Array(C * h * w);
    for (let c = 0; c < C; c++)
      for (let r = 0; r < h; r++)
        for (let col = 0; col < w; col++) {
          const i = c * H * W + 2 * r * W + 2 * col;
          out[c * h * w + r * w + col] = Math.max(x[i], x[i + 1], x[i + W], x[i + W + 1]);
        }
    return out;
  }

  function softmax(z) {
    const m = Math.max(...z), e = Array.from(z, v => Math.exp(v - m)), s = e.reduce((a, b) => a + b, 0);
    return Float32Array.from(e, v => v / s);
  }

  // x: Float32Array(1024), rows then columns, values in [0, 1]. Returns every layer's output.
  function forward(net, x) {
    const t0 = typeof performance !== "undefined" ? performance.now() : Date.now();
    const acts = {};
    let cur = Float32Array.from(x), shape = [1, 32, 32], logits = null;
    for (const L of net.layers) {
      if (L.kind === "Conv2D") cur = conv3x3(cur, L.cin, shape[1], shape[2], L.kernel, L.cout);
      else if (L.kind === "BatchNormalization") cur = batchNorm(cur, shape[0], L);
      else if (L.kind === "ReLU") cur = relu(cur);
      else if (L.kind === "MaxPooling2D") cur = maxPool(cur, shape[0], shape[1], shape[2]);
      else if (L.kind === "Dense") {
        logits = new Float32Array(9);
        for (let k = 0; k < 9; k++) {
          let s = L.bias[k];
          const row = k * L.inputs;
          for (let i = 0; i < L.inputs; i++) s += L.kernel[row + i] * cur[i];
          logits[k] = s;
        }
        cur = softmax(logits);
      } // InputLayer, Reshape, Flatten keep the values; Dropout does nothing at inference
      shape = L.shape;
      acts[L.name] = { data: cur, C: shape[0], H: shape[1], W: shape[2] };
    }
    const t1 = typeof performance !== "undefined" ? performance.now() : Date.now();
    return { acts, logits, probs: cur, ms: t1 - t0 };
  }

  // The dataset's forward model: digit (32x32, ink >= 0) -> minmax(log1p(|fftshift(fft2(digit))|)).
  let trig = null;
  function spectrum(s) {
    const N = 32;
    if (!trig) {
      trig = { cos: new Float64Array(N * N), sin: new Float64Array(N * N) };
      for (let u = 0; u < N; u++)
        for (let n = 0; n < N; n++) {
          trig.cos[u * N + n] = Math.cos(2 * Math.PI * u * n / N);
          trig.sin[u * N + n] = -Math.sin(2 * Math.PI * u * n / N);
        }
    }
    const re = new Float64Array(N * N), im = new Float64Array(N * N);
    for (let r = 0; r < N; r++)          // transform every row
      for (let u = 0; u < N; u++) {
        let a = 0, b = 0;
        for (let n = 0; n < N; n++) { const v = s[r * N + n]; a += v * trig.cos[u * N + n]; b += v * trig.sin[u * N + n]; }
        re[r * N + u] = a; im[r * N + u] = b;
      }
    const out = new Float32Array(N * N);
    let lo = Infinity, hi = -Infinity;
    for (let c = 0; c < N; c++)          // then every column
      for (let u = 0; u < N; u++) {
        let a = 0, b = 0;
        for (let n = 0; n < N; n++) {
          const x = re[n * N + c], y = im[n * N + c], co = trig.cos[u * N + n], si = trig.sin[u * N + n];
          a += x * co - y * si; b += x * si + y * co;
        }
        const v = Math.log1p(Math.hypot(a, b));
        out[((u + 16) % N) * N + (c + 16) % N] = v; // fftshift: zero frequency to pixel (16, 16)
        if (v < lo) lo = v; if (v > hi) hi = v;
      }
    const span = Math.max(hi - lo, 1e-12);
    for (let i = 0; i < out.length; i++) out[i] = (out[i] - lo) / span;
    return out;
  }

  return { load, forward, spectrum, bytes, conv3x3, softmax };
})();
if (typeof module !== "undefined") module.exports = Engine;
