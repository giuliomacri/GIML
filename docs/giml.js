// GIML network in the browser: the same forward pass as Keras, with Monte Carlo dropout
// and Gaussian noise on the inputs (Macrì & Casotto 2025, A&A 699, A261).
(function (root) {
  "use strict";

  function decodeFloat32(b64) {
    let bytes;
    if (typeof atob === "function") {
      const s = atob(b64);
      bytes = new Uint8Array(s.length);
      for (let i = 0; i < s.length; i++) bytes[i] = s.charCodeAt(i);
    } else {
      bytes = new Uint8Array(Buffer.from(b64, "base64"));
    }
    return new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
  }

  function loadModel(json) {
    const layers = json.layers.map((l) => ({
      nIn: l.n_in, nOut: l.n_out, relu: l.activation === "relu",
      W: decodeFloat32(l.W), // row-major, shape [nIn, nOut]
      b: decodeFloat32(l.b),
    }));
    return {
      layers, dropout: json.dropout || 0, X: json.X, Y: json.Y,
      nX: layers[0].nIn, nY: layers[layers.length - 1].nOut,
      maxWidth: Math.max(...layers.map((l) => Math.max(l.nIn, l.nOut))),
    };
  }

  // One pass through the network. xStd: standardized inputs. If rand is given, each hidden
  // unit is dropped with probability p and the others are scaled by 1/(1-p), as Keras does
  // when the Dropout layers are active.
  function forward(model, xStd, rand, bufA, bufB) {
    let input = bufA || new Float64Array(model.maxWidth);
    let output = bufB || new Float64Array(model.maxWidth);
    for (let i = 0; i < model.nX; i++) input[i] = xStd[i];
    const p = model.dropout, keep = 1 / (1 - p);
    for (const L of model.layers) {
      const { nIn, nOut, W, b } = L;
      for (let j = 0; j < nOut; j++) output[j] = b[j];
      for (let i = 0; i < nIn; i++) {
        const xi = input[i];
        if (xi === 0) continue;
        const row = i * nOut;
        for (let j = 0; j < nOut; j++) output[j] += xi * W[row + j];
      }
      if (L.relu) {
        for (let j = 0; j < nOut; j++) {
          let v = output[j] > 0 ? output[j] : 0;
          if (rand && p > 0) v = rand() < p ? 0 : v * keep;
          output[j] = v;
        }
      }
      const t = input; input = output; output = t;
    }
    return input.slice(0, model.nY);
  }

  function gaussian(rand) {
    let u = 0;
    while (u === 0) u = rand();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rand());
  }

  // Deterministic prediction in physical units (dropout off, no noise).
  function predict(model, x) {
    const xs = x.map((v, i) => (v - model.X.mean[i]) / model.X.scale[i]);
    const y = forward(model, xs, null);
    return Array.from(y, (v, j) => v * model.Y.scale[j] + model.Y.mean[j]);
  }

  // Monte Carlo predictions. x: observables in physical units; relErr: for each observable, the
  // noise std as a fraction of its standardized value, i.e. of its distance from the training
  // mean in units of the training std, as in posterior_mcd_noise() (Fig. 5 of the paper).
  // Calls onProgress(done, n) between chunks; returns a Promise of
  // { x: Float64Array(n*nX), y: Float64Array(n*nY) } in physical units.
  function posterior(model, x, relErr, n, opts) {
    opts = opts || {};
    const rand = opts.rand || Math.random;
    const chunk = opts.chunk || 500;
    const nX = model.nX, nY = model.nY;
    const xs = new Float64Array(n * nX), ys = new Float64Array(n * nY);
    const xStd = new Float64Array(nX);
    const bufA = new Float64Array(model.maxWidth), bufB = new Float64Array(model.maxWidth);
    let done = 0;
    return new Promise((resolve) => {
      function step() {
        const end = Math.min(n, done + chunk);
        for (let k = done; k < end; k++) {
          for (let i = 0; i < nX; i++) {
            const x0 = (x[i] - model.X.mean[i]) / model.X.scale[i];
            xStd[i] = x0 + gaussian(rand) * relErr[i] * Math.abs(x0);
            xs[k * nX + i] = xStd[i] * model.X.scale[i] + model.X.mean[i];
          }
          const y = forward(model, xStd, rand, bufA, bufB);
          for (let j = 0; j < nY; j++) ys[k * nY + j] = y[j] * model.Y.scale[j] + model.Y.mean[j];
        }
        done = end;
        if (opts.onProgress) opts.onProgress(done, n);
        if (done < n) setTimeout(step, 0); else resolve({ x: xs, y: ys });
      }
      step();
    });
  }

  const api = { loadModel, forward, predict, posterior, decodeFloat32 };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.GIML = api;
})(this);
