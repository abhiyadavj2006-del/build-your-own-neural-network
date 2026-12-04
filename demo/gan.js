/* gan.js -- the from-scratch vanilla GAN, running in plain JavaScript.
 *
 * This is a faithful port of src/gan.py: the generator
 * (100 -> 256 LeakyReLU(0.2) -> 784 tanh) and the discriminator
 * (784 -> 256 LeakyReLU(0.2) -> 1 sigmoid), with the same loop order
 * as FastDense.forward (dot product of each weight row with the
 * input, plus bias), so generated pixels match the Python model to
 * within float rounding.
 *
 * The weights are NOT shipped in this repo (the trained file is
 * 9.4 MB, over the push limit). The demo page fetches the
 * gan-weights-v1 JSON from Hugging Face at runtime and passes it to
 * loadWeights() here. No libraries, no WebAssembly, no build step.
 *
 * Works in the browser (window.GANJS) and under node
 * (module.exports) -- the node path is how the port is verified
 * against the Python model (see tests/test_demo_gan.py).
 */
(function (root) {
  "use strict";

  // -- dense layer: out[i] = dot(W[i], x) + b[i] -------------------------
  function dense(W, b, x) {
    var out = new Array(W.length);
    for (var i = 0; i < W.length; i++) {
      var row = W[i], s = b[i];
      for (var j = 0; j < x.length; j++) s += row[j] * x[j];
      out[i] = s;
    }
    return out;
  }

  function leakyRelu(x, alpha) {
    var out = new Array(x.length);
    for (var i = 0; i < x.length; i++) {
      var v = x[i];
      out[i] = v > 0 ? v : alpha * v;
    }
    return out;
  }

  function tanh(x) {
    var out = new Array(x.length);
    for (var i = 0; i < x.length; i++) out[i] = Math.tanh(x[i]);
    return out;
  }

  function sigmoid(v) {
    return 1 / (1 + Math.exp(-v));
  }

  // -- weights -------------------------------------------------------------
  // data: a parsed gan-weights-v1 JSON object (the file format written
  // by GAN.save_weights in src/gan.py). Validates the format tag and
  // the four layer shapes; returns a compact model object.
  function loadWeights(data) {
    if (!data || data.format !== "gan-weights-v1") {
      throw new Error("gan.js: unknown weights format " +
        JSON.stringify(data && data.format));
    }
    var latent = data.latent_dim, hidden = data.hidden_dim,
        image = data.image_dim;
    function layer(net, name, outSize, inSize) {
      var saved = data[net][name];
      if (!saved || saved.W.length !== outSize ||
          saved.W[0].length !== inSize || saved.b.length !== outSize) {
        throw new Error("gan.js: " + net + "." + name + " shape mismatch " +
          "(stored " + (saved && saved.W.length) + "x" +
          (saved && saved.W[0] && saved.W[0].length) +
          ", expected " + outSize + "x" + inSize + ")");
      }
      return { W: saved.W, b: saved.b };
    }
    var g1 = layer("generator", "fc1", hidden, latent);
    var g2 = layer("generator", "fc2", image, hidden);
    var d1 = layer("discriminator", "fc1", hidden, image);
    var d2 = layer("discriminator", "fc2", 1, hidden);
    var alpha = (typeof data.alpha === "number") ? data.alpha : 0.2;
    var params = (latent * hidden + hidden) + (hidden * image + image) +
                 (image * hidden + hidden) + (hidden * 1 + 1);
    return {
      latentDim: latent, hiddenDim: hidden, imageDim: image,
      alpha: alpha, seed: data.seed, params: params,
      g1: g1, g2: g2, d1: d1, d2: d2
    };
  }

  // -- forward passes ------------------------------------------------------
  // z: array of latent_dim standard-normal values.
  // Returns 784 values in [-1, 1] (tanh range, same as training).
  function generate(model, z) {
    if (z.length !== model.latentDim) {
      throw new Error("gan.js: noise vector must have length " +
        model.latentDim + ", got " + z.length);
    }
    var h = leakyRelu(dense(model.g1.W, model.g1.b, z), model.alpha);
    return tanh(dense(model.g2.W, model.g2.b, h));
  }

  // x: array of 784 values in [-1, 1]. Returns P(image is real).
  function discriminate(model, x) {
    if (x.length !== model.imageDim) {
      throw new Error("gan.js: image must have length " +
        model.imageDim + ", got " + x.length);
    }
    var h = leakyRelu(dense(model.d1.W, model.d1.b, x), model.alpha);
    return sigmoid(dense(model.d2.W, model.d2.b, h)[0]);
  }

  // -- noise ---------------------------------------------------------------
  // Standard-normal samples via Box-Muller on Math.random (the demo's
  // live path). Python's sample_noise uses random.gauss -- same
  // distribution, different draws; exact values never matter here.
  function sampleNoise(n) {
    var out = [];
    while (out.length < n) {
      var u1 = Math.random(), u2 = Math.random();
      if (u1 <= 0) continue; // log(0) guard
      var r = Math.sqrt(-2 * Math.log(u1));
      var t = 2 * Math.PI * u2;
      out.push(r * Math.cos(t));
      if (out.length < n) out.push(r * Math.sin(t));
    }
    return out.slice(0, n);
  }

  // -- display -------------------------------------------------------------
  // Generator output lives in [-1, 1]; MNIST pixels are 0 (black) to
  // 255 (white) the same way the training data was scaled.
  function toPixels(img) {
    var px = new Array(img.length);
    for (var i = 0; i < img.length; i++) {
      px[i] = Math.max(0, Math.min(255,
        Math.round((img[i] + 1) / 2 * 255)));
    }
    return px;
  }

  var api = {
    loadWeights: loadWeights,
    generate: generate,
    discriminate: discriminate,
    sampleNoise: sampleNoise,
    toPixels: toPixels
  };
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  }
  root.GANJS = api;
})(typeof window !== "undefined" ? window : globalThis);
