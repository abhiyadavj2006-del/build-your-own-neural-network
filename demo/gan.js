/* gan.js -- the GAN v6 conditional DCGAN, running in plain
 * JavaScript.
 *
 * This is a faithful port of the generator in src/gan_v5.py
 * (Generator5, reused unchanged by src/gan_v6.py) and the
 * discriminator in src/gan_v4.py (Discriminator4):
 *
 *   Generator:     z(100) + one-hot(digit) -> Dense 1568
 *                  (LeakyReLU 0.2) -> 32x7x7 -> upsample x2 ->
 *                  Conv 32->16 3x3 (LeakyReLU) -> upsample x2 ->
 *                  Conv 16->8 3x3 (LeakyReLU) -> Conv 8->1 3x3
 *                  (tanh) -> 28x28 image in [-1, 1]
 *   Discriminator: Conv 1->16 3x3 s2 (LeakyReLU) -> Conv 16->32
 *                  3x3 s2 (LeakyReLU) -> Dense 1568->1 (sigmoid)
 *
 * Weight layouts match the Python flat lists exactly: dense W is
 * row-major (out x in); conv W is (F, C*3*3) in (f, c, u, v)
 * order with "same" padding (pad amounts computed like
 * BatchedConv2D._pad_amounts, including the asymmetric pad the
 * stride-2 discriminator convs use). Generated pixels therefore
 * match the Python model to within float rounding (verified by
 * tests/test_demo_gan.py via tools/gan_demo_check.js).
 *
 * The demo weights ship in this repo as
 * demo/gan_soup_weights.js (the 0.5*v6 + 0.5*ep17 average,
 * exported by tools/export_gan_soup_weights.py, floats rounded
 * to 6 decimals; plain v6 remains in demo/gan_v6_weights.js)
 * and are passed to loadWeights() here. No libraries, no
 * WebAssembly, no build step.
 *
 * Works in the browser (window.GANJS) and under node
 * (module.exports) -- the node path is how the port is verified
 * against the Python model.
 */
(function (root) {
  "use strict";

  // -- layers ---------------------------------------------------------------
  // Dense: out[o] = b[o] + dot(W[o*inSize .. o*inSize+inSize), x).
  function dense(W, b, x, outSize, inSize) {
    var out = new Array(outSize);
    for (var o = 0; o < outSize; o++) {
      var base = o * inSize, s = b[o];
      for (var i = 0; i < inSize; i++) s += W[base + i] * x[i];
      out[o] = s;
    }
    return out;
  }

  // Conv2D 3x3 "same" padding, stride 1 or 2. X flat (C, H, W) ->
  // flat (F, OH, OW). W flat (F, C*9) in (f, c, u, v) order.
  function conv3x3(W, b, X, C, H, Wd, F, stride) {
    var OH = Math.ceil(H / stride), OW = Math.ceil(Wd / stride);
    var padH = Math.max((OH - 1) * stride + 3 - H, 0);
    var padW = Math.max((OW - 1) * stride + 3 - Wd, 0);
    var pt = Math.floor(padH / 2), pl = Math.floor(padW / 2);
    var out = new Array(F * OH * OW);
    var K = C * 9;
    for (var f = 0; f < F; f++) {
      var wBase = f * K, bf = b[f];
      for (var i = 0; i < OH; i++) {
        for (var j = 0; j < OW; j++) {
          var s = bf;
          for (var c = 0; c < C; c++) {
            var xBase = c * H * Wd, kBase = wBase + c * 9;
            for (var u = 0; u < 3; u++) {
              var ih = i * stride + u - pt;
              if (ih < 0 || ih >= H) continue;
              var rowBase = xBase + ih * Wd, kk = kBase + u * 3;
              for (var v = 0; v < 3; v++) {
                var iw = j * stride + v - pl;
                if (iw < 0 || iw >= Wd) continue;
                s += W[kk + v] * X[rowBase + iw];
              }
            }
          }
          out[(f * OH + i) * OW + j] = s;
        }
      }
    }
    return out;
  }

  // Nearest-neighbour x2 upsample: (C, H, W) -> (C, 2H, 2W).
  function upsample2(X, C, H, Wd) {
    var out = new Array(C * 2 * H * 2 * Wd);
    for (var c = 0; c < C; c++) {
      for (var h = 0; h < H; h++) {
        var src = (c * H + h) * Wd;
        var dst = (c * 2 * H + 2 * h) * 2 * Wd;
        for (var w = 0; w < Wd; w++) {
          var v = X[src + w];
          out[dst + 2 * w] = v;
          out[dst + 2 * w + 1] = v;
          out[dst + 2 * Wd + 2 * w] = v;
          out[dst + 2 * Wd + 2 * w + 1] = v;
        }
      }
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

  // -- weights -------------------------------------------------------------
  // data: a parsed gan-v6-weights-v1 object (the format written by
  // GANv6.save_weights in src/gan_v6.py, and shipped to the browser
  // as GAN_SOUP_WEIGHTS in demo/gan_soup_weights.js). Validates the
  // format tag and every layer shape; returns a compact model.
  function loadWeights(data) {
    if (!data || data.format !== "gan-v6-weights-v1") {
      throw new Error("gan.js: unknown weights format " +
        JSON.stringify(data && data.format));
    }
    var latent = data.latent_dim, nClasses = data.n_classes;
    // Corrupt-shape guard: the header fields drive every expected
    // length below, so a mangled latent_dim / n_classes / alpha
    // must fail here with a clear message (the page turns any
    // loadWeights throw into its did-not-load status), not load a
    // model that generates NaN pixels. n_classes is fixed at 10:
    // the page picker asks for digits 0..9.
    if (!Number.isInteger(latent) || latent <= 0 ||
        nClasses !== 10 ||
        (data.alpha !== undefined &&
         (typeof data.alpha !== "number" ||
          !Number.isFinite(data.alpha)))) {
      throw new Error("gan.js: corrupt weights header " +
        "(latent_dim " + JSON.stringify(latent) + ", n_classes " +
        JSON.stringify(nClasses) + ", alpha " +
        JSON.stringify(data.alpha) + ")");
    }
    function finiteVec(v, n) {
      if (!Array.isArray(v) || v.length !== n) return false;
      for (var i = 0; i < n; i++) {
        if (typeof v[i] !== "number" || !Number.isFinite(v[i])) {
          return false;
        }
      }
      return true;
    }
    function layer(net, name, wLen, bLen) {
      var saved = data[net] && data[net][name];
      if (!saved || !finiteVec(saved.W, wLen) ||
          !finiteVec(saved.b, bLen)) {
        throw new Error("gan.js: " + net + "." + name + " shape mismatch " +
          "(stored W " + (saved && saved.W && saved.W.length) + " b " +
          (saved && saved.b && saved.b.length) + ", expected W " + wLen +
          " b " + bLen + ")");
      }
      return { W: saved.W, b: saved.b };
    }
    var gFc1 = layer("generator", "fc1", 1568 * (latent + nClasses), 1568);
    var gConv1 = layer("generator", "conv1", 16 * 32 * 9, 16);
    var gConv2 = layer("generator", "conv2", 8 * 16 * 9, 8);
    var gConv3 = layer("generator", "conv3", 1 * 8 * 9, 1);
    var dConv1 = layer("discriminator", "conv1", 16 * 1 * 9, 16);
    var dConv2 = layer("discriminator", "conv2", 32 * 16 * 9, 32);
    var dFc = layer("discriminator", "fc", 1568, 1);
    var alpha = (typeof data.alpha === "number") ? data.alpha : 0.2;
    var params = 0;
    [gFc1, gConv1, gConv2, gConv3, dConv1, dConv2, dFc].forEach(
      function (l) { params += l.W.length + l.b.length; });
    return {
      latentDim: latent, nClasses: nClasses, alpha: alpha,
      params: params,
      gFc1: gFc1, gConv1: gConv1, gConv2: gConv2, gConv3: gConv3,
      dConv1: dConv1, dConv2: dConv2, dFc: dFc
    };
  }

  // -- forward passes ------------------------------------------------------
  // z: array of latent_dim standard-normal values; digit: 0..9.
  // Returns 784 values in [-1, 1] (tanh range, same as training).
  function generate(model, z, digit) {
    if (z.length !== model.latentDim) {
      throw new Error("gan.js: noise vector must have length " +
        model.latentDim + ", got " + z.length);
    }
    if (digit < 0 || digit >= model.nClasses ||
        Math.floor(digit) !== digit) {
      throw new Error("gan.js: digit must be an integer in 0.." +
        (model.nClasses - 1) + ", got " + digit);
    }
    var x = z.slice();
    for (var c = 0; c < model.nClasses; c++) {
      x.push(c === digit ? 1 : 0);
    }
    var h = dense(model.gFc1.W, model.gFc1.b, x,
                  1568, model.latentDim + model.nClasses);
    h = leakyRelu(h, model.alpha);                    // 32x7x7
    h = upsample2(h, 32, 7, 7);                       // 32x14x14
    h = conv3x3(model.gConv1.W, model.gConv1.b, h, 32, 14, 14, 16, 1);
    h = leakyRelu(h, model.alpha);                    // 16x14x14
    h = upsample2(h, 16, 14, 14);                     // 16x28x28
    h = conv3x3(model.gConv2.W, model.gConv2.b, h, 16, 28, 28, 8, 1);
    h = leakyRelu(h, model.alpha);                    // 8x28x28
    h = conv3x3(model.gConv3.W, model.gConv3.b, h, 8, 28, 28, 1, 1);
    return tanh(h);                                   // 1x28x28
  }

  // x: array of 784 values in [-1, 1]. Returns P(image is real).
  // Honest note: this discriminator collapsed during v6 training
  // (it scores real and generated images alike, ~0.45) -- the
  // digit identity came from feature matching, not from fooling D.
  function discriminate(model, x) {
    if (x.length !== 784) {
      throw new Error("gan.js: image must have length 784, got " +
        x.length);
    }
    var h = conv3x3(model.dConv1.W, model.dConv1.b, x, 1, 28, 28, 16, 2);
    h = leakyRelu(h, model.alpha);                    // 16x14x14
    h = conv3x3(model.dConv2.W, model.dConv2.b, h, 16, 14, 14, 32, 2);
    h = leakyRelu(h, model.alpha);                    // 32x7x7
    var logit = dense(model.dFc.W, model.dFc.b, h, 1, 1568)[0];
    return 1 / (1 + Math.exp(-logit));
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
