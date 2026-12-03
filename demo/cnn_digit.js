/* cnn_digit.js -- CNN forward pass for the "Draw a digit" demo.
   A tiny CNN (14x14x1 -> Conv2D(8, 3x3, ReLU) -> MaxPool2D(2x2)
   -> flatten (288) -> Dense(64, ReLU) -> Dense(10, softmax)) trained
   on real MNIST by tools/export_cnn_digit_model.py, running ENTIRELY
   in the browser in plain JavaScript. No libraries, no network calls,
   no build step.

   Why a CNN: the MLP demo (demo/digit.js) was fragile on real
   hand-drawn digits -- a 2 px shift alone collapsed its accuracy,
   and two rounds of augmented retraining still failed the live
   browser test 0/6. Convolution + pooling give the network real
   translation invariance, so a hand-drawn digit is recognised
   wherever it lands in the box. Same preprocessing as the MLP demo:
   the browser canvas fits the ink bbox into a 20x20 box centred in
   a 28x28 grid, then 2x2 mean-pools to 14x14 with ink = 1,
   background = 0 (see demo/digit.js canvasToInput).

   The pure maths (cnnDigitForward / cnnPredictDigit) has no DOM
   code, so it can be verified with node -- see
   tools/verify_cnn_digits.js.
*/

'use strict';

// ---- pure inference (no DOM) -------------------------------------------
function cnnSoftmax(logits) {
  const m = Math.max.apply(null, logits);
  const exps = logits.map((z) => Math.exp(z - m));
  const s = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / s);
}

// input: 196 numbers in [0, 1] (14x14 downscaled digit, row-major).
// weights: CNN_DIGIT_WEIGHTS from cnn_digit_weights.js, with
//   convW: [8][1][3][3], convB: [8],
//   W1: [64][288], b1: [64], W2: [10][64], b2: [10].
// Returns 10 probabilities.
function cnnDigitForward(input, weights) {
  const convW = weights.convW, convB = weights.convB;
  // Conv2D, valid padding, 3x3, stride 1: 14x14 -> 12x12 per filter.
  // ReLU is folded in here (negative outputs become 0).
  const conv = new Array(8);
  for (let f = 0; f < 8; f++) {
    const Wf = convW[f][0];
    const bf = convB[f];
    const out = new Array(144);
    for (let i = 0; i < 12; i++) {
      for (let j = 0; j < 12; j++) {
        let total = bf;
        for (let u = 0; u < 3; u++) {
          const row = (i + u) * 14 + j;
          const Wr = Wf[u];
          total += input[row] * Wr[0]
                 + input[row + 1] * Wr[1]
                 + input[row + 2] * Wr[2];
        }
        out[i * 12 + j] = total > 0 ? total : 0;
      }
    }
    conv[f] = out;
  }
  // MaxPool2D 2x2, stride 2: 12x12 -> 6x6 per filter.
  // Flatten channel-major (filter, row, col) -- same order as the
  // Python flatten3d() in benchmarks/run_cnn.py.
  const flat = new Array(288);
  let k = 0;
  for (let f = 0; f < 8; f++) {
    const ch = conv[f];
    for (let i = 0; i < 6; i++) {
      for (let j = 0; j < 6; j++) {
        const a = ch[(2 * i) * 12 + 2 * j];
        const b = ch[(2 * i) * 12 + 2 * j + 1];
        const c = ch[(2 * i + 1) * 12 + 2 * j];
        const d = ch[(2 * i + 1) * 12 + 2 * j + 1];
        flat[k++] = Math.max(a, b, c, d);
      }
    }
  }
  // Dense(64, ReLU).
  const h = new Array(64);
  for (let i = 0; i < 64; i++) {
    let z = weights.b1[i];
    const row = weights.W1[i];
    for (let j = 0; j < 288; j++) z += row[j] * flat[j];
    h[i] = z > 0 ? z : 0;
  }
  // Dense(10, softmax).
  const logits = new Array(10);
  for (let j = 0; j < 10; j++) {
    let z = weights.b2[j];
    const row = weights.W2[j];
    for (let i = 0; i < 64; i++) z += row[i] * h[i];
    logits[j] = z;
  }
  return cnnSoftmax(logits);
}

function cnnPredictDigit(input, weights) {
  const probs = cnnDigitForward(input, weights || CNN_DIGIT_WEIGHTS);
  let best = 0;
  for (let i = 1; i < 10; i++) if (probs[i] > probs[best]) best = i;
  return { digit: best, confidence: probs[best], probs };
}

// Node.js export (ignored by browsers).
if (typeof module !== 'undefined' && module.exports) {
  module.exports = { cnnDigitForward, cnnPredictDigit, cnnSoftmax };
}
