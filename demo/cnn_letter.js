/* cnn_letter.js -- CNN forward pass for the "Draw a letter" demo.
   A tiny CNN (14x14x1 -> Conv2D(8, 3x3, ReLU) -> MaxPool2D(2x2)
   -> flatten (288) -> Dense(64, ReLU) -> Dense(26, softmax)) trained
   on the FULL EMNIST Letters dataset (124,800 images, A-Z) by
   benchmarks/run_emnist_letters.py, running ENTIRELY in the browser
   in plain JavaScript. No libraries, no network calls, no build step.

   This is the letter counterpart of demo/cnn_digit.js: the same
   forward pass, the same preprocessing (the browser canvas fits the
   ink bbox into a 20x20 box centred in a 28x28 grid, then 2x2
   mean-pools to 14x14 with ink = 1, background = 0 -- see
   demo/digit.js canvasToInput), only the output layer has 26 units
   (A-Z) instead of 10. EMNIST images are stored transposed, so the
   training loader transposes them to upright first (see
   benchmarks/run_emnist_letters.py); a hand-drawn letter on the
   canvas is already upright, so the demo needs no transpose.

   The pure maths (cnnLetterForward / cnnPredictLetter) has no DOM
   code, so it can be verified with node -- see
   tools/verify_letters_js.js.
*/

'use strict';

// ---- pure inference (no DOM) -------------------------------------------
function cnnLetterSoftmax(logits) {
  const m = Math.max.apply(null, logits);
  const exps = logits.map((z) => Math.exp(z - m));
  const s = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / s);
}

// input: 196 numbers in [0, 1] (14x14 downscaled letter, row-major).
// weights: LETTER_WEIGHTS from letter_weights.js, with
//   convW: [8][1][3][3], convB: [8],
//   W1: [64][288], b1: [64], W2: [26][64], b2: [26].
// Returns 26 probabilities (index 0 = 'A' ... index 25 = 'Z').
function cnnLetterForward(input, weights) {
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
  // Python flatten3d() in benchmarks/run_emnist_letters.py.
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
  // Dense(26, softmax).
  const logits = new Array(26);
  for (let j = 0; j < 26; j++) {
    let z = weights.b2[j];
    const row = weights.W2[j];
    for (let i = 0; i < 64; i++) z += row[i] * h[i];
    logits[j] = z;
  }
  return cnnLetterSoftmax(logits);
}

const LETTERS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ';

function cnnPredictLetter(input, weights) {
  const probs = cnnLetterForward(input, weights || LETTER_WEIGHTS);
  let best = 0;
  for (let i = 1; i < 26; i++) if (probs[i] > probs[best]) best = i;
  return { letter: LETTERS[best], index: best, confidence: probs[best], probs };
}

// Node.js export (ignored by browsers).
if (typeof module !== 'undefined' && module.exports) {
  module.exports = { cnnLetterForward, cnnPredictLetter, cnnLetterSoftmax, LETTERS };
}
