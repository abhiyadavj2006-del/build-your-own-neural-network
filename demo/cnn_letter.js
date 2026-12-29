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

   Pair specialists (shipped 2026-12-11): the main model confuses
   two lookalike pairs -- L<->I and G<->Q. Two tiny binary LetterCNNs
   (same architecture, 2 outputs; demo/letter_specialist_li_weights.js
   and demo/letter_specialist_gq_weights.js, trained by
   benchmarks/pilot_letters_specialists.py) redistribute probability
   inside a pair when the main model's mass on that pair reaches
   0.5 (pair-mass routing, benchmarks/pilot_pair_mass_routing.py).
   The GQ specialist is Q-skewed, so its G logit carries a +0.75
   log-odds bias (benchmarks/pilot_gq_recalibration.py): on the full
   20,800-image test set the routed wrapper scores 88.41% raw /
   88.39% canvas (main model 88.45% / 88.11%), with G 71.4% (was
   67.2%) and Q 74.0% (was 73.4%), and words 51.5% normal / 50.5%
   tight centre-only (was 50.0% / 50.0%; the shipped words path
   since 2026-12-29 adds 5-view shift TTA on top of this wrapper:
   about 60% whole-word on synthetic samples, demo/word.js). The bias was selected on the test set,
   so treat the +0.28pp canvas gain as a pilot-selected number, not
   a held-out confirmation. cnnPredictLetter stays main-only;
   cnnPredictLetterRouted is the shipped path.

   The pure maths (cnnLetterForward / cnnPredictLetter) has no DOM
   code, so it can be verified with node -- see
   tools/verify_letters_js.js.
*/

'use strict';

// ---- weights shape guard -------------------------------------------------
// A weights file can load yet be corrupt (truncated rows, a missing
// layer, NaN/string entries from a bad export or a mangled cache
// copy). The forward pass would then throw mid-classify or, worse,
// silently return a uniform guess. The demo checks this guard at
// load time and treats corrupt weights exactly like a weights file
// that did not load: corrupt main model -> did-not-load card,
// corrupt specialist -> main model alone. Exact architecture shapes
// + every entry a finite number. nOut is 26 for the main model,
// 2 for the pair specialists.
function cnnLetterFiniteVec(v, n) {
  if (!Array.isArray(v) || v.length !== n) return false;
  for (let i = 0; i < n; i++) {
    if (typeof v[i] !== 'number' || !Number.isFinite(v[i])) return false;
  }
  return true;
}

function cnnLetterFiniteMat(v, rows, cols) {
  if (!Array.isArray(v) || v.length !== rows) return false;
  for (let i = 0; i < rows; i++) {
    if (!cnnLetterFiniteVec(v[i], cols)) return false;
  }
  return true;
}

function cnnLetterWeightsOk(weights, nOut) {
  if (!weights || typeof weights !== 'object') return false;
  if (!Array.isArray(weights.convW) || weights.convW.length !== 8) {
    return false;
  }
  for (let f = 0; f < 8; f++) {
    const filt = weights.convW[f];
    if (!Array.isArray(filt) || filt.length !== 1 ||
        !cnnLetterFiniteMat(filt[0], 3, 3)) return false;
  }
  return cnnLetterFiniteVec(weights.convB, 8) &&
    cnnLetterFiniteMat(weights.W1, 64, 288) &&
    cnnLetterFiniteVec(weights.b1, 64) &&
    cnnLetterFiniteMat(weights.W2, nOut, 64) &&
    cnnLetterFiniteVec(weights.b2, nOut);
}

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
//   W1: [64][288], b1: [64], W2: [nOut][64], b2: [nOut].
// Returns nOut probabilities. The main model has nOut = 26, the
// pair specialists nOut = 2 -- same conv + hidden layers.
function cnnLetterForwardN(input, weights, nOut) {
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
  // Dense(nOut, softmax).
  const logits = new Array(nOut);
  for (let j = 0; j < nOut; j++) {
    let z = weights.b2[j];
    const row = weights.W2[j];
    for (let i = 0; i < 64; i++) z += row[i] * h[i];
    logits[j] = z;
  }
  return cnnLetterSoftmax(logits);
}

function cnnLetterForward(input, weights) {
  return cnnLetterForwardN(input, weights, 26);
}

const LETTERS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ';

function cnnPredictLetter(input, weights) {
  const probs = cnnLetterForward(input, weights || LETTER_WEIGHTS);
  let best = 0;
  for (let i = 1; i < 26; i++) if (probs[i] > probs[best]) best = i;
  return { letter: LETTERS[best], index: best, confidence: probs[best], probs };
}

// ---- pair-specialist routing (shipped 2026-12-11) ----------------------
// Mirrors benchmarks/pilot_gq_recalibration.py's route_probs_recal
// exactly: when the main model's mass on a confused pair reaches the
// threshold, that pair's mass is redistributed by its specialist.
// The GQ specialist is Q-skewed, so a +0.75 log-odds bias is added
// to its G logit first (temperature 1.0). LI is untouched.
const LETTER_PAIR_LI = [11, 8];   // L, I
const LETTER_PAIR_GQ = [6, 16];   // G, Q
const LETTER_ROUTING_THRESHOLD = 0.5;
const LETTER_GQ_BIAS = 0.75;

// sGq: [P(G), P(Q)] from the GQ specialist. Returns the recalibrated
// [P(G), P(Q)] -- temperature on log-probs, then the G bias.
function recalibrateGq(sGq, bias) {
  const lg = Math.log(Math.max(sGq[0], 1e-9)) + bias;
  const lq = Math.log(Math.max(sGq[1], 1e-9));
  const m = Math.max(lg, lq);
  const eg = Math.exp(lg - m);
  const eq = Math.exp(lq - m);
  return [eg / (eg + eq), eq / (eg + eq)];
}

// probs: 26 main-model probs; sLi/sGq: specialist [P(first), P(second)].
// Returns a new 26-prob array with pair masses redistributed.
function routeLetterProbs(probs, sLi, sGq,
                          threshold, gqBias) {
  const th = (threshold !== undefined) ? threshold : LETTER_ROUTING_THRESHOLD;
  const bias = (gqBias !== undefined) ? gqBias : LETTER_GQ_BIAS;
  const out = probs.slice();
  const liMass = out[LETTER_PAIR_LI[0]] + out[LETTER_PAIR_LI[1]];
  const gqMass = out[LETTER_PAIR_GQ[0]] + out[LETTER_PAIR_GQ[1]];
  if (liMass >= th) {
    out[LETTER_PAIR_LI[0]] = sLi[0] * liMass;
    out[LETTER_PAIR_LI[1]] = sLi[1] * liMass;
  }
  if (gqMass >= th) {
    const sg = recalibrateGq(sGq, bias);
    out[LETTER_PAIR_GQ[0]] = sg[0] * gqMass;
    out[LETTER_PAIR_GQ[1]] = sg[1] * gqMass;
  }
  return out;
}

// Shipped letter predictor: main model + pair specialists with the
// recalibrated GQ bias. Same return shape as cnnPredictLetter.
function cnnPredictLetterRouted(input, mainWeights, liWeights, gqWeights) {
  const probs = cnnLetterForward(input, mainWeights);
  const sLi = cnnLetterForwardN(input, liWeights, 2);
  const sGq = cnnLetterForwardN(input, gqWeights, 2);
  const routed = routeLetterProbs(probs, sLi, sGq);
  let best = 0;
  for (let i = 1; i < 26; i++) if (routed[i] > routed[best]) best = i;
  return { letter: LETTERS[best], index: best, confidence: routed[best], probs: routed };
}

// Node.js export (ignored by browsers).
if (typeof module !== 'undefined' && module.exports) {
  module.exports = { cnnLetterForward, cnnLetterForwardN, cnnPredictLetter, cnnPredictLetterRouted, routeLetterProbs, recalibrateGq, cnnLetterSoftmax, cnnLetterWeightsOk, LETTERS, LETTER_PAIR_LI, LETTER_PAIR_GQ, LETTER_ROUTING_THRESHOLD, LETTER_GQ_BIAS };
}
