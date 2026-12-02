#!/usr/bin/env node
/* verify_digit_model.js -- headless check that the JavaScript digit
   inference reproduces the Python model exactly.

   Loads demo/digit_weights.js + demo/digit.js, runs predictDigit on the
   20 MNIST test vectors tools/export_digit_model.py saved (with the
   Python model's prediction for each), and fails if any JS prediction
   disagrees with Python's, or any probability differs by more than 1e-4
   (weights/inputs are stored rounded to 6 decimals, so tiny diffs are
   expected -- disagreements are not).

   Also sanity-checks the XOR demo network (demo/nn.js) still trains to
   100%, so a digit change can never silently break the XOR visualizer.

   Usage: node tools/verify_digit_model.js
*/
'use strict';

const fs = require('fs');
const path = require('path');

const ROOT = path.join(__dirname, '..');
const { DIGIT_WEIGHTS } = require(path.join(ROOT, 'demo', 'digit_weights.js'));
const { predictDigit } = require(path.join(ROOT, 'demo', 'digit.js'));
const { trainXOR } = require(path.join(ROOT, 'demo', 'nn.js'));

let failures = 0;
function check(cond, msg) {
  if (cond) {
    console.log(`  ok   ${msg}`);
  } else {
    failures++;
    console.log(`  FAIL ${msg}`);
  }
}

console.log('Digit model: JS vs Python predictions');
const checkData = JSON.parse(
  fs.readFileSync(path.join(__dirname, 'digit_check_vectors.json'), 'utf8')
);
let maxProbDiff = 0;
let agree = 0;
for (const v of checkData.vectors) {
  const { digit, probs } = predictDigit(v.input, DIGIT_WEIGHTS);
  const diff = Math.max(...probs.map((p, i) => Math.abs(p - v.python_probs[i])));
  if (diff > maxProbDiff) maxProbDiff = diff;
  if (digit !== v.python_pred) {
    failures++;
    console.log(
      `  FAIL vector label=${v.label}: JS=${digit} Python=${v.python_pred}`
    );
  } else {
    agree++;
  }
}
check(
  agree === checkData.vectors.length,
  `${agree}/${checkData.vectors.length} JS predictions match Python`
);
check(
  maxProbDiff < 1e-4,
  `max probability difference vs Python: ${maxProbDiff.toExponential(2)} (< 1e-4)`
);

console.log('Digit model: sanity checks');
const blank = predictDigit(new Array(196).fill(0), DIGIT_WEIGHTS);
check(
  Number.isFinite(blank.confidence) &&
    blank.probs.every((p) => Number.isFinite(p) && p >= 0 && p <= 1) &&
    Math.abs(blank.probs.reduce((a, b) => a + b, 0) - 1) < 1e-9,
  `blank input gives valid probabilities (sums to 1, predicts ${blank.digit})`
);
const solid = predictDigit(new Array(196).fill(1), DIGIT_WEIGHTS);
check(
  Number.isFinite(solid.confidence),
  `solid-black input gives a finite prediction (${solid.digit})`
);
check(
  DIGIT_WEIGHTS.W1.length === 48 && DIGIT_WEIGHTS.W1[0].length === 196 &&
    DIGIT_WEIGHTS.W2.length === 10 && DIGIT_WEIGHTS.W2[0].length === 48,
  `weight shapes are 196->48->10 (W1 ${DIGIT_WEIGHTS.W1.length}x${DIGIT_WEIGHTS.W1[0].length}, ` +
    `W2 ${DIGIT_WEIGHTS.W2.length}x${DIGIT_WEIGHTS.W2[0].length})`
);

console.log('XOR demo: still intact');
const xor = trainXOR(42);
check(xor.accuracy === 1, `trainXOR(42) accuracy ${(xor.accuracy * 100).toFixed(0)}% (4/4)`);
check(xor.net.classify([0, 0]) === 0 && xor.net.classify([0, 1]) === 1 &&
  xor.net.classify([1, 0]) === 1 && xor.net.classify([1, 1]) === 0,
  'XOR network classifies all four corners correctly');

console.log(failures === 0 ? 'ALL CHECKS PASSED' : `${failures} CHECK(S) FAILED`);
process.exit(failures === 0 ? 0 : 1);
