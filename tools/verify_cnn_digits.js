#!/usr/bin/env node
/* verify_cnn_digits.js -- headless per-digit check of the CNN digit demo.

   The CNN counterpart of tools/verify_all_digits.js (which checks the
   old MLP demo). Tests every digit 0-9 through the canvas-equivalent
   pipeline, not just on raw MNIST vectors:

   1. Real MNIST test images (tools/digit_all_digits_vectors.json, first
      5 of each class as raw 28x28 pixels): bbox-fit into a 20x20 box
      centred in 28x28 with bilinear resampling (the exact transform
      demo/digit.js does with drawImage), then 2x2 mean-pool to 14x14.
      The same transform is also applied with a 3x3 dilation first, to
      mimic thick hand-drawn strokes.
   2. Programmatic stroke-drawn digits (from verify_all_digits.js --
      INDEPENDENT stroke primitives, different code and shapes from
      tools/synth_digits.py, e.g. the open 4 diagonal runs the other
      way): each digit 0-9 drawn honestly from stroke primitives on a
      28x28 grid, then run through the same bbox pipeline.

   Check 2 is the strongest offline proxy for real handwriting: it
   does not share code with the training-data generator, so a good
   score here is not circular. The real browser test is still the
   final word (this script cannot browse).

   Usage: node tools/verify_cnn_digits.js   (exit 1 if any digit fails
   every one of its checks; per-digit results are printed honestly)
*/
'use strict';

const fs = require('fs');
const path = require('path');

const ROOT = path.join(__dirname, '..');
const { CNN_DIGIT_WEIGHTS, CNN_DIGIT_MODEL_INFO } = require(path.join(ROOT, 'demo', 'cnn_digit_weights.js'));
const { cnnPredictDigit } = require(path.join(ROOT, 'demo', 'cnn_digit.js'));
const { canvasInput, strokeDigit } = require(path.join(__dirname, 'verify_all_digits.js'));

function main() {
  console.log(`CNN digit model: ${JSON.stringify(CNN_DIGIT_MODEL_INFO)}`);
  const data = JSON.parse(fs.readFileSync(path.join(__dirname, 'digit_all_digits_vectors.json'), 'utf8'));
  const perDigit = Array.from({ length: 10 }, () => ({ mnist: [0, 0], mnistDil: [0, 0], stroke: [0, 0], fails: [] }));

  console.log('A. Real MNIST test images through the canvas bbox pipeline (5/class):');
  for (const v of data.vectors) {
    for (const [key, dil] of [['mnist', false], ['mnistDil', true]]) {
      const input = canvasInput(v.pixels28, dil);
      const { digit, confidence } = cnnPredictDigit(input, CNN_DIGIT_WEIGHTS);
      const slot = perDigit[v.label][key];
      slot[1]++;
      if (digit === v.label) slot[0]++;
      else perDigit[v.label].fails.push(`${key}: pred ${digit} (${(confidence * 100).toFixed(1)}%)`);
    }
  }

  console.log('B. Programmatic stroke-drawn digits through the same pipeline (independent primitives):');
  for (let d = 0; d <= 9; d++) {
    for (const g of strokeDigit(d)) {
      const input = canvasInput(g, false);
      const { digit, confidence } = cnnPredictDigit(input, CNN_DIGIT_WEIGHTS);
      perDigit[d].stroke[1]++;
      if (digit === d) perDigit[d].stroke[0]++;
      else perDigit[d].fails.push(`stroke: pred ${digit} (${(confidence * 100).toFixed(1)}%)`);
    }
  }

  console.log('\nPer-digit results (correct/total):');
  console.log('digit | MNIST bbox | MNIST bbox+dilate | stroke-drawn | verdict');
  let anyDigitAllFail = false;
  for (let d = 0; d <= 9; d++) {
    const p = perDigit[d];
    const ok = p.mnist[0] > 0 || p.mnistDil[0] > 0 || p.stroke[0] > 0;
    if (!ok) anyDigitAllFail = true;
    const verdict = p.fails.length === 0 ? 'PASS' : (ok ? 'PARTIAL' : 'FAIL');
    console.log(`  ${d}   |   ${p.mnist[0]}/${p.mnist[1]}    |       ${p.mnistDil[0]}/${p.mnistDil[1]}       |     ${p.stroke[0]}/${p.stroke[1]}     | ${verdict}` +
      (p.fails.length ? `   [${p.fails.join('; ')}]` : ''));
  }
  const tot = perDigit.reduce((a, p) => [a[0] + p.mnist[0] + p.mnistDil[0] + p.stroke[0], a[1] + p.mnist[1] + p.mnistDil[1] + p.stroke[1]], [0, 0]);
  console.log(`\nTOTAL: ${tot[0]}/${tot[1]} correct (${(tot[0] / tot[1] * 100).toFixed(1)}%)`);
  console.log(anyDigitAllFail ? 'RESULT: FAIL -- at least one digit failed every check' : 'RESULT: every digit recognised at least once through the canvas pipeline');
  process.exit(anyDigitAllFail ? 1 : 0);
}

if (require.main === module) main();
