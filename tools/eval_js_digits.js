#!/usr/bin/env node
/* eval_js_digits.js -- measure the JavaScript digit model's accuracy
   on real MNIST test vectors, headlessly.

   The vectors file is a JSON object {"vectors": [{"label": int,
   "input": [196 floats in [0, 1]]}]} — export it from Python, e.g.
   by downscaling MNIST test images exactly as demo/digit.js expects
   (28x28 -> 2x2 mean-pool -> 14x14, /255).

   This measures the JS port itself (weights + forward pass + the
   preprocessing the vectors already carry), not the Python model:
   a disagreement between this number and the Python model's accuracy
   on the same vectors would mean the port is wrong.

   Usage: node tools/eval_js_digits.js <vectors.json>
*/
'use strict';

const fs = require('fs');
const path = require('path');

const ROOT = path.join(__dirname, '..');
const { DIGIT_WEIGHTS, DIGIT_MODEL_INFO } = require(path.join(
  ROOT, 'demo', 'digit_weights.js'));
const { predictDigit } = require(path.join(ROOT, 'demo', 'digit.js'));

const vectorsPath = process.argv[2];
if (!vectorsPath) {
  console.error('usage: node tools/eval_js_digits.js <vectors.json>');
  process.exit(2);
}
const data = JSON.parse(fs.readFileSync(vectorsPath, 'utf8'));
const vectors = data.vectors;
console.log(`Digit model info: ${JSON.stringify(DIGIT_MODEL_INFO)}`);
console.log(`Evaluating JS digit model on ${vectors.length} vectors ...`);

let correct = 0;
const perClass = Array.from({ length: 10 }, () => [0, 0]);
for (const v of vectors) {
  const { digit } = predictDigit(v.input, DIGIT_WEIGHTS);
  perClass[v.label][1]++;
  if (digit === v.label) {
    correct++;
    perClass[v.label][0]++;
  }
}
const acc = correct / vectors.length;
console.log(`JS accuracy: ${(acc * 100).toFixed(2)}% (${correct}/${vectors.length})`);
console.log('per-class accuracy (%):');
console.log('  ' + perClass.map(([c, t]) =>
  (t ? (c / t * 100).toFixed(1) : '  - ').padStart(5)).join(' '));
