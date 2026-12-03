#!/usr/bin/env node
/* eval_cnn_mouse_style.js -- score the mouse-style synthetic set through
   the REAL JavaScript CNN pipeline (demo/cnn_digit.js cnnPredictDigit
   + the canvas bbox transform from tools/verify_all_digits.js), the
   same code the browser runs. The CNN counterpart of
   tools/eval_mouse_style.js (which scores the old MLP demo).

   Usage: node tools/eval_cnn_mouse_style.js [vectors.json]
   Default vectors: tools/mouse_style_vectors.json
*/
'use strict';

const fs = require('fs');
const path = require('path');

const ROOT = path.join(__dirname, '..');
const { canvasInput } = require(path.join(__dirname, 'verify_all_digits.js'));
const { cnnPredictDigit } = require(path.join(ROOT, 'demo', 'cnn_digit.js'));
const { CNN_DIGIT_WEIGHTS, CNN_DIGIT_MODEL_INFO } = require(path.join(ROOT, 'demo', 'cnn_digit_weights.js'));

const file = process.argv[2] || path.join(__dirname, 'mouse_style_vectors.json');
const data = JSON.parse(fs.readFileSync(file, 'utf8'));

console.log(`Mouse-style set through the JS CNN pipeline (weights: raw ${CNN_DIGIT_MODEL_INFO.testAccuracy}, canvas ${CNN_DIGIT_MODEL_INFO.canvasAccuracy})`);
const per = Array.from({ length: 10 }, () => ({ correct: 0, total: 0, as: {} }));
for (const v of data.vectors) {
  const input = canvasInput(v.pixels28, false);
  const { digit } = cnnPredictDigit(input, CNN_DIGIT_WEIGHTS);
  const p = per[v.label];
  p.total++;
  p.as[digit] = (p.as[digit] || 0) + 1;
  if (digit === v.label) p.correct++;
}
let correct = 0, total = 0;
for (let d = 0; d <= 9; d++) {
  const p = per[d];
  correct += p.correct; total += p.total;
  const conf = Object.entries(p.as).sort((a, b) => b[1] - a[1]);
  console.log(`  ${d}: ${p.correct}/${p.total} (${(p.correct / p.total * 100).toFixed(1)}%)  predicted as: ${JSON.stringify(Object.fromEntries(conf))}`);
}
console.log(`TOTAL (JS pipeline): ${correct}/${total} = ${(correct / total * 100).toFixed(1)}%`);
const weak = per.map((p, d) => [d, p.correct / p.total]).filter(([, a]) => a < 0.8).map(([d]) => d);
if (weak.length) console.log(`WEAK DIGITS (<80%): ${weak}`);
process.exit(weak.length ? 1 : 0);
