#!/usr/bin/env node
/* verify_all_digits.js -- headless per-digit check of the digit demo.

   The 2026-12-02 real-browser defect: a clearly drawn "7" was read as
   "3" at 99.6%. The cause was a train/inference mismatch -- MNIST is
   mass-centred, the canvas centres by bounding box -- so this script
   tests every digit 0-9 THROUGH the canvas-equivalent pipeline, not
   just on raw MNIST vectors:

   1. Real MNIST test images (tools/digit_all_digits_vectors.json, first
      5 of each class as raw 28x28 pixels): bbox-fit into a 20x20 box
      centred in 28x28 with bilinear resampling (the exact transform
      demo/digit.js does with drawImage), then 2x2 mean-pool to 14x14.
      The same transform is also applied with a 3x3 dilation first, to
      mimic thick hand-drawn strokes.
   2. Programmatic stroke-drawn digits: each digit 0-9 drawn honestly
      from stroke primitives (polylines with a round pen) on a 28x28
      grid, in two styles where digits genuinely vary (7 with/without
      crossbar, 1 with/without foot serif, 4 open/closed), then run
      through the same bbox pipeline.

   The transform functions are exported so tests/test_digit_demo.py can
   cross-check the JS preprocessing against the Python one.

   Usage: node tools/verify_all_digits.js   (exit 1 if any digit fails
   every one of its checks; per-digit results are printed honestly)
*/
'use strict';

const fs = require('fs');
const path = require('path');

const ROOT = path.join(__dirname, '..');
const { DIGIT_WEIGHTS, DIGIT_MODEL_INFO } = require(path.join(ROOT, 'demo', 'digit_weights.js'));
const { predictDigit } = require(path.join(ROOT, 'demo', 'digit.js'));

// ---- canvas-equivalent preprocessing (pure JS, no DOM) ------------------
// Replicates demo/digit.js canvasToInput() without a canvas: the ink bbox
// is fitted into a 20x20 box centred in a 28x28 grid (bilinear resample),
// then 2x2 mean-pooled to 14x14 with ink = 1.
function bboxTransform28(pixels28) {
  let minX = 28, minY = 28, maxX = -1, maxY = -1;
  for (let y = 0; y < 28; y++) {
    for (let x = 0; x < 28; x++) {
      if (pixels28[y * 28 + x] > 10) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }
  if (maxX < 0) return new Array(784).fill(0);
  const bcx = (minX + maxX) / 2, bcy = (minY + maxY) / 2;
  const scale = 20 / Math.max(maxX - minX + 1, maxY - minY + 1);
  const out = new Array(784).fill(0);
  for (let y = 0; y < 28; y++) {
    for (let x = 0; x < 28; x++) {
      const sx = bcx + (x - 13.5) / scale;
      const sy = bcy + (y - 13.5) / scale;
      out[y * 28 + x] = bilinear(pixels28, sx, sy);
    }
  }
  return out;
}

function bilinear(g, sx, sy) {
  const x0 = Math.floor(sx), y0 = Math.floor(sy);
  const fx = sx - x0, fy = sy - y0;
  let v = 0;
  for (const [yy, wy] of [[y0, 1 - fy], [y0 + 1, fy]]) {
    if (yy < 0 || yy >= 28) continue;
    for (const [xx, wx] of [[x0, 1 - fx], [x0 + 1, fx]]) {
      if (xx < 0 || xx >= 28) continue;
      v += wy * wx * g[yy * 28 + xx];
    }
  }
  return v;
}

function dilate28(g) {
  const out = new Array(784).fill(0);
  for (let y = 0; y < 28; y++) {
    for (let x = 0; x < 28; x++) {
      let best = 0;
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          const xx = x + dx, yy = y + dy;
          if (xx >= 0 && xx < 28 && yy >= 0 && yy < 28) best = Math.max(best, g[yy * 28 + xx]);
        }
      }
      out[y * 28 + x] = best;
    }
  }
  return out;
}

function downscale14(img28) {
  const out = new Array(196);
  for (let r = 0; r < 14; r++) {
    for (let c = 0; c < 14; c++) {
      let sum = 0;
      for (let dr = 0; dr < 2; dr++) {
        for (let dc = 0; dc < 2; dc++) sum += img28[(2 * r + dr) * 28 + (2 * c + dc)];
      }
      out[r * 14 + c] = sum / 4 / 255;
    }
  }
  return out;
}

function canvasInput(pixels28, dilate) {
  const t = bboxTransform28(dilate ? dilate28(pixels28) : pixels28);
  return downscale14(t);
}

// ---- stroke-drawn digits (honest primitives, no MNIST data) -------------
function drawLine(g, x0, y0, x1, y1, width) {
  const steps = Math.ceil(Math.max(Math.abs(x1 - x0), Math.abs(y1 - y0)) * 2) + 1;
  const r = width / 2;
  for (let i = 0; i <= steps; i++) {
    const t = i / steps;
    const cx = x0 + (x1 - x0) * t, cy = y0 + (y1 - y0) * t;
    for (let yy = Math.floor(cy - r - 1); yy <= Math.ceil(cy + r + 1); yy++) {
      for (let xx = Math.floor(cx - r - 1); xx <= Math.ceil(cx + r + 1); xx++) {
        if (xx < 0 || xx >= 28 || yy < 0 || yy >= 28) continue;
        if (Math.hypot(xx - cx, yy - cy) <= r) g[yy * 28 + xx] = 255;
      }
    }
  }
}

// Each digit as polylines in 28x28 coords; returns a list of variants.
function strokeDigit(digit) {
  const W = 3; // pen width in 28-grid px (canvas pen is ~2.7px after scaling)
  const mk = () => new Array(784).fill(0);
  const variants = [];
  const add = (polys, width) => {
    const g = mk();
    for (const poly of polys) {
      for (let i = 0; i < poly.length - 1; i++) {
        drawLine(g, poly[i][0], poly[i][1], poly[i + 1][0], poly[i + 1][1], width || W);
      }
    }
    variants.push(g);
  };
  switch (digit) {
    case 0: add([[[8, 6], [20, 6], [22, 14], [20, 22], [8, 22], [6, 14], [8, 6]]]); break;
    case 1:
      add([[[14, 6], [14, 22]]]);
      add([[[10, 9], [14, 6], [14, 22], [9, 22]]]); // with flag + foot serif
      break;
    case 2: add([[[7, 8], [12, 5], [19, 5], [21, 9], [19, 13], [8, 22], [21, 22]]]); break;
    case 3: add([[[8, 6], [19, 6], [20, 10], [14, 13], [20, 16], [19, 22], [8, 22]]]); break;
    case 4:
      add([[[18, 6], [18, 22]], [[6, 15], [18, 15], [20, 6]]]); // open 4
      add([[[18, 6], [18, 22]], [[6, 15], [20, 15], [20, 6], [18, 6]]]); // closed 4
      break;
    case 5: add([[[20, 6], [8, 6], [8, 12], [17, 12], [20, 15], [20, 20], [16, 22], [9, 22]]]); break;
    case 6: add([[[19, 6], [10, 8], [7, 14], [8, 21], [15, 22], [20, 18], [20, 13], [13, 12]]]); break;
    case 7:
      add([[[6, 6], [22, 6], [12, 22]]]);              // plain 7
      add([[[6, 6], [22, 6], [12, 22]], [[10, 12], [17, 12]]]); // European 7, crossbar
      break;
    case 8: add([[[14, 5], [20, 8], [20, 12], [14, 14], [8, 12], [8, 8], [14, 5]],
                 [[14, 14], [20, 17], [20, 21], [14, 23], [8, 21], [8, 17], [14, 14]]]); break;
    case 9: add([[[8, 20], [8, 9], [13, 6], [19, 7], [20, 12], [14, 14], [8, 12]], [[20, 12], [19, 21]]]); break;
  }
  return variants;
}

if (typeof module !== 'undefined' && module.exports) {
  module.exports = { bboxTransform28, dilate28, downscale14, canvasInput, strokeDigit };
}

// ---- main check ----------------------------------------------------------
function main() {
  console.log(`Digit model: ${JSON.stringify(DIGIT_MODEL_INFO)}`);
  const data = JSON.parse(fs.readFileSync(path.join(__dirname, 'digit_all_digits_vectors.json'), 'utf8'));
  const perDigit = Array.from({ length: 10 }, () => ({ mnist: [0, 0], mnistDil: [0, 0], stroke: [0, 0], fails: [] }));

  console.log('A. Real MNIST test images through the canvas bbox pipeline (5/class):');
  for (const v of data.vectors) {
    for (const [key, dil] of [['mnist', false], ['mnistDil', true]]) {
      const input = canvasInput(v.pixels28, dil);
      const { digit, confidence } = predictDigit(input, DIGIT_WEIGHTS);
      const slot = perDigit[v.label][key];
      slot[1]++;
      if (digit === v.label) slot[0]++;
      else perDigit[v.label].fails.push(`${key}: pred ${digit} (${(confidence * 100).toFixed(1)}%)`);
    }
  }

  console.log('B. Programmatic stroke-drawn digits through the same pipeline:');
  for (let d = 0; d <= 9; d++) {
    for (const g of strokeDigit(d)) {
      const input = canvasInput(g, false);
      const { digit, confidence } = predictDigit(input, DIGIT_WEIGHTS);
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
