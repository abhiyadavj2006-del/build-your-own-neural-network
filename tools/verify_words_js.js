#!/usr/bin/env node
/* verify_words_js.js -- headless check of the word-recognition demo
   (Track 5). It checks, against the shipped letter weights
   (demo/letter_weights.js) and the fixed check vectors
   (tools/word_check_vectors.json, written by
   benchmarks/run_words.py):

   1. The JS segmentation (columnInk + segmentColumns) finds exactly
      the segments Python found, on every vector -- including the
      canvas-scale vector (280 rows, ink dark on white), which is
      rebuilt from its stored 28-scale strip with the same
      deterministic 10x nearest-neighbour upscale + invert Python
      used (a wrong rebuild fails the segment comparison below).
   2. The JS per-segment normalisation (segmentToInput) agrees with
      Python's 14x14 inputs to float-rounding precision.
   3. The JS letter forward pass agrees with Python's probabilities
      on those inputs, and the end-to-end JS word (recognizeWord)
      equals Python's word on every vector.

   The full word-accuracy numbers are measured in Python by
   benchmarks/run_words.py, not here; this script is the JS-vs-Python
   agreement check. The real browser test is still the final word
   (this script cannot browse).

   Usage: node tools/verify_words_js.js   (exit 1 on any mismatch)
*/
'use strict';

if (require.main === module &&
    (process.argv.includes('-h') || process.argv.includes('--help'))) {
  console.log('usage: node tools/verify_words_js.js');
  console.log('check JS word segmentation, normalisation and letter forward pass agree with Python on the saved word vectors. Read-only, no arguments; exit 1 on any mismatch.');
  process.exit(0);
}
if (require.main === module && process.argv.length > 2) {
  console.error('usage: node tools/verify_words_js.js  (no arguments; got: ' +
    process.argv.slice(2).join(' ') + ')');
  process.exit(2);
}

const fs = require('fs');
const path = require('path');

const ROOT = path.join(__dirname, '..');
const { LETTER_WEIGHTS } = require(path.join(ROOT, 'demo', 'letter_weights.js'));
const { cnnLetterForward } = require(path.join(ROOT, 'demo', 'cnn_letter.js'));
const word = require(path.join(ROOT, 'demo', 'word.js'));

function rebuildCanvasGrid(v) {
  // v.strip28 is the 28-scale word strip; rebuild the big canvas
  // grid exactly the way benchmarks/run_words.py built it: 10x
  // nearest-neighbour upscale, ink inverted to dark-on-white
  // (background stays 255).
  const up = v.upscale;
  const w28 = v.strip28_width;
  const width = v.width, height = v.height;
  const big = new Array(width * height).fill(255);
  for (let r = 0; r < 28; r++) {
    for (let c = 0; c < w28; c++) {
      const val = v.strip28[r * w28 + c];
      if (val) {
        for (let dr = 0; dr < up; dr++) {
          const base = (r * up + dr) * width + c * up;
          for (let dc = 0; dc < up; dc++) big[base + dc] = 255 - val;
        }
      }
    }
  }
  return big;
}

function main() {
  const data = JSON.parse(fs.readFileSync(
    path.join(__dirname, 'word_check_vectors.json'), 'utf8'));
  const vectors = data.vectors;
  let failures = 0;
  let maxInputDiff = 0;
  let maxProbDiff = 0;

  for (const v of vectors) {
    const grid = v.grid !== null ? v.grid : rebuildCanvasGrid(v);
    console.log(`\nword ${v.word} (${v.width}x${v.height}, ` +
                `ink_above=${v.ink_above}, threshold=${v.threshold}, ` +
                `merge_gap=${v.merge_gap}, min_width=${v.min_width})`);
    // 1. Segmentation must match Python exactly.
    const ink = word.columnInk(grid, v.width, v.height,
                               v.threshold, v.ink_above);
    const segments = word.segmentColumns(ink, v.merge_gap, v.min_width);
    const segOk = JSON.stringify(segments) ===
      JSON.stringify(v.python_segments);
    console.log(`  segments js=${JSON.stringify(segments)} ` +
                `python=${JSON.stringify(v.python_segments)} ` +
                (segOk ? 'ok' : 'MISMATCH'));
    if (!segOk) failures++;

    // 2. Per-segment 14x14 inputs must match Python.
    if (segments.length !== v.segment_inputs.length) {
      console.log(`  segment count ${segments.length} != ` +
                  `${v.segment_inputs.length} python inputs -- cannot ` +
                  `compare inputs`);
      failures++;
      continue;
    }
    for (let i = 0; i < segments.length; i++) {
      const [x0, x1] = segments[i];
      const vec = word.segmentToInput(grid, v.width, v.height, x0, x1,
                                      v.threshold, v.ink_above);
      if (vec === null) {
        console.log(`  segment ${i}: js input is null, python is not`);
        failures++;
        continue;
      }
      const py = v.segment_inputs[i];
      const diff = Math.max(...vec.map((a, j) => Math.abs(a - py[j])));
      if (diff > maxInputDiff) maxInputDiff = diff;
      // 3. Letter probabilities on the same input must match Python.
      const jsProbs = cnnLetterForward(vec, LETTER_WEIGHTS);
      const pyProbs = v.segment_probs[i];
      const pdiff = Math.max(...jsProbs.map((a, j) =>
        Math.abs(a - pyProbs[j])));
      if (pdiff > maxProbDiff) maxProbDiff = pdiff;
      const jsPred = jsProbs.indexOf(Math.max(...jsProbs));
      const pyPred = pyProbs.indexOf(Math.max(...pyProbs));
      const predOk = jsPred === pyPred;
      if (!predOk) failures++;
      console.log(`  segment ${i} [${x0},${x1}]: input max |diff| ` +
                  `${diff.toExponential(2)}, prob max |diff| ` +
                  `${pdiff.toExponential(2)}, pred ` +
                  `${'ABCDEFGHIJKLMNOPQRSTUVWXYZ'[jsPred]} vs python ` +
                  `${'ABCDEFGHIJKLMNOPQRSTUVWXYZ'[pyPred]} ` +
                  (predOk ? 'ok' : 'MISMATCH'));
      if (diff > 1e-6 || pdiff > 1e-5) failures++;
    }

    // 4. End-to-end word must match Python. The check vectors are
    // centre-only (python_word), so parity runs with tta:false;
    // the shipped default is 5-view TTA (2026-12-29), checked
    // separately below for shape only -- its accuracy is measured
    // in benchmarks/pilot_grind_2026-12-28.md, not here.
    const r = word.recognizeWord(grid, v.width, v.height,
                                 LETTER_WEIGHTS, {
                                   threshold: v.threshold,
                                   inkAbove: v.ink_above,
                                   mergeGap: v.merge_gap,
                                   minWidth: v.min_width,
                                   tta: false,
                                 });
    const wordOk = r.word === v.python_word;
    console.log(`  word js=${r.word} python=${v.python_word} ` +
                (wordOk ? 'ok' : 'MISMATCH'));
    if (!wordOk) failures++;
    const rt = word.recognizeWord(grid, v.width, v.height,
                                  LETTER_WEIGHTS, {
                                    threshold: v.threshold,
                                    inkAbove: v.ink_above,
                                    mergeGap: v.merge_gap,
                                    minWidth: v.min_width,
                                  });
    const ttaOk = rt.letters.length === segments.length &&
      rt.letters.every((l) => l.confidence > 0 &&
                              l.confidence <= 1);
    console.log(`  word TTA js=${rt.word} ` +
                (ttaOk ? 'ok (5-view path ran)' : 'MISMATCH'));
    if (!ttaOk) failures++;
  }

  console.log(`\nJS-vs-Python word check over ${vectors.length} vectors: ` +
              `max input |diff| ${maxInputDiff.toExponential(2)}, ` +
              `max prob |diff| ${maxProbDiff.toExponential(2)}`);
  const pass = failures === 0;
  console.log(pass ? 'RESULT: PASS -- JS word recognition is exact vs Python'
                   : `RESULT: FAIL -- ${failures} mismatch(es)`);
  process.exit(pass ? 0 : 1);
}

if (require.main === module) main();
