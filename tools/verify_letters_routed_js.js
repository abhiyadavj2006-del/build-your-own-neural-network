#!/usr/bin/env node
/* verify_letters_routed_js.js -- headless check of the SHIPPED routed
   letter/word demo (pair specialists + GQ bias +0.75, 2026-12-11).

   Against the shipped weights (demo/letter_weights.js,
   demo/letter_specialist_li_weights.js,
   demo/letter_specialist_gq_weights.js) and the check vectors
   written by benchmarks/verify_gq_ship.py:

   1. The JS routed predictor (demo/cnn_letter.js
      cnnPredictLetterRouted) agrees with the Python routed wrapper
      on the letter check vectors
      (tools/emnist_letter_routed_check_vectors.json, 20 raw + 20
      canvas test images) to float-rounding precision, and predicts
      the same letter on every one.
   2. The JS word path (demo/word.js recognizeWord via the routed
      letterPredictor) reproduces the Python routed per-segment
      letters on the word check vectors
      (tools/word_routed_check_vectors.json, built from the same
      fixed synthetic words as tools/word_check_vectors.json).
   3. The main-only path is untouched: cnnPredictLetter still
      matches tools/emnist_letter_check_vectors.json exactly
      (same check as tools/verify_letters_js.js, re-run here so a
      refactor of the forward pass cannot silently change it).

   The full accuracy numbers are measured in Python by
   benchmarks/verify_gq_ship.py, not here; this script is the
   JS-vs-Python agreement check. The real browser test is still the
   final word (this script cannot browse).

   Usage: node tools/verify_letters_routed_js.js   (exit 1 on any mismatch)
*/
'use strict';

const fs = require('fs');
const path = require('path');

const ROOT = path.join(__dirname, '..');
const { LETTER_WEIGHTS } = require(path.join(ROOT, 'demo', 'letter_weights.js'));
const { LETTER_SPECIALIST_LI_WEIGHTS } = require(path.join(ROOT, 'demo', 'letter_specialist_li_weights.js'));
const { LETTER_SPECIALIST_GQ_WEIGHTS } = require(path.join(ROOT, 'demo', 'letter_specialist_gq_weights.js'));
// Specialist weights must be visible as globals for word.js's
// letterPredictor() to pick the routed path (in the browser they
// are script-tag globals; here we set them the same way).
global.LETTER_SPECIALIST_LI_WEIGHTS = LETTER_SPECIALIST_LI_WEIGHTS;
global.LETTER_SPECIALIST_GQ_WEIGHTS = LETTER_SPECIALIST_GQ_WEIGHTS;
const cnn = require(path.join(ROOT, 'demo', 'cnn_letter.js'));
const word = require(path.join(ROOT, 'demo', 'word.js'));

let failures = 0;

function check(name, ok, detail) {
  console.log(`  ${ok ? 'ok ' : 'FAIL'} ${name}${detail ? ` -- ${detail}` : ''}`);
  if (!ok) failures++;
}

// ---- 1. routed letter forward -------------------------------------------
console.log('1. routed letters (JS vs Python wrapper)');
const routed = JSON.parse(fs.readFileSync(
  path.join(__dirname, 'emnist_letter_routed_check_vectors.json'), 'utf8'));
console.log(`  bias ${routed.bias}, threshold ${routed.threshold}, ` +
            `${routed.vectors.length} vectors`);
let maxDiff = 0;
let worst = null;
for (const v of routed.vectors) {
  const r = cnn.cnnPredictLetterRouted(v.input, LETTER_WEIGHTS,
    LETTER_SPECIALIST_LI_WEIGHTS, LETTER_SPECIALIST_GQ_WEIGHTS);
  const diff = Math.max(...r.probs.map((p, i) => Math.abs(p - v.python_probs[i])));
  if (diff > maxDiff) { maxDiff = diff; worst = `${v.letter}/${v.transform}`; }
  if (r.index !== v.python_pred) {
    console.log(`  MISMATCH: true ${v.letter} (${v.transform}), python ` +
                `${cnn.LETTERS[v.python_pred]}, js ${r.letter}`);
    failures++;
  }
}
check('routed probs agree', maxDiff < 1e-5,
      `max |diff| ${maxDiff.toExponential(2)} (worst ${worst})`);
check('routed predictions agree', failures === 0);

// ---- 2. routed word path -------------------------------------------------
console.log('2. routed words (JS word path vs Python wrapper)');
const wrouted = JSON.parse(fs.readFileSync(
  path.join(__dirname, 'word_routed_check_vectors.json'), 'utf8'));
const predict = word.letterPredictor();
check('word.js resolves the routed predictor',
      predict !== null && typeof predict === 'function');
let segMismatch = 0;
let segTotal = 0;
for (const v of wrouted.vectors) {
  const jsLetters = [];
  for (let s = 0; s < v.segment_inputs.length; s++) {
    const r = predict(v.segment_inputs[s], LETTER_WEIGHTS);
    jsLetters.push(r.letter);
    segTotal++;
    if (r.letter !== v.python_routed_letters[s]) segMismatch++;
    const diff = Math.max(...r.probs.map(
      (p, i) => Math.abs(p - v.python_routed_probs[s][i])));
    if (diff >= 1e-5) {
      console.log(`  PROB MISMATCH word ${v.word} segment ${s}: ` +
                  `max |diff| ${diff.toExponential(2)}`);
      failures++;
    }
  }
  const jsWord = jsLetters.join('');
  const ok = jsWord === v.python_routed_word;
  if (!ok) {
    console.log(`  WORD MISMATCH: true ${v.word}, python routed ` +
                `${v.python_routed_word}, js ${jsWord}`);
    failures++;
  }
}
check('routed per-segment letters agree',
      segMismatch === 0, `${segTotal - segMismatch}/${segTotal} segments`);

// ---- 3. main-only path untouched -----------------------------------------
console.log('3. main-only path (JS vs Python main model, unchanged)');
const main = JSON.parse(fs.readFileSync(
  path.join(__dirname, 'emnist_letter_check_vectors.json'), 'utf8'));
let mainMaxDiff = 0;
let mainMismatch = 0;
for (const v of main.vectors) {
  const jsProbs = cnn.cnnLetterForward(v.input, LETTER_WEIGHTS);
  const diff = Math.max(...jsProbs.map((p, i) => Math.abs(p - v.python_probs[i])));
  if (diff > mainMaxDiff) mainMaxDiff = diff;
  const jsPred = jsProbs.indexOf(Math.max(...jsProbs));
  if (jsPred !== v.python_pred) mainMismatch++;
}
check('main-only forward agrees', mainMaxDiff < 1e-5 && mainMismatch === 0,
      `max |diff| ${mainMaxDiff.toExponential(2)}, mismatches ${mainMismatch}`);

console.log(failures === 0
  ? '\nRESULT: PASS -- JS routed demo is exact vs Python wrapper, main-only path unchanged'
  : `\nRESULT: FAIL -- ${failures} failure(s)`);
process.exit(failures === 0 ? 0 : 1);
