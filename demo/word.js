/* word.js -- word recognition for the "Draw a word" demo (Track 5).
   Experimental: a drawn word is split into letters at the gaps
   between strokes (column-gap segmentation), each segment is
   normalised exactly like a single letter and read by the Track 4
   letter CNN (demo/cnn_letter.js), and the letters are joined into
   a word. No libraries, no network calls, no build step.

   The pure maths here (columnInk / segmentColumns / segmentToInput /
   recognizeWord) has no DOM code, so it can be verified with node --
   see tools/verify_words_js.js. It mirrors src/wordrec.py function
   for function, in the same order of operations, so the two agree to
   float-rounding precision on fixed inputs:
     * columnInk      <-> wordrec.column_ink
     * segmentColumns <-> wordrec.segment_columns
     * segmentToInput <-> wordrec.segment_to_input (the same bilinear
       resample as tools/export_digit_model_aug.py's canvas_transform
       with jitter=False, generalised to a source grid of any width)
     * recognizeWord  <-> wordrec.recognize_word
   One deliberate difference from the browser's digit path: the
   per-segment normalisation here is done in plain JS arithmetic,
   not with drawImage, so node can check it exactly. The digit/letter
   path keeps using drawImage (demo/digit.js canvasToInput).

   Rounding: Python's round() is round-half-even, Math.round() is
   round-half-up, so the 0-255 quantisation step uses roundHalfEven
   below -- the check vectors would catch any drift.

   Measured accuracy (benchmarks/gq_ship_results.json, 200 synthetic
   words built from held-out EMNIST Letters test images, mean length
   4.77) with the shipped routed wrapper (main letter CNN + LI/GQ
   pair specialists, GQ bias +0.75; benchmarks/verify_gq_ship.py):
   normal spacing (gap 2-6 px): 51.5% whole-word (103/200), 87.59%
   per-letter (833/951), 1 segmentation error. Tight spacing (gap
   0-1 px): 50.5% whole-word (101/200), 86.91% per-letter (823/947),
   2 segmentation errors. (Main model alone: 50.0% / 50.0%.) Words
   are hard because per-letter errors multiply: 0.881^5 is about 53%
   for a 5-letter word even with perfect segmentation -- and
   segmentation is nearly free on these synthetic words (EMNIST
   letters carry ~4 px empty margins, so even a 0 px gap leaves ~8
   empty columns). Real handwriting has no such margins: letters
   touch, slant and overlap, and that failure mode is NOT measured
   here. The demo is honest about it: the info line calls word mode
   experimental.

   Shipped 2026-12-29 (Boss decision): 5-view shift TTA. Each
   segment's routed probs are averaged over centre + 1px shifts in
   the four directions (in the normalised 28x28 frame; the pilot
   measured 1 source pixel on 28-scale strips, where the fit scale
   is ~1, so this is the same shift on the demo canvas too).
   Measured paired on synthetic words, same strips/segments for
   anchor and TTA (benchmarks/pilot_grind_2026-12-28.md Pilot 4 +
   naye-seed confirmation): whole-word 60.67% (364/600) vs 57.33%
   centre-only on one 300-word sample and 60.33% (362/600) vs
   57.17% on a fresh-seed 300-word sample; both spacings improved
   both times. The old 51.5%/50.5% numbers above are the
   centre-only anchor on the older 200-word protocol -- kept as
   the anchor record, not the shipped path's number. Cost: 5x
   inference per segment, still cheap in JS. Caveats stay:
   synthetic EMNIST words, touching real handwriting unmeasured.
*/

'use strict';

// Measured numbers (benchmarks/gq_ship_results.json, 2026-12-11,
// routed wrapper: main letter CNN + LI/GQ specialists, GQ bias
// +0.75; verified by benchmarks/verify_gq_ship.py).
const WORD_MODEL_INFO = {
  wordAccuracyNormal: 0.515,
  wordCorrectNormal: 103,
  wordAccuracyTight: 0.505,
  wordCorrectTight: 101,
  wordTotal: 200,
  letterAccuracyNormal: 0.8759,
  letterCorrectNormal: 833,
  letterTotalNormal: 951,
  letterAccuracyTight: 0.8691,
  letterCorrectTight: 823,
  letterTotalTight: 947,
  segmentationErrorsNormal: 1,
  segmentationErrorsTight: 2,
  meanWordLength: 4.77,
  // 5-view shift TTA (shipped 2026-12-29), paired vs centre-only
  // anchor on the same strips/segments, 300 synthetic words each
  // (normal+tight combined = 600): pilot sample and fresh-seed
  // confirmation. See header comment.
  ttaViews: 5,
  ttaWordAccuracyPilot: 0.6067,
  ttaWordCorrectPilot: 364,
  anchorWordCorrectPilot: 344,
  ttaWordAccuracyFreshSeed: 0.6033,
  ttaWordCorrectFreshSeed: 362,
  anchorWordCorrectFreshSeed: 343,
  ttaWordTotal: 600,
  source: 'Synthetic words from EMNIST Letters test images (held out from letter training); word list from data/tiny_shakespeare.txt',
};

// ---- pure segmentation + normalisation (no DOM) ------------------------

// grid: flat array of pixel values, row-major, width x height.
// Returns an array of booleans, one per column: true if any pixel in
// that column is ink. inkAbove=true: ink is bright (value >
// threshold), the EMNIST convention. inkAbove=false: ink is dark
// (value < threshold), the demo-canvas convention (black pen on white).
function columnInk(grid, width, height, threshold, inkAbove) {
  const ink = new Array(width);
  for (let c = 0; c < width; c++) {
    let col = false;
    for (let r = 0; r < height; r++) {
      const v = grid[r * width + c];
      if (inkAbove ? v > threshold : v < threshold) { col = true; break; }
    }
    ink[c] = col;
  }
  return ink;
}

// ink: array of booleans, one per column. Returns [[x0, x1], ...]
// inclusive column ranges, left to right. Runs of ink separated by
// an empty run of mergeGap columns or fewer are merged; runs narrower
// than minWidth are dropped unless that would leave nothing.
function segmentColumns(ink, mergeGap, minWidth) {
  const runs = [];
  let c = 0;
  const n = ink.length;
  while (c < n) {
    if (!ink[c]) { c++; continue; }
    const start = c;
    while (c < n && ink[c]) c++;
    runs.push([start, c - 1]);
  }
  if (runs.length === 0) return [];
  const merged = [runs[0]];
  for (let i = 1; i < runs.length; i++) {
    if (runs[i][0] - merged[merged.length - 1][1] - 1 <= mergeGap) {
      merged[merged.length - 1][1] = runs[i][1];
    } else {
      merged.push([runs[i][0], runs[i][1]]);
    }
  }
  let kept = merged.filter((r) => r[1] - r[0] + 1 >= minWidth);
  if (kept.length === 0) {
    let widest = merged[0];
    for (const r of merged) {
      if (r[1] - r[0] > widest[1] - widest[0]) widest = r;
    }
    kept = [widest];
  }
  return kept;
}

// Bilinear sample of flat grid g (0 outside), same math and operation
// order as tools/export_digit_model_aug.py's _bilinear (generalised
// from 28x28 to width x height).
function bilinearGrid(g, width, height, sx, sy) {
  const x0 = Math.floor(sx), y0 = Math.floor(sy);
  const fx = sx - x0, fy = sy - y0;
  let v = 0.0;
  const rows = [[y0, 1.0 - fy], [y0 + 1, fy]];
  for (let k = 0; k < 2; k++) {
    const yy = rows[k][0], wy = rows[k][1];
    if (yy >= 0 && yy < height) {
      const row = yy * width;
      const cols = [[x0, 1.0 - fx], [x0 + 1, fx]];
      for (let j = 0; j < 2; j++) {
        const xx = cols[j][0], wx = cols[j][1];
        if (xx >= 0 && xx < width) v += wy * wx * g[row + xx];
      }
    }
  }
  return v;
}

// Python's round() is round-half-even; Math.round() is round-half-up.
// The 0-255 quantisation must match Python's _to_uint8 exactly.
function roundHalfEven(x) {
  const f = Math.floor(x), d = x - f;
  if (d < 0.5) return f;
  if (d > 0.5) return f + 1;
  return (f % 2 === 0) ? f : f + 1;
}

function toUint8(v) {
  const c = v < 0 ? 0 : (v > 255 ? 255 : v);
  return roundHalfEven(c);
}

// Segment columns [x0, x1] of the grid -> flat 196-vector (14x14,
// row-major, ink = 1) the letter CNN eats. Finds the segment's ink
// bbox, fits it into a 20x20 box centred in a 28x28 grid with the
// same bilinear resample as canvas_transform (jitter=False), then 2x2
// mean-pools to 14x14 and divides by 255. Returns null when the
// segment has no ink.
// dx/dy: shift of the sampling centre in normalised 28x28-frame
// pixels (TTA views); 0 = centre view, bit-identical to before.
function segmentToInput(grid, width, height, x0, x1,
                        threshold, inkAbove, dx, dy) {
  // Ink-bright float grid (canvas ink is dark, so invert it).
  const g = new Array(width * height);
  for (let i = 0; i < grid.length; i++) {
    g[i] = inkAbove ? grid[i] : 255 - grid[i];
  }
  // Ink bbox WITHIN the segment columns (not the segment bounds:
  // a caller may pass a wider range, e.g. the whole 28x28 image --
  // and the fit must follow the ink, exactly as canvas_transform
  // does. For segments from segmentColumns the first/last columns
  // are ink by construction, so this changes nothing there.)
  let minX = x1 + 1, maxX = -1;
  let minY = height, maxY = -1;
  for (let r = 0; r < height; r++) {
    const base = r * width;
    for (let c = x0; c <= x1; c++) {
      const isInk = inkAbove ? g[base + c] > threshold
                             : grid[base + c] < threshold;
      if (isInk) {
        if (c < minX) minX = c;
        if (c > maxX) maxX = c;
        if (r < minY) minY = r;
        if (r > maxY) maxY = r;
      }
    }
  }
  if (maxY < 0) return null;
  const scale = 20.0 / Math.max(maxX - minX + 1, maxY - minY + 1);
  const bcx = (minX + maxX) / 2.0 + (dx || 0) / scale;
  const bcy = (minY + maxY) / 2.0 + (dy || 0) / scale;
  const out = new Array(784);
  for (let y = 0; y < 28; y++) {
    for (let x = 0; x < 28; x++) {
      out[y * 28 + x] = bilinearGrid(
        g, width, height,
        bcx + (x - 13.5) / scale, bcy + (y - 13.5) / scale);
    }
  }
  // 2x2 mean-pool to 14x14, /255 -- same order as
  // benchmarks/run_cnn.py's downscale_14x14_3d.
  const input = new Array(196);
  for (let br = 0; br < 14; br++) {
    for (let bc = 0; bc < 14; bc++) {
      let s = 0;
      for (let dr = 0; dr < 2; dr++) {
        const base = (2 * br + dr) * 28 + 2 * bc;
        s += toUint8(out[base]) + toUint8(out[base + 1]);
      }
      input[br * 14 + bc] = s / (4.0 * 255.0);
    }
  }
  return input;
}

// Resolve the letter predictor: the browser loads cnn_letter.js as a
// script tag (global cnnPredictLetter); node requires it. Prefer the
// routed predictor (main model + pair specialists, GQ bias +0.75)
// whenever the specialist weights are loaded AND shape-valid -- a
// corrupt specialist file (truncated rows, NaN entries) must fall
// back to the main model alone, exactly like a specialist file that
// did not load, never throw inside recognizeWord. Otherwise fall
// back to the main model alone, so older checks keep passing
// unchanged.
function specialistsOk(validate) {
  return typeof LETTER_SPECIALIST_LI_WEIGHTS !== 'undefined' &&
    typeof LETTER_SPECIALIST_GQ_WEIGHTS !== 'undefined' &&
    typeof validate === 'function' &&
    validate(LETTER_SPECIALIST_LI_WEIGHTS, 2) &&
    validate(LETTER_SPECIALIST_GQ_WEIGHTS, 2);
}

function letterPredictor() {
  if (typeof cnnPredictLetterRouted !== 'undefined' &&
      specialistsOk(typeof cnnLetterWeightsOk !== 'undefined'
        ? cnnLetterWeightsOk : null)) {
    return (vec, weights) => cnnPredictLetterRouted(
      vec, weights,
      LETTER_SPECIALIST_LI_WEIGHTS, LETTER_SPECIALIST_GQ_WEIGHTS);
  }
  if (typeof cnnPredictLetter !== 'undefined') return cnnPredictLetter;
  if (typeof require !== 'undefined') {
    const cnn = require('./cnn_letter.js');
    if (cnn.cnnPredictLetterRouted &&
        specialistsOk(cnn.cnnLetterWeightsOk)) {
      return (vec, weights) => cnn.cnnPredictLetterRouted(
        vec, weights,
        LETTER_SPECIALIST_LI_WEIGHTS, LETTER_SPECIALIST_GQ_WEIGHTS);
    }
    return cnn.cnnPredictLetter;
  }
  return null;
}

// Recognise a whole word from a pixel grid. opts: { threshold,
// inkAbove, mergeGap, minWidth }. weights: LETTER_WEIGHTS (global in
// the browser, passed in by the caller in node). Returns
// { word, letters: [{letter, confidence}], segments: [[x0, x1], ...] }.
function recognizeWord(grid, width, height, weights, opts) {
  const o = opts || {};
  const threshold = (o.threshold !== undefined) ? o.threshold : 10;
  const inkAbove = (o.inkAbove !== undefined) ? o.inkAbove : true;
  const mergeGap = (o.mergeGap !== undefined) ? o.mergeGap : 1;
  const minWidth = (o.minWidth !== undefined) ? o.minWidth : 2;
  const predict = letterPredictor();
  if (!predict) return { word: '', letters: [], segments: [] };
  const ink = columnInk(grid, width, height, threshold, inkAbove);
  const segments = segmentColumns(ink, mergeGap, minWidth);
  const letters = [];
  // 5-view shift TTA (shipped 2026-12-29): centre + 1px shifts in
  // the four directions, routed probs averaged. opts.tta === false
  // gives the old centre-only path (parity checks use it).
  const views = (o.tta === false)
    ? [[0, 0]]
    : [[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]];
  for (const seg of segments) {
    let avg = null;
    for (const view of views) {
      const vec = segmentToInput(grid, width, height, seg[0], seg[1],
                                 threshold, inkAbove,
                                 view[0], view[1]);
      if (vec === null) { avg = null; break; }
      const r = predict(vec, weights);
      if (avg === null) avg = r.probs.slice();
      else for (let i = 0; i < avg.length; i++) avg[i] += r.probs[i];
    }
    if (avg === null) continue;
    let best = 0;
    for (let i = 1; i < avg.length; i++) {
      if (avg[i] > avg[best]) best = i;
    }
    letters.push({
      letter: String.fromCharCode(65 + best),
      confidence: avg[best] / views.length,
    });
  }
  return {
    word: letters.map((l) => l.letter).join(''),
    letters,
    segments,
  };
}

// Node.js export (ignored by browsers).
if (typeof module !== 'undefined' && module.exports) {
  module.exports = {
    WORD_MODEL_INFO,
    columnInk,
    segmentColumns,
    bilinearGrid,
    roundHalfEven,
    segmentToInput,
    recognizeWord,
    letterPredictor,
  };
}
