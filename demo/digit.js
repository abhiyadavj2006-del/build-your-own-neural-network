/* digit.js -- "Draw a digit" handwritten-digit recognizer for the demo.
   A tiny MLP (196 -> 48 tanh -> 10 softmax) trained on real MNIST by
   tools/export_digit_model_aug.py, running ENTIRELY in the browser in plain
   JavaScript. No libraries, no network calls, no build step.

   PREPROCESSING -- must match training exactly (see export_digit_model_aug.py):
   training took MNIST's 28x28 images, 2x2 mean-pooled them to 14x14 and
   divided by 255. MNIST digits are normalized into a 20x20 box centered
   in the 28x28 frame, so the canvas does the same: the ink's bounding
   box is scaled to fit a 20x20 box centered in a 28x28 offscreen canvas
   (the browser's drawImage does the resampling), then 2x2 mean-pooled
   to 14x14 with ink = 1, background = 0.

   The pure maths (digitForward / predictDigit) has no DOM code, so it
   can be verified with node -- see tools/verify_digit_model.js.
   NOTE: the live canvas now classifies with the CNN in
   demo/cnn_digit.js (cnnPredictDigit) -- the MLP forward pass below
   is kept for the node verification of the old weights. See the
   header of tools/export_cnn_digit_model.py for why the demo
   switched: the MLP was fragile on real hand-drawn digits.
*/

'use strict';

// ---- pure inference (no DOM) -------------------------------------------
function softmax(logits) {
  const m = Math.max.apply(null, logits);
  const exps = logits.map((z) => Math.exp(z - m));
  const s = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / s);
}

// input: 196 numbers in [0, 1] (14x14 downscaled digit, row-major).
// weights: DIGIT_WEIGHTS from digit_weights.js. Returns 10 probabilities.
function digitForward(input, weights) {
  const h = weights.W1.map((row, i) => {
    let z = weights.b1[i];
    for (let k = 0; k < 196; k++) z += row[k] * input[k];
    return Math.tanh(z);
  });
  const logits = weights.W2.map((row, j) => {
    let z = weights.b2[j];
    for (let i = 0; i < h.length; i++) z += row[i] * h[i];
    return z;
  });
  return softmax(logits);
}

function predictDigit(input, weights) {
  const probs = digitForward(input, weights || DIGIT_WEIGHTS);
  let best = 0;
  for (let i = 1; i < 10; i++) if (probs[i] > probs[best]) best = i;
  return { digit: best, confidence: probs[best], probs };
}

// Node.js export (ignored by browsers).
if (typeof module !== 'undefined' && module.exports) {
  module.exports = { digitForward, predictDigit, softmax };
}

// ---- browser UI ---------------------------------------------------------
if (typeof document !== 'undefined') {
  (function () {
    const SIZE = 280;          // drawing canvas, px
    const GRID = 28;           // offscreen normalization grid
    const BOX = 20;            // digit is fitted into a 20x20 box in it
    const LINE = 20;           // pen width, px

    const canvas = document.getElementById('digit-board');
    const ctx = canvas.getContext('2d');
    const resultEl = document.getElementById('digit-result');
    // Screen-reader announcement of the FINAL guess only (set in
    // endStroke, never from the ~150ms live-classify throttle, so
    // a live region does not queue stale guesses while drawing).
    // May be absent in node/fake-DOM harnesses -- always guarded.
    const announceEl = document.getElementById('digit-announce');
    let announceTimer = null;
    function announce(text) {
      if (!announceEl) return;
      // Clear-then-set (on a tick) so a repeated identical guess
      // is announced again instead of looking like no change.
      // The timer is cancellable: Clear must not let a pending
      // announcement resurrect a stale guess (found 29 Dec 2026
      // in a real-browser click test).
      if (announceTimer) clearTimeout(announceTimer);
      announceEl.textContent = '';
      announceTimer = setTimeout(() => {
        announceEl.textContent = text;
        announceTimer = null;
      }, 50);
    }
    // Keyboard pen (2026-12-21): overlay ring + status line; both
    // may be absent in node/fake-DOM harnesses -- always guarded.
    const keyCursorEl = document.getElementById('digit-key-cursor');
    const keyStatusEl = document.getElementById('digit-key-status');
    const topEl = document.getElementById('digit-top3');
    const infoEl = document.getElementById('digit-info');
    const preview = document.getElementById('digit-preview');
    const previewCtx = preview.getContext('2d');

    // Offscreen 28x28 canvas used for the MNIST-style normalization.
    const norm = document.createElement('canvas');
    norm.width = GRID; norm.height = GRID;
    const normCtx = norm.getContext('2d');

    // White board, black pen (MNIST is white ink on black; we invert).
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, SIZE, SIZE);
    ctx.strokeStyle = '#000000';
    ctx.lineWidth = LINE;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';

    let drawing = false;
    let activePointerId = null; // pointer that owns the current stroke
    let lastX = 0, lastY = 0;
    let hasInk = false;
    let lastPredict = 0;
    let mode = 'digit'; // 'digit' | 'letter' | 'word' -- Track 4
                        // toggle, Track 5 adds 'word'

    // ---- corrupt-weights guards -------------------------------------
    // A weights file can load yet be corrupt (truncated rows, a
    // missing layer, NaN/string entries). Defined-ness alone is
    // therefore not "usable": each model must also pass its shape
    // guard (cnn_digit.js / cnn_letter.js, MLP guard below), or it
    // is treated exactly like a file that did not load -- fallback
    // or did-not-load card, never a throw or NaN% guess inside
    // classify. Checked once here: the weights globals are const
    // script tags loaded before this file and cannot change.
    // A missing guard function (stale cached cnn_*.js) also counts
    // as not usable -- safe direction, the card says so.
    function finiteVec(v, n) {
      if (!Array.isArray(v) || v.length !== n) return false;
      for (let i = 0; i < n; i++) {
        if (typeof v[i] !== 'number' || !Number.isFinite(v[i])) {
          return false;
        }
      }
      return true;
    }
    function finiteMat(v, rows, cols) {
      if (!Array.isArray(v) || v.length !== rows) return false;
      for (let i = 0; i < rows; i++) {
        if (!finiteVec(v[i], cols)) return false;
      }
      return true;
    }
    // MLP fallback architecture is fixed: 196 -> 48 tanh -> 10.
    function mlpWeightsOk(w) {
      return !!w && typeof w === 'object' &&
        finiteMat(w.W1, 48, 196) && finiteVec(w.b1, 48) &&
        finiteMat(w.W2, 10, 48) && finiteVec(w.b2, 10);
    }
    // Most model-info objects live in the weights files
    // (WORD_MODEL_INFO lives in demo/word.js); a corrupt one must
    // not throw in updateInfo (trainSize.toLocaleString)
    // or print NaN% -- invalid info falls back to the generic
    // loaded card, same as a missing info object.
    function infoOk(info, fields) {
      if (!info || typeof info !== 'object') return false;
      return fields.every((f) =>
        typeof info[f] === 'number' && Number.isFinite(info[f]));
    }

    const digitCnnOk = typeof cnnPredictDigit !== 'undefined' &&
      typeof CNN_DIGIT_WEIGHTS !== 'undefined' &&
      typeof cnnDigitWeightsOk !== 'undefined' &&
      cnnDigitWeightsOk(CNN_DIGIT_WEIGHTS);
    const digitMlpOk = typeof DIGIT_WEIGHTS !== 'undefined' &&
      mlpWeightsOk(DIGIT_WEIGHTS);
    const letterOk = typeof cnnPredictLetter !== 'undefined' &&
      typeof LETTER_WEIGHTS !== 'undefined' &&
      typeof cnnLetterWeightsOk !== 'undefined' &&
      cnnLetterWeightsOk(LETTER_WEIGHTS, 26);
    const routedOk = typeof cnnPredictLetterRouted !== 'undefined' &&
      typeof LETTER_SPECIALIST_LI_WEIGHTS !== 'undefined' &&
      typeof LETTER_SPECIALIST_GQ_WEIGHTS !== 'undefined' &&
      typeof cnnLetterWeightsOk !== 'undefined' &&
      cnnLetterWeightsOk(LETTER_SPECIALIST_LI_WEIGHTS, 2) &&
      cnnLetterWeightsOk(LETTER_SPECIALIST_GQ_WEIGHTS, 2);

    function promptText() {
      if (mode === 'letter') {
        return 'Draw a letter (A–Z) on the canvas.';
      }
      if (mode === 'word') {
        return 'Draw a word (A–Z) on the canvas — ' +
          'leave a gap between letters.';
      }
      return 'Draw a digit (0–9) on the canvas.';
    }

    function pos(event) {
      const rect = canvas.getBoundingClientRect();
      return {
        x: (event.clientX - rect.left) * (SIZE / rect.width),
        y: (event.clientY - rect.top) * (SIZE / rect.height),
      };
    }

    function startStroke(event) {
      event.preventDefault();
      if (drawing) return; // a second finger must not hijack the stroke
      const p = pos(event);
      drawing = true;
      activePointerId = event.pointerId;
      // Keep receiving moves outside the canvas until the pointer is
      // released (capture ends implicitly on pointerup/pointercancel).
      // Guarded: without it, drawing still works, pointerleave ends it.
      if (canvas.setPointerCapture) {
        try { canvas.setPointerCapture(event.pointerId); } catch (e) {}
      }
      lastX = p.x; lastY = p.y;
      ctx.beginPath();
      ctx.moveTo(p.x, p.y);
      ctx.lineTo(p.x + 0.01, p.y + 0.01);
      ctx.stroke();
      hasInk = true;
    }

    function moveStroke(event) {
      if (!drawing || event.pointerId !== activePointerId) return;
      event.preventDefault();
      const p = pos(event);
      ctx.beginPath();
      ctx.moveTo(lastX, lastY);
      ctx.lineTo(p.x, p.y);
      ctx.stroke();
      lastX = p.x; lastY = p.y;
      // Live prediction while drawing, throttled to ~6/sec.
      const now = Date.now();
      if (now - lastPredict > 150) { lastPredict = now; classify(); }
    }

    function endStroke(event) {
      if (!drawing) return;
      if (event && event.pointerId !== activePointerId) return;
      drawing = false;
      activePointerId = null;
      classify();
      announce(resultEl.textContent);
    }

    // Downscale the drawing to the 196-vector the network was trained on.
    // Returns null when the canvas is blank.
    function canvasToInput() {
      const img = ctx.getImageData(0, 0, SIZE, SIZE).data;
      // Bounding box of the ink (any pixel darker than near-white).
      let minX = SIZE, minY = SIZE, maxX = -1, maxY = -1;
      for (let y = 0; y < SIZE; y++) {
        for (let x = 0; x < SIZE; x++) {
          if (img[(y * SIZE + x) * 4] < 250) {
            if (x < minX) minX = x;
            if (x > maxX) maxX = x;
            if (y < minY) minY = y;
            if (y > maxY) maxY = y;
          }
        }
      }
      if (maxX < 0) return null; // blank canvas
      // Fit the ink box into a 20x20 box centered in the 28x28 grid,
      // exactly how MNIST digits are normalized.
      // NOTE: the grid MUST be filled WHITE here, not black. The input
      // formula below is `1 - red/255` (white board -> 0, black ink ->
      // 1), so a black fill would turn the border around the digit into
      // ink (input 1) — a bright frame the model never saw in training.
      // That one-colour bug made the live demo misread most digits
      // (verified: 0/6 MLP, 2/5 CNN) while every offline check passed.
      const w = maxX - minX + 1, h = maxY - minY + 1;
      const scale = BOX / Math.max(w, h);
      const dw = w * scale, dh = h * scale;
      const dx = (GRID - dw) / 2, dy = (GRID - dh) / 2;
      normCtx.fillStyle = '#ffffff';
      normCtx.fillRect(0, 0, GRID, GRID);
      normCtx.drawImage(canvas, minX, minY, w, h, dx, dy, dw, dh);
      const small = normCtx.getImageData(0, 0, GRID, GRID).data;
      // 2x2 mean-pool to 14x14, ink = 1 (black) .. 0 (white), /255.
      const input = new Array(196);
      for (let r = 0; r < 14; r++) {
        for (let c = 0; c < 14; c++) {
          let sum = 0;
          for (let dr = 0; dr < 2; dr++) {
            for (let dc = 0; dc < 2; dc++) {
              sum += small[((2 * r + dr) * GRID + (2 * c + dc)) * 4];
            }
          }
          input[r * 14 + c] = 1 - sum / 4 / 255;
        }
      }
      return input;
    }

    function drawPreview(input) {
      const cell = preview.width / 14;
      for (let r = 0; r < 14; r++) {
        for (let c = 0; c < 14; c++) {
          const v = Math.round((1 - input[r * 14 + c]) * 255);
          previewCtx.fillStyle = `rgb(${v},${v},${v})`;
          previewCtx.fillRect(c * cell, r * cell, cell + 1, cell + 1);
        }
      }
    }

    // Words-mode preview: one 14x14 tile per segment, side by side
    // in the 140x140 preview box, vertically centred. Each tile is
    // the 14x14 input for that segment from the same transform the
    // letter CNN path uses (demo/word.js segmentToInput, same
    // threshold as recognizeWord in classifyWord below) but on the
    // column-masked grid described next, so it is not always the
    // exact unmasked input classifyWord fed the CNN. It is drawn
    // with the same greyscale mapping
    // as drawPreview. A single segment fills the box exactly like
    // Digits/Letters mode; no segments (blank word) leaves the
    // preview white.
    //
    // The grid is masked to the segment's own columns before the
    // call: segmentToInput's 28x28 sampling window spans
    // +-13.5/scale source pixels around the segment's bbox centre,
    // and for a tall narrow segment (scale = 20/max(w, h)) that is
    // far wider than the segment itself -- so without masking the
    // neighbouring letters bleed into the tile (live bug 2026-12-05:
    // drawing "HI" previewed three shapes, "HHI", two components
    // in each tile). The mask is preview-only: recognizeWord still
    // feeds the classifier the unmasked input, so classification,
    // the measured word accuracy and the JS/Python parity are
    // untouched.
    function drawWordPreview(grid, segments) {
      previewCtx.fillStyle = '#ffffff';
      previewCtx.fillRect(0, 0, preview.width, preview.height);
      if (!segments || segments.length === 0 ||
        typeof segmentToInput === 'undefined') return;
      const cell = preview.width / (14 * segments.length);
      const yOff = (preview.height - 14 * cell) / 2;
      segments.forEach((seg, i) => {
        const masked = grid.slice();
        for (let r = 0; r < SIZE; r++) {
          const base = r * SIZE;
          for (let c = 0; c < seg[0]; c++) masked[base + c] = 255;
          for (let c = seg[1] + 1; c < SIZE; c++) masked[base + c] = 255;
        }
        const input = segmentToInput(masked, SIZE, SIZE, seg[0], seg[1],
          250, false);
        if (!input) return;
        for (let r = 0; r < 14; r++) {
          for (let c = 0; c < 14; c++) {
            const v = Math.round((1 - input[r * 14 + c]) * 255);
            previewCtx.fillStyle = `rgb(${v},${v},${v})`;
            previewCtx.fillRect(i * 14 * cell + c * cell,
              yOff + r * cell, cell + 1, cell + 1);
          }
        }
      });
    }

    function classify() {
      if (!hasInk) return;
      if (mode === 'word') { classifyWord(); return; }
      const input = canvasToInput();
      if (!input) {
        resultEl.textContent = promptText();
        topEl.innerHTML = '';
        return;
      }
      drawPreview(input);
      let label, confidence, probs;
      if (mode === 'letter') {
        // Letter mode (Track 4): the EMNIST Letters CNN
        // (demo/cnn_letter.js); same canvas preprocessing as digits.
        // Shipped 2026-12-11: the routed predictor (main model +
        // LI/GQ pair specialists, GQ bias +0.75) when the specialist
        // weights loaded; main model alone as the fallback.
        if (!letterOk) {
          resultEl.textContent =
            'Letter model did not load — try Digits mode.';
          topEl.innerHTML = '';
          return;
        }
        const useRouted = routedOk;
        const r = useRouted
          ? cnnPredictLetterRouted(input, LETTER_WEIGHTS,
              LETTER_SPECIALIST_LI_WEIGHTS,
              LETTER_SPECIALIST_GQ_WEIGHTS)
          : cnnPredictLetter(input, LETTER_WEIGHTS);
        label = r.letter;
        confidence = r.confidence;
        probs = r.probs;
        resultEl.textContent =
          `I think that's the letter ${label} — ` +
          `${(confidence * 100).toFixed(1)}% sure.`;
      } else {
        // The live canvas classifies with the CNN (demo/cnn_digit.js);
        // fall back to the old MLP only if the CNN did not load
        // (or loaded corrupt -- digitCnnOk covers both).
        const cnnUsable = digitCnnOk;
        if (!cnnUsable && !digitMlpOk) {
          resultEl.textContent =
            'Digit model did not load — neither the CNN nor the ' +
            'fallback MLP is available.';
          topEl.innerHTML = '';
          return;
        }
        const predictor = cnnUsable
          ? (inp) => cnnPredictDigit(inp, CNN_DIGIT_WEIGHTS)
          : predictDigit;
        const r = predictor(input);
        label = r.digit;
        confidence = r.confidence;
        probs = r.probs;
        resultEl.textContent =
          `I think that's a ${label} — ${(confidence * 100).toFixed(1)}% sure.`;
      }
      const ranked = probs
        .map((p, i) => ({
          d: mode === 'letter' ? String.fromCharCode(65 + i) : i, p,
        }))
        .sort((a, b) => b.p - a.p)
        .slice(0, 3);
      topEl.innerHTML = ranked.map(({ d, p }) =>
        `<div class="bar-row"><span class="bar-label">${d}</span>` +
        `<span class="bar-track"><span class="bar-fill" ` +
        `style="width:${(p * 100).toFixed(1)}%"></span></span>` +
        `<span class="bar-pct">${(p * 100).toFixed(1)}%</span></div>`
      ).join('');
    }

    // Word mode (Track 5): split the canvas into letters at the
    // empty columns between strokes (demo/word.js), read each letter
    // with the letter CNN, and join them into a word. The preview
    // shows what the network sees per letter: drawWordPreview draws
    // one 14x14 tile per segment, side by side.
    function classifyWord() {
      if (typeof recognizeWord === 'undefined' || !letterOk) {
        resultEl.textContent =
          'Word model did not load — try Digits mode.';
        topEl.innerHTML = '';
        return;
      }
      const data = ctx.getImageData(0, 0, SIZE, SIZE).data;
      const red = new Array(SIZE * SIZE);
      for (let i = 0; i < SIZE * SIZE; i++) red[i] = data[i * 4];
      const r = recognizeWord(red, SIZE, SIZE, LETTER_WEIGHTS, {
        threshold: 250, inkAbove: false, mergeGap: 8, minWidth: 8,
      });
      drawWordPreview(red, r.segments);
      if (r.word === '') {
        resultEl.textContent = promptText();
        topEl.innerHTML = '';
        return;
      }
      resultEl.textContent =
        `I think that's the word ${r.word}.`;
      topEl.innerHTML = r.letters.map(({ letter, confidence }) =>
        `<div class="bar-row"><span class="bar-label">${letter}</span>` +
        `<span class="bar-track"><span class="bar-fill" ` +
        `style="width:${(confidence * 100).toFixed(1)}%"></span></span>` +
        `<span class="bar-pct">${(confidence * 100).toFixed(1)}%</span></div>`
      ).join('');
    }

    function clearBoard() {
      ctx.fillStyle = '#ffffff';
      ctx.fillRect(0, 0, SIZE, SIZE);
      previewCtx.fillStyle = '#ffffff';
      previewCtx.fillRect(0, 0, preview.width, preview.height);
      hasInk = false;
      resultEl.textContent = promptText();
      topEl.innerHTML = '';
      if (announceTimer) { clearTimeout(announceTimer); announceTimer = null; }
      if (announceEl) announceEl.textContent = '';
    }

    canvas.addEventListener('pointerdown', startStroke);
    canvas.addEventListener('pointermove', moveStroke);
    canvas.addEventListener('pointerup', endStroke);
    canvas.addEventListener('pointercancel', endStroke);
    canvas.addEventListener('pointerleave', endStroke);
    // Touch scrolling must not fight with drawing.
    canvas.style.touchAction = 'none';

    // ---- keyboard drawing (accessibility) -------------------------
    // Canvas is focusable (tabindex=0). Arrow keys move the pen
    // (Shift = bigger step), holding Space while moving draws with
    // the same pen as the pointer, Enter classifies + announces.
    // The pen ring is an HTML overlay, never painted on the canvas,
    // so it cannot pollute the ink the classifier reads.
    let penX = SIZE / 2, penY = SIZE / 2, spaceDown = false;
    function showPen() {
      if (keyCursorEl && keyCursorEl.style) {
        keyCursorEl.style.left = (penX / SIZE * 100) + '%';
        keyCursorEl.style.top = (penY / SIZE * 100) + '%';
      }
      if (keyStatusEl) {
        keyStatusEl.textContent =
          'Pen at ' + Math.round(penX) + ', ' + Math.round(penY) +
          (spaceDown ? ' (drawing)' : '') +
          '. Hold Space and use arrow keys to draw.';
      }
    }
    function announceGuess() {
      classify();
      announce(resultEl.textContent);
    }
    canvas.addEventListener('keydown', (event) => {
      const step = event.shiftKey ? 24 : 8;
      let dx = 0, dy = 0;
      if (event.key === 'ArrowLeft') dx = -step;
      else if (event.key === 'ArrowRight') dx = step;
      else if (event.key === 'ArrowUp') dy = -step;
      else if (event.key === 'ArrowDown') dy = step;
      else if (event.key === ' ') {
        event.preventDefault();
        if (!spaceDown) {
          spaceDown = true;
          ctx.beginPath();
          ctx.moveTo(penX, penY);
          ctx.lineTo(penX + 0.01, penY + 0.01);
          ctx.stroke();
          hasInk = true;
          showPen();
        }
        return;
      } else if (event.key === 'Enter') {
        event.preventDefault();
        announceGuess();
        return;
      } else return;
      event.preventDefault();
      const nx = Math.min(SIZE, Math.max(0, penX + dx));
      const ny = Math.min(SIZE, Math.max(0, penY + dy));
      if (spaceDown) {
        ctx.beginPath();
        ctx.moveTo(penX, penY);
        ctx.lineTo(nx, ny);
        ctx.stroke();
        hasInk = true;
        const now = Date.now();
        if (now - lastPredict > 150) {
          lastPredict = now; classify();
        }
      }
      penX = nx; penY = ny;
      showPen();
    });
    canvas.addEventListener('keyup', (event) => {
      if (event.key === ' ' && spaceDown) {
        event.preventDefault();
        spaceDown = false;
        showPen();
        announceGuess();
      }
    });
    showPen();

    document.getElementById('digit-clear').addEventListener('click', clearBoard);

    // Model card: real measured accuracy, from the training run.
    // Shows the active mode's model; the digit mode uses the CNN
    // model (falling back to the old MLP card only if the CNN weights
    // did not load), the letter mode uses the EMNIST Letters CNN.
    // The card must describe the predictor classify() will actually
    // run: letter/word live drawing uses the pair-specialist routed
    // wrapper when the specialist weights loaded, while
    // LETTER_MODEL_INFO measures the main model alone and
    // WORD_MODEL_INFO measures the routed wrapper -- say which, so
    // the numbers cannot silently describe a different predictor
    // after a partial load.
    function routedLoaded() {
      return routedOk;
    }
    // Main letter model usable at all (classify()'s own condition,
    // shape guard included): specialists alone cannot classify --
    // the routed wrapper runs on top of the main model, so a card
    // must never claim routed (or main-alone) drawing when this
    // is false.
    function letterUsable() {
      return letterOk;
    }
    function updateInfo() {
      // Every mode sets the card itself, including when its model
      // did not load: falling through to another mode's card (or
      // leaving the previous mode's card up) would attach that
      // model's numbers to a predictor that is not running.
      if (mode === 'word') {
        if (typeof recognizeWord === 'undefined' || !letterUsable()) {
          infoEl.textContent =
            'Word model did not load here, so word drawing is ' +
            'unavailable — the word numbers in the page notes do ' +
            'not describe anything running on this page. ' +
            'Try Digits mode.';
          return;
        }
        if (typeof WORD_MODEL_INFO === 'undefined' ||
          !infoOk(WORD_MODEL_INFO, ['wordTotal', 'wordAccuracyNormal',
            'wordCorrectNormal', 'letterAccuracyNormal'])) {
          infoEl.textContent =
            'Word mode (experimental): each letter is read by the ' +
            (routedLoaded()
              ? 'pair-specialist routed letter wrapper, which is ' +
                'loaded and is what your drawing uses. '
              : 'main letter model alone — the pair specialists ' +
                'did not load here. ') +
            'Runs entirely in your browser.';
          return;
        }
        const info = WORD_MODEL_INFO;
        infoEl.textContent =
          `Word mode (experimental): the canvas is split into letters ` +
          `at the gaps between strokes and each letter is read by the ` +
          `EMNIST letter CNN. On ${info.wordTotal} synthetic test ` +
          `words it reads ` +
          `${(info.wordAccuracyNormal * 100).toFixed(1)}% fully ` +
          `correct (${info.wordCorrectNormal}/${info.wordTotal}) and ` +
          `${(info.letterAccuracyNormal * 100).toFixed(1)}% of letters ` +
          `right — words are hard because letter errors multiply, and ` +
          `real handwriting (touching, slanted letters) is harder ` +
          `than the synthetic test. ` +
          (routedLoaded()
            ? `Those numbers were measured with the pair-specialist ` +
              `routed wrapper, which is loaded and is what your ` +
              `drawing uses. `
            : `Those numbers were measured with the pair-specialist ` +
              `routed wrapper, which did not load here — your drawing ` +
              `uses the main letter model alone, so expect different ` +
              `(lower) word accuracy. `) +
          `Runs entirely in your browser.`;
        return;
      }
      if (mode === 'letter') {
        if (!letterUsable()) {
          infoEl.textContent =
            'Letter model did not load here, so letter drawing is ' +
            'unavailable — the letter numbers in the page notes do ' +
            'not describe anything running on this page. ' +
            'Try Digits mode.';
          return;
        }
        if (typeof LETTER_MODEL_INFO === 'undefined' ||
          !infoOk(LETTER_MODEL_INFO, ['convFilters', 'hidden',
            'classes', 'trainSize', 'testAccuracy', 'testTotal',
            'testCorrect'])) {
          infoEl.textContent =
            'Letter mode: your drawing uses ' +
            (routedLoaded()
              ? 'the pair-specialist routed wrapper on top of the ' +
                'main letter model. '
              : 'the main letter model alone — the pair specialists ' +
                'did not load here. ') +
            'Runs entirely in your browser.';
          return;
        }
        const info = LETTER_MODEL_INFO;
        infoEl.textContent =
          `Tiny CNN (Conv2D ${info.convFilters}×3×3 → MaxPool → Dense ${info.hidden} → ${info.classes} softmax) trained from ` +
          `scratch on ${info.trainSize.toLocaleString()} EMNIST letters (A–Z) — ` +
          `${(info.testAccuracy * 100).toFixed(2)}% on ` +
          `${info.testTotal.toLocaleString()} held-out test letters ` +
          `(${info.testCorrect}/${info.testTotal}) for this main model ` +
          `alone. ` +
          (routedLoaded()
            ? `Your drawing also uses the pair-specialist routed ` +
              `wrapper on top of it (wrapper score in the page notes ` +
              `above). `
            : `The pair specialists did not load here, so your ` +
              `drawing uses this main model alone. `) +
          `Runs entirely in your browser.`;
        return;
      }
      // Digit mode. Same CNN condition classify() uses (shape
      // guard included), so the card never shows CNN numbers while
      // the MLP is classifying (or the reverse when only the info
      // object is missing/corrupt).
      const cnnUsable = digitCnnOk;
      const mlpUsable = digitMlpOk;
      if (cnnUsable && typeof CNN_DIGIT_MODEL_INFO !== 'undefined' &&
        infoOk(CNN_DIGIT_MODEL_INFO, ['convFilters', 'hidden',
          'trainSize', 'testAccuracy', 'testTotal', 'testCorrect'])) {
        const cnnInfo = CNN_DIGIT_MODEL_INFO;
        infoEl.textContent =
          `Tiny CNN (Conv2D ${cnnInfo.convFilters}×3×3 → MaxPool → Dense ${cnnInfo.hidden} → 10 softmax) trained from ` +
          `scratch on ${cnnInfo.trainSize.toLocaleString()} MNIST digits — ` +
          `${(cnnInfo.testAccuracy * 100).toFixed(2)}% on ` +
          `${cnnInfo.testTotal.toLocaleString()} held-out test digits ` +
          `(${cnnInfo.testCorrect}/${cnnInfo.testTotal}). Runs entirely in your browser.`;
      } else if (cnnUsable) {
        infoEl.textContent =
          'Digit CNN loaded and is what your drawing uses. ' +
          'Runs entirely in your browser.';
      } else if (mlpUsable &&
        typeof DIGIT_MODEL_INFO !== 'undefined' &&
        infoOk(DIGIT_MODEL_INFO, ['hidden', 'trainSize',
          'testAccuracy', 'testTotal', 'testCorrect'])) {
        const info = DIGIT_MODEL_INFO;
        infoEl.textContent =
          `Tiny MLP (196 → ${info.hidden} tanh → 10 softmax) trained from ` +
          `scratch on ${info.trainSize.toLocaleString()} MNIST digits — ` +
          `${(info.testAccuracy * 100).toFixed(2)}% on ` +
          `${info.testTotal.toLocaleString()} held-out test digits ` +
          `(${info.testCorrect}/${info.testTotal}). ` +
          `The digit CNN did not load here, so this older MLP is ` +
          `the fallback your drawing uses — the CNN numbers in ` +
          `the page notes above do not describe it. ` +
          `Runs entirely in your browser.`;
      } else if (mlpUsable) {
        infoEl.textContent =
          'The digit CNN did not load here, so the older MLP ' +
          'fallback is what your drawing uses. ' +
          'Runs entirely in your browser.';
      } else {
        infoEl.textContent =
          'Digit model did not load here — neither the CNN nor ' +
          'the fallback MLP is available, so digit drawing is ' +
          'unavailable.';
      }
    }

    // Digit / Letter / Word toggle (Track 4, Track 5 adds Words).
    // Switching modes keeps the drawing and re-classifies it with the
    // other model.
    const digitModeBtn = document.getElementById('digit-mode-btn');
    const letterModeBtn = document.getElementById('letter-mode-btn');
    const wordModeBtn = document.getElementById('word-mode-btn');
    function setMode(next) {
      if (next !== 'digit' && next !== 'letter' && next !== 'word') {
        return;
      }
      mode = next;
      digitModeBtn.setAttribute('aria-pressed',
        mode === 'digit' ? 'true' : 'false');
      letterModeBtn.setAttribute('aria-pressed',
        mode === 'letter' ? 'true' : 'false');
      wordModeBtn.setAttribute('aria-pressed',
        mode === 'word' ? 'true' : 'false');
      updateInfo();
      if (hasInk) classify();
      else {
        resultEl.textContent = promptText();
        topEl.innerHTML = '';
      }
    }
    digitModeBtn.addEventListener('click', () => setMode('digit'));
    letterModeBtn.addEventListener('click', () => setMode('letter'));
    wordModeBtn.addEventListener('click', () => setMode('word'));

    updateInfo();
    clearBoard();
  })();
}
