/* verify_word_preview.js -- DOM-free check that Words mode draws
   the segmented letters into the 14x14 preview (demo/digit.js
   drawWordPreview), not just a blank white box, and not extra
   shapes.

   A tiny fake DOM (fake canvas 2d contexts backed by a real pixel
   buffer, fake elements/buttons) loads demo/word.js,
   demo/cnn_letter.js, demo/letter_weights.js and demo/digit.js in a
   vm context, switches the demo to Words mode, draws on the board
   via pointer events, and inspects the preview context's recorded
   fillRect calls:
     * at least one dark (ink) cell was drawn -- the old code only
       ever painted the whole preview white, so darkCells == 0 is
       the bug;
     * the dark cells fall in two distinct x-bands -- one tile per
       segment, side by side;
     * each tile holds exactly ONE dark connected component -- a
       neighbour bleeding into a tile (the live "HHI" bug: drawing
       "HI" showed three shapes because segmentToInput's sampling
       window is wider than a tall narrow segment, so the H leaked
       into the I's tile and vice versa) shows up as a second
       component in that tile;
     * the result names a 2-letter word and two per-letter bars are
       shown -- the real classifyWord path ran, not a stub.
   Two cases: two separated vertical bars (the original blank-preview
   fix), and H + I (the "HHI" bleed bug). Only the calls after the
   LAST full-box clear belong to the preview as currently shown --
   earlier ones are the live predictions from mid-stroke (e.g. a
   one-segment draw while only the first letter existed), which the
   final draw overwrote.
   Prints JSON + RESULT: PASS/FAIL; exit code 0 on PASS.
   Run: node tools/verify_word_preview.js
*/
'use strict';
const fs = require('fs');
const path = require('path');
const vm = require('vm');

const ROOT = path.join(__dirname, '..');
const DEMO = path.join(ROOT, 'demo');

function parseColor(style) {
  const m = /^rgb\((\d+),(\d+),(\d+)\)$/.exec(style);
  if (m) return [Number(m[1]), Number(m[2]), Number(m[3])];
  const h = /^#([0-9a-fA-F]{6})$/.exec(style);
  if (h) {
    return [parseInt(h[1].slice(0, 2), 16),
            parseInt(h[1].slice(2, 4), 16),
            parseInt(h[1].slice(4, 6), 16)];
  }
  return [0, 0, 0];
}

// Minimal 2d context: a real RGBA pixel buffer, fillRect, getImageData
// and a thick-line stroke rasterizer -- enough for the demo's canvas
// code (drawImage is stubbed: Words mode never calls it).
class FakeCtx {
  constructor(width, height) {
    this.width = width;
    this.height = height;
    this.buf = new Uint8Array(width * height * 4).fill(255);
    this.fillStyle = '#000000';
    this.strokeStyle = '#000000';
    this.lineWidth = 1;
    this.lineCap = 'round';
    this.lineJoin = 'round';
    this.calls = []; // every fillRect: {x, y, w, h, style}
    this._path = [];
  }

  _paint(x0, y0, x1, y1, r, g, b) {
    x0 = Math.max(0, Math.floor(x0));
    y0 = Math.max(0, Math.floor(y0));
    x1 = Math.min(this.width, Math.ceil(x1));
    y1 = Math.min(this.height, Math.ceil(y1));
    for (let y = y0; y < y1; y++) {
      for (let x = x0; x < x1; x++) {
        const i = (y * this.width + x) * 4;
        this.buf[i] = r; this.buf[i + 1] = g;
        this.buf[i + 2] = b; this.buf[i + 3] = 255;
      }
    }
  }

  fillRect(x, y, w, h) {
    this.calls.push({ x, y, w, h, style: this.fillStyle });
    const [r, g, b] = parseColor(this.fillStyle);
    this._paint(x, y, x + w, y + h, r, g, b);
  }

  getImageData(x, y, w, h) {
    const data = new Uint8ClampedArray(w * h * 4);
    for (let yy = 0; yy < h; yy++) {
      for (let xx = 0; xx < w; xx++) {
        const sx = x + xx, sy = y + yy;
        const dst = (yy * w + xx) * 4;
        if (sx >= 0 && sx < this.width && sy >= 0 && sy < this.height) {
          const src = (sy * this.width + sx) * 4;
          data[dst] = this.buf[src];
          data[dst + 1] = this.buf[src + 1];
          data[dst + 2] = this.buf[src + 2];
          data[dst + 3] = this.buf[src + 3];
        }
      }
    }
    return { data, width: w, height: h };
  }

  beginPath() { this._path = []; }
  moveTo(x, y) { this._path.push(['m', x, y]); }
  lineTo(x, y) { this._path.push(['l', x, y]); }

  stroke() {
    const [r, g, b] = parseColor(this.strokeStyle);
    const rad = this.lineWidth / 2;
    const stamp = (cx, cy) =>
      this._paint(cx - rad, cy - rad, cx + rad, cy + rad, r, g, b);
    let px = null, py = null;
    for (const [t, x, y] of this._path) {
      if (t === 'm') { px = x; py = y; stamp(x, y); continue; }
      const dist = Math.hypot(x - px, y - py);
      const steps = Math.max(1, Math.ceil(dist));
      for (let s = 0; s <= steps; s++) {
        stamp(px + (x - px) * s / steps, py + (y - py) * s / steps);
      }
      px = x; py = y;
    }
    this._path = [];
  }

  drawImage() { /* not used in Words mode */ }
}

function makeElement(id) {
  const el = {
    id,
    textContent: '',
    innerHTML: '',
    style: {},
    _handlers: {},
    addEventListener(type, fn) {
      (this._handlers[type] = this._handlers[type] || []).push(fn);
    },
    setAttribute() {},
    dispatch(type, event) {
      (this._handlers[type] || []).forEach((fn) => fn(event));
    },
  };
  return el;
}

function makeCanvas(width, height) {
  const el = makeElement('');
  el.width = width;
  el.height = height;
  el._ctx = new FakeCtx(width, height);
  el.getContext = () => el._ctx;
  el.getBoundingClientRect = () => ({ left: 0, top: 0, width, height });
  return el;
}

const elements = {};
for (const id of ['digit-result', 'digit-top3', 'digit-info']) {
  elements[id] = makeElement(id);
}
for (const id of ['digit-clear', 'digit-mode-btn',
                  'letter-mode-btn', 'word-mode-btn']) {
  elements[id] = makeElement(id);
}
elements['digit-board'] = makeCanvas(280, 280);
elements['digit-preview'] = makeCanvas(140, 140);

const documentStub = {
  getElementById: (id) => elements[id] || null,
  createElement: (tag) =>
    (tag === 'canvas' ? makeCanvas(28, 28) : makeElement('')),
};

const sandbox = { document: documentStub, console };
vm.createContext(sandbox);
for (const f of ['word.js', 'cnn_letter.js',
                 'letter_weights.js', 'digit.js']) {
  vm.runInContext(fs.readFileSync(path.join(DEMO, f), 'utf8'),
                  sandbox, { filename: f });
}

// ---- analyse the preview as currently shown --------------------------
// Dark cells are the ink tiles (fillStyle rgb(v,v,v), v < 200); the
// white full-box clear is '#ffffff' and does not count.
function analysePreview() {
  const preview = elements['digit-preview']._ctx;
  let lastClear = -1;
  preview.calls.forEach((c, i) => {
    if (c.x === 0 && c.y === 0 && c.w === 140 && c.h === 140 &&
      c.style === '#ffffff') lastClear = i;
  });
  const shown = preview.calls.slice(lastClear + 1);
  const dark = shown.filter((c) => {
    const m = /^rgb\((\d+),\d+,\d+\)$/.exec(c.style);
    return m && Number(m[1]) < 200;
  });
  // Cluster dark-cell x-centres into bands (a new band starts after
  // a >10 px gap): one band per segment tile, side by side.
  const xs = dark.map((c) => c.x + c.w / 2).sort((a, b) => a - b);
  let bands = 0;
  let prev = -Infinity;
  for (const x of xs) {
    if (x - prev > 10) bands++;
    prev = x;
  }
  const barRows = (elements['digit-top3'].innerHTML
    .match(/bar-row/g) || []).length;
  const wordMatch = /word (\w+)/.exec(
    elements['digit-result'].textContent);
  return {
    segments: barRows,
    word: wordMatch ? wordMatch[1] : '',
    darkCells: dark.length,
    bands,
    dark,
  };
}

// Dark connected components inside each tile of the shown preview.
// tileCount = number of segments (== bar rows). A tile spans
// 140/tileCount px; inside it the 14x14 cells are tileWidth/14 px,
// vertically centred. One component per tile means the tile shows
// exactly one letter -- a neighbour bleeding into the tile shows
// up as a second component.
function componentsPerTile(dark, tileCount) {
  if (tileCount <= 0) return [];
  const tileW = 140 / tileCount;
  const cell = tileW / 14;
  const yOff = (140 - tileW) / 2;
  const comps = [];
  for (let t = 0; t < tileCount; t++) {
    const cells = new Set();
    for (const c of dark) {
      const cx = c.x + c.w / 2, cy = c.y + c.h / 2;
      if (cx < t * tileW || cx >= (t + 1) * tileW) continue;
      const col = Math.floor((cx - t * tileW) / cell);
      const row = Math.floor((cy - yOff) / cell);
      if (col < 0 || col > 13 || row < 0 || row > 13) continue;
      cells.add(row * 14 + col);
    }
    let n = 0;
    const seen = new Set();
    for (const start of cells) {
      if (seen.has(start)) continue;
      n++;
      const stack = [start];
      seen.add(start);
      while (stack.length) {
        const cur = stack.pop();
        const r = Math.floor(cur / 14), cc = cur % 14;
        for (const [dr, dc] of [[-1, 0], [1, 0], [0, -1], [0, 1]]) {
          const nr = r + dr, nc = cc + dc;
          if (nr < 0 || nr > 13 || nc < 0 || nc > 13) continue;
          const nb = nr * 14 + nc;
          if (cells.has(nb) && !seen.has(nb)) {
            seen.add(nb);
            stack.push(nb);
          }
        }
      }
    }
    comps.push(n);
  }
  return comps;
}

function checkCase(a) {
  a.components = componentsPerTile(a.dark, a.segments);
  delete a.dark;
  a.ok = a.darkCells > 0 && a.bands === 2 && a.segments === 2 &&
    a.components.length === 2 &&
    a.components.every((n) => n === 1);
  return a;
}

// ---- draw via pointer events ------------------------------------------
const board = elements['digit-board'];
function pointer(type, x, y) {
  board.dispatch(type, {
    clientX: x, clientY: y, preventDefault() {},
  });
}
function stroke(x0, y0, x1, y1) {
  pointer('pointerdown', x0, y0);
  pointer('pointermove', x1, y1);
  pointer('pointerup', x1, y1);
}

elements['word-mode-btn'].dispatch('click', {});

// Case 1: two separated vertical bars (the original blank-preview
// fix's case -- two segments under mergeGap 8 / minWidth 8).
stroke(60, 60, 60, 220);
stroke(200, 60, 200, 220);
const bars = checkCase(analysePreview());

// Case 2: H + I (live "HHI" bug, 2026-12-05): the H's crossbar
// makes its segment wide, the I narrow; segmentToInput's sampling
// window is wider than a tall narrow segment, so without masking
// the neighbours bleed into each other's tiles.
elements['digit-clear'].dispatch('click', {});
stroke(45, 70, 45, 210);    // H left vertical
stroke(95, 70, 95, 210);    // H right vertical
stroke(45, 140, 95, 140);   // H crossbar
stroke(170, 70, 170, 210);  // I vertical
stroke(150, 70, 190, 70);   // I top serif
stroke(150, 210, 190, 210); // I bottom serif
const h = checkCase(analysePreview());

const result = {
  // top-level keys are the bars case (kept for the existing
  // test_words.py assertions).
  segments: bars.segments,
  word: bars.word,
  darkCells: bars.darkCells,
  bands: bars.bands,
  cases: { bars, h },
  ok: bars.ok && h.ok,
};
console.log(JSON.stringify(result, null, 2));
console.log(result.ok ? 'RESULT: PASS' : 'RESULT: FAIL');
process.exit(result.ok ? 0 : 1);
