# Letters notes — Track 4 (EMNIST Letters, A–Z)

> **Status 2026-12-21 (current truth; the rest of this file is the
> 2026-12-04 record of the original 3-epoch model and is kept as
> history):** README integration is DONE and the shipped letter
> model is now the **5-epoch** continuation: **88.45% raw
> (18,398/20,800) / 88.11% canvas (18,327/20,800)** on the full
> EMNIST Letters test set (`benchmarks/emnist_letter_results.json`).
> The browser demo additionally wraps it with LI/GQ pair specialists
> (GQ bias +0.75): **88.41% raw (18,390/20,800) / 88.39% canvas
> (18,386/20,800)**, G 71.4% / Q 74.0% on canvas — see README and
> `benchmarks/letters_verify_2026-12-21.md`. That wrapper is
> demo-only: Python `load("letters")` does NOT include it and
> returns the 5-epoch main model (88.45% / 88.11%; weak letters
> canvas G 67.2%, L 67.4%, Q 73.4%, I 77.0%). The 87.79% /
> 87.40% figures below are the superseded 3-epoch model; do not
> quote them as current. A 10-epoch continuation was worse (raw
> 87.70% (18,242/20,800), canvas 88.24% (18,353/20,800); record
> README me hai) and was not shipped. Demo URL is now
> https://abhiyadav.cv/demo/ (the github.io URL below redirects
> there). `tools/verify_letter_model.py` re-verifies the shipped
> 5-epoch weights against `benchmarks/emnist_letter_results.json`
> on the full 20,800 test set (it downloads the EMNIST .gz files
> into gitignored `data/emnist/` on first run).
>
> Original 2026-12-04 notes follow. All numbers below were
> measured then, re-verified from the then-saved weights.

## What was built

Same tiny CNN as the digit demo, 26 outputs: 14×14×1 → Conv2D(8, 3×3,
ReLU) → MaxPool2D(2×2) → flatten (288) → Dense(64, ReLU) → Dense(26,
softmax), cross-entropy, mini-batch Adam lr 0.003, batch 32, 3 epochs.
Trained by `benchmarks/run_emnist_letters.py` on the FULL EMNIST
Letters dataset (124,800 train / 20,800 test). 20,266 parameters.

## Verified numbers (2026-12-04)

- **Raw test accuracy (3-epoch run, superseded; current 5-epoch model:
  88.45% raw (18,398/20,800) / 88.11% canvas (18,327/20,800)):
  87.79% (18,260/20,800)**
- **Canvas-transformed test accuracy (3-epoch run, superseded):
  87.40% (18,180/20,800)**
- Loss history (per epoch): 1.169032 → 0.781410 → 0.702112
  (random-guess loss for 26 classes is ln 26 ≈ 3.26)
- Training time: 4,490.7 s total (epochs 1,638 s / 1,380 s / 1,472 s;
  11.99 ms/sample). Augmentation (once): ~9 min. Pace measured first:
  6.2 ms/image augmentation, 26.59 ms/sample training (that pace run
  ran under heavy contention from parallel workers; the real run did
  11–13 ms/sample).
- JS port exact vs Python: max |diff| 4.72e-6 over 20 check vectors,
  0 prediction mismatches (`node tools/verify_letters_js.js`: PASS).
- Test suite: `tests/test_emnist_letters.py` — 9 tests, all passing.
  Canvas subset in the suite: 911/1,040 = 87.6% (first 40/class).
- Per-letter canvas accuracy (full 20,800 test set, worst first):
  L 59.4%, G 60.4%, Q 77.2%, I 79.1%, A 80.1%, D 80.8%, H 85.9%,
  J 86.0%, R 86.9%, N 87.2%, U 87.4%, F 88.0%, B 90.0%, V 90.0%,
  E 90.2%, X 91.5%, Y 92.4%, W 93.0%, C 93.1%, K 93.5%, T 95.1%,
  P 95.5%, Z 97.2%, S 97.4%, O 97.5%, M 97.6%.
- Top confusions (true → predicted, out of 800): L→I 300, G→Q 193,
  I→L 128, D→O 70, Q→A 46, Q→G 44, J→I 41, E→C 41, N→M 40, H→K 37,
  U→V 36, C→E 34. L/I and G/Q are the classic hard pairs (vertical
  strokes; G/Q bowls) — genuine shape confusions, not an orientation
  error: if the transpose were wrong, accuracy would be near chance
  on every letter, not 87.79% (3-epoch run; current 5-epoch model:
  88.45% raw / 88.11% canvas) with sensible confusions.

## Dataset — two corrections to the brief

1. **Counts: the brief said 88,800 train / 14,800 test. That is
   wrong.** The official EMNIST Letters split is **124,800 train /
   20,800 test** (145,600 total), verified from the IDX headers:
   exactly 4,800/class train, 800/class test, labels 1–26.
2. **Source: NIST's direct per-file URLs are dead** (301 to a landing
   page). The files came from the Hugging Face mirror
   Heliosoph/EMNIST, and were verified **byte-identical to NIST's
   official bundle** (`https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip`,
   561,753,746 bytes): the zip central directory's CRC32 +
   uncompressed size match all 4 downloaded `.gz` files exactly
   (checked with HTTP range requests — no 540 MB download).
   Files (local only, `data/emnist/`, gitignored): the 4
   `emnist-letters-*.gz` files (30,804,864 / 79,283 / 5,039,157 /
   144 bytes = 35,923,448 bytes = 35.92 MB total download on a
   first retrain, then cached), the augmented cache (`letter_train_aug.f32`,
   97,843,200 bytes = 124,800×196 float32, + labels + sidecar) and
   the per-epoch checkpoint (`letter_checkpoint.json`).
3. **Orientation: EMNIST images are stored TRANSPOSED.** The fix is a
   single matrix transpose, `img[r][c] = stored[c][r]` — **not** a
   rotation. Verified visually on individual samples (E, T, L, Z)
   and on the uppercase means of L, F and J: under the transpose they
   read as clean upright letters; under a 90° rotation T becomes an
   upside-down T and L becomes a gamma. (E and Z cannot discriminate:
   they are symmetric under a vertical flip, which is exactly the
   difference between transpose and a 90° rotation — T/L/F/J can,
   and all four agree on the transpose.) The loader transposes on
   load; a hand-drawn letter on the canvas is already upright, so the
   demo needs no transpose.

## Exact README text the integration touches

### 1. The MNIST results table (README.md, "### MNIST — real handwritten digits")

Current digit-demo row (verbatim):

| **Digit demo model** (`tools/export_cnn_digit_model.py`) | Tiny CNN 14×14×1 → Conv2D(8, 3×3, ReLU) → MaxPool2D(2×2) → Dense(64, ReLU) → Dense(10, softmax), Adam lr 0.003, 3 epochs | 32,570 augmented train examples (20,000 MNIST + mouse-style synthetic) | **raw test 96.87% (9,687/10,000), canvas-transformed test 97.02% (9,702/10,000)** |

Proposed new row directly below it (SUPERSEDED — integration done,
do not paste; kept as 2026-12-04 history):

| **Letter demo model** (`benchmarks/run_emnist_letters.py`) | Tiny CNN 14×14×1 → Conv2D(8, 3×3, ReLU) → MaxPool2D(2×2) → Dense(64, ReLU) → Dense(26, softmax), Adam lr 0.003, 3 epochs | 124,800 augmented train examples (full EMNIST Letters train set) | **raw test 87.79% (18,260/20,800), canvas-transformed test 87.40% (18,180/20,800)** |

Proposed paragraph after the digit-model paragraph (the one ending
"Worst digit on canvas is 9 at 93.1%.") — SUPERSEDED, integration
done, do not paste; kept as 2026-12-04 history:

> The same tiny CNN also reads letters. Trained on the full EMNIST
> Letters dataset (124,800 handwritten letters, A–Z, from NIST
> Special Database 19), it scores **87.79% raw / 87.40% canvas on
> the full 20,800-image test set**. Letters are harder than digits:
> 26 classes instead of 10, and the worst letters are the lookalikes
> — L at 59.4% (300 of its 800 test images read as I) and G at
> 60.4% (193 read as Q). Best letters are M (97.6%), O (97.5%) and
> S (97.4%). The demo canvas has a Digits/Letters toggle that swaps
> in this model live.

### 2. The Browser demo section (README.md, "## Browser demo")

Current bullet (verbatim):

- **Draw a digit** — draw a digit (0–9) on the canvas and a tiny
  CNN (Conv2D + pooling + Dense, trained on 32,570 augmented MNIST
  examples) classifies it live, with top-3 probabilities and a 14×14
  preview of what the network actually sees.

Proposed replacement (SUPERSEDED — integration done, do not paste;
kept as 2026-12-04 history):

- **Draw a digit or a letter** — draw a digit (0–9) or a letter
  (A–Z) on the canvas and a tiny CNN (Conv2D + pooling + Dense)
  classifies it live, with top-3 probabilities and a 14×14 preview
  of what the network actually sees. The digit model was trained on
  32,570 augmented MNIST examples; the letter model (toggle
  **Letters**) on the full 124,800-image EMNIST Letters set and
  scores 87.79% raw / 87.40% canvas on its 20,800-image test set.

Current top-of-README line (verbatim, for reference — the demo link
itself does not change):

- **Browser demos:** https://abhiyadavj2006-del.github.io/build-your-own-neural-network/demo/
  — draw a digit and watch a tiny CNN read it, click the XOR visualizer,
  generate GPT text, and generate GAN images, all in your browser.
  (Historical line: the current demo URL is https://abhiyadav.cv/demo/;
  the github.io URL 301-redirects there — verified 2026-12-21.)

Suggested tweak (optional): "draw a digit and watch a tiny CNN read
it" → "draw a digit or a letter and watch a tiny CNN read it".

### 3. Project structure (README.md, "## Project structure")

Suggested additions under the existing `benchmarks/` / `tools/` /
`demo/` listings:

- `benchmarks/run_emnist_letters.py` — trains the demo letter CNN
  on the full EMNIST Letters set, checkpointed per epoch, exports
  `demo/letter_weights.js`
- `tools/verify_letter_model.py` — re-verifies the letter model
  from its saved weights (exact match, raw + canvas)
- `tools/verify_letters_js.js` — JS-vs-Python check for the letter
  demo (max |diff| 4.72e-6)
- `demo/cnn_letter.js` + `demo/letter_weights.js` — letter CNN
  forward pass + weights (26 outputs, A–Z)

## Files created / changed (Track 4)

> Note (2026-12-21): Sizes in the list below are 2026-12-04
> creation-time sizes; today's shipped `data/emnist_letter_model.json`
> is 433,991 bytes (5-epoch) — see the status at the top of this file.

Created (new, nothing overwritten):
- `benchmarks/run_emnist_letters.py` — loader (IDX parse, transpose,
  label 1–26 → A–Z), LetterCNN, augmentation + float32 cache,
  per-epoch checkpointing, full-set eval, JS export
- `benchmarks/emnist_letter_results.json` — every number + config
- `benchmarks/emnist_letter.log` — full training log (gitignored,
  like the other `*.log` files)
- `data/emnist_letter_model.json` — weights + config (435,366 bytes)
- `data/emnist/` — dataset `.gz` files, aug cache, checkpoint
  (gitignored; never pushed)
- `demo/cnn_letter.js` — JS forward pass (26 outputs)
- `demo/letter_weights.js` — exported weights + LETTER_MODEL_INFO
  (195,184 bytes)
- `tools/emnist_letter_check_vectors.json` — 20 vectors + Python probs
- `tools/verify_letter_model.py` — independent re-verification
- `tools/verify_letters_js.js` — JS-vs-Python check
- `tests/test_emnist_letters.py` — 9 regression tests
- `docs/letters_notes.md` — this file

Changed (small, delimited edits only):
- `demo/index.html` — Digits/Letters toggle buttons + letter script
  tags; heading "Draw a digit or a letter"
- `demo/digit.js` — mode state, `classify()` branches on mode,
  `setMode()`, per-mode info line; digit path byte-identical in
  behaviour (same predictor, same prompts)
- `.gitignore` — added `data/emnist/` (dataset + local working files)

Verified untouched (mtimes predate this track): all shipped model
files (`data/cnn_digit_model.json`, `data/cnn_model.json`,
`data/mnist_model.json`, `data/gan_model.json`,
`data/gpt_model.json`, `data/gpt_model_300.json`), all shipped demo
weights (`demo/cnn_digit_weights.js`, `demo/digit_weights.js`),
`demo/cnn_digit.js`, and `README.md`.

## Still needs the parent

- **Live-browser test** (parent's job — not claimed here): draw
  letters in the demo (especially L, G, Q, I, A — the weak ones) in
  Letter mode and confirm the toggle, the letter predictions and the
  top-3 bars work; also confirm Digit mode is unchanged.
- **README integration** using the exact text above.
- **Push** to GitHub (and nothing to Hugging Face for this track).
- One VM restart hit during this track (during epoch 1, before any
  checkpoint existed): the run was relaunched and resumed cleanly
  from the cached augmented set, losing ~2 minutes of training.
  The per-epoch checkpoint then saved after epochs 1 and 2, so any
  later restart would lose at most one epoch.
