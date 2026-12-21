# Words notes — Track 5 (word recognition, experimental)

> **Status 2026-12-21 (current truth; the rest of this file is the
> 2026-12-04 record and is kept as history):** README integration
> is DONE, `load("words")` exists, and the demo has a Words mode
> (labelled experimental). The letter model underneath is now the
> 5-epoch model (88.45% raw / 88.11% canvas; demo pair-specialist
> wrapper 88.41% / 88.39%), not the 87.79% / 87.40% 3-epoch model
> quoted below. Current measured word numbers
> (`benchmarks/word_results.json`, same 200 synthetic words):
> main model alone **50.0% fully right (100/200), 87.38% of letters
> (831/951), 1 segmentation error** at normal spacing; tight
> spacing also 50.0% (100/200), 86.91% letters (823/947), 2 seg
> errors. With the demo pair-specialist wrapper: **51.5% fully
> right (103/200), 87.6% of letters (833/951)** (README;
> `benchmarks/gq_ship_results.json`) — but that wrapper
> is demo-only; the Python `load("words")` pipeline is the plain
> main model, so Python users should expect 50.0%, not 51.5%
> (`benchmarks/letters_verify_2026-12-21.md`). Verdict unchanged: about
> half of words fully right, touching letters break segmentation —
> experimental, not reliable word reading.
>
> Original 2026-12-04 notes follow. All numbers below were
> measured by `benchmarks/run_words.py` on synthetic words built
> from held-out EMNIST Letters test images (never trained on).

## What was built

No new model was trained. A drawn word is split into letters by
column gaps, each segment is normalised exactly like a single letter
(bbox fit into a 20×20 box in 28×28, bilinear resample, 2×2 pool to
14×14 — bit-identical to `canvas_transform` with `jitter=False`,
asserted in `tests/test_words.py`), each segment is read by Track 4's
letter CNN (`data/emnist_letter_model.json`, 20,266 params, 88.45%
raw / 88.11% canvas on the 20,800-image EMNIST Letters test set),
and the letters are joined into a word. Code: `src/wordrec.py`
(segmentation + normalisation + recognition),
`benchmarks/run_words.py` (synthetic-word evaluation),
`demo/word.js` (the same algorithms in plain JS, verified exact vs
Python by `tools/verify_words_js.js`), `demo/digit.js` + `demo/
index.html` (Words mode alongside the Track 4 Digits/Letters
toggle — small delimited edits only, both older modes untouched in
behaviour).

## Verified numbers (2026-12-04)

Test set: **200 synthetic words** (mean length 4.77 letters) from
the top 500 words (length 3–7, frequency ≥ 3) of
`data/tiny_shakespeare.txt`, sampled with seed 2026. Each word is
built by joining EMNIST Letters **TEST** images (800/class, held out
from the letter model's training) with per-boundary gaps and ±2 px
vertical jitter. No letter image was reused (0 reuses). No training
happened here at all, so no test word was trained on — and the words
are unseen as words: the letter model trained on single letters only.

- **Normal spacing (gap 2–6 px): word accuracy 50.5% (101/200),
  per-letter accuracy 86.12% (819/951), segmentation errors 1/200
  (0.5%)**
- **Tight spacing (gap 0–1 px): word accuracy 51.5% (103/200),
  per-letter accuracy 86.48% (819/947), segmentation errors 2/200
  (1.0%)**
- Per-letter accuracy is measured on correctly-segmented words only,
  so segmentation and classification errors are never conflated.
- The single normal-spacing segmentation error: NOT — the T split
  into two segments ([68,69] + [72,92]), a 2-column empty run inside
  the letter. Tight-spacing errors: STAY (A split) and WHO (W split)
  — same cause, intra-letter splits, never a merge of two letters.
- `merge_gap` trade-off, measured on the same 200 words: with
  `merge_gap=3` (instead of 1) normal-spacing seg errors drop 1 → 0
  and word accuracy is 51.0% (102/200), but tight-spacing seg errors
  jump 2 → 15 (7.5%) and word accuracy falls to 49.5% (99/200) —
  the wider merge starts joining adjacent letters. `merge_gap=1`
  was kept: best worst-case behaviour (max 1.0% seg errors across
  both spacings vs 7.5%).
- JS port exact vs Python: segments identical on all 4 check
  vectors, max 14×14-input |diff| 4.90e-7, max probability |diff|
  3.10e-6 (`node tools/verify_words_js.js`: PASS). The diffs are
  the 6-decimal rounding of the stored Python vectors, not drift:
  inputs are stored rounded to 6 decimals, so 5e-7 is the floor.
- Test suite: `tests/test_words.py` — 11 tests, all passing.
  30-word sanity subset: word 13/30 (43.3%), letter 124/150
  (82.7%), 0 seg errors.

## Example words (normal spacing, first 12 evaluated)

| true | predicted | letters (with confidence) |
|------|-----------|---------------------------|
| SPEAK | SPEOK | S:1.00 P:1.00 E:0.72 O:0.58 K:0.91 |
| CAUSE | EAASE | E:0.51 A:0.86 A:0.56 S:0.98 E:0.88 |
| HENCE | HENCE | H:0.99 E:1.00 N:0.99 C:0.99 E:0.99 |
| RIGHT | KIQHT | K:0.95 I:0.96 Q:0.40 H:1.00 T:0.83 |
| MEET | MEET | M:1.00 E:0.99 E:0.90 T:1.00 |
| FOUGHT | FOUQHT | F:0.90 O:0.99 U:0.97 Q:0.86 H:0.87 T:0.86 |
| STRONG | STAOHQ | S:0.99 T:1.00 A:0.68 O:0.99 H:0.40 Q:0.57 |
| TOUCH | TOUCH | T:0.87 O:0.96 U:0.95 C:0.98 H:0.85 |
| KNOW | KNOW | K:0.78 N:0.98 O:0.95 W:0.74 |
| COMING | COMLWG | C:0.95 O:0.71 M:0.99 L:0.78 W:0.60 G:0.95 |
| CONSUL | CONSHI | C:0.88 O:1.00 N:0.95 S:1.00 H:0.51 I:0.91 |
| FOOL | FOOI | F:0.87 O:0.98 O:0.98 I:0.93 |

The failure pattern is the letter model's, not the segmenter's:
G→Q (FOUGHT, STRONG), L→I (FOOL, COMING's N→L is the same
vertical-stroke confusion family), R→K (RIGHT), C→E (CAUSE). The
weak letters from Track 4 (L 59.4%, G 60.4%, Q 77.2%, I 79.1%)
are exactly the ones breaking words.

## HONEST verdict — words are NOT reliably recognised

**About half of words come out fully right (50.5% normal / 51.5%
tight spacing on 200 synthetic words), and that is the expected
ceiling of this approach, not a bug in it.** Per-letter accuracy
86.1% means a 5-letter word is fully right with probability roughly
0.874⁵ ≈ 51% even with perfect segmentation — and segmentation here
is nearly perfect (0.5–1.0% errors), so classification is the whole
bottleneck. Words containing L, G, Q or I are worse. This is a
negative result for "reliable word reading" and it is reported as
one: the demo calls Word mode experimental on the page itself, and
the info line gives the measured numbers.

Two honest caveats on the numbers themselves:

1. **Synthetic words are easier than real handwriting.**
   EMNIST letters carry ~4 px of empty margin inside their 28×28
   cells, so even a 0 px gap leaves ~8 empty columns between letters
   — that is why tight spacing barely hurts (51.5% vs 50.5%).
   Real handwriting has no such margins: letters touch, slant and
   overlap.
2. **The touching-letters limit IS measured, and it is severe.**
   With cells overlapping by 2–4 px (negative gaps — the closest
   synthetic stand-in for touching handwriting), segmentation errors
   jump to 13/30 (43%) on the same 30 words and word accuracy
   collapses 13/30 → 2/30 (asserted in `tests/test_words.py`).
   Column-gap segmentation cannot read touching letters. That is the
   boundary of this track.

## Next levers (not attempted — named, not claimed)

1. **Fix the letter model first.** Word accuracy is bounded by
   per-letter accuracy; the cheapest big win is the weak letters
   (L/G/Q/I). Retraining the Track 4 CNN with more capacity or with
   oversampled L/G/Q/I, or a second-stage disambiguator for the
   L/I and G/Q pairs, would lift every word at once. Rough bound:
   per-letter 86% → 93% would take 5-letter words from ~51% to
   ~70%.
2. **Segmentation that scores candidates (DP over cut points).**
   Instead of a fixed gap rule, enumerate candidate cut positions
   (empty-column runs only, so the count stays small) and pick the
   segmentation maximising summed letter-model log-probability
   with a per-segment penalty. Principled, stdlib-clean, and it
   would fix the intra-letter splits (NOT's T) without merging
   neighbours — but it does not fix touching letters either.
3. **A sequence model (CTC).** The real fix for touching letters
   is a model that reads the whole word strip without hard cuts —
   a small CNN + CTC loss over the letter sequence, trained on
   synthetic words. That is a new training job (new architecture,
   new loss, hours of training), not a tweak of this track.
4. **A word prior.** Constrain the joined letters to a dictionary
   (the Shakespeare top-500, or a real word list) and snap near
   misses to the closest word. Would rescue e.g. SPEOK → SPEAK and
   FOUQHT → FOUGHT, but it hides letter errors rather than fixing
   them and only helps in-vocabulary words.

## Exact README text the integration touches

Note: Track 4's README integration has NOT landed yet — README.md
still says "Draw a digit" in the Browser demo section (see below).
The proposed replacement below therefore covers BOTH tracks in one
edit (it supersedes the bullet Track 4's `docs/letters_notes.md`
proposed). Do not apply Track 4's bullet and this one separately.

### 1. The Browser demo section (README.md, "## Browser demo")

Current bullet (verbatim):

- **Draw a digit** — draw a digit (0–9) on the canvas and a tiny
  CNN (Conv2D + pooling + Dense, trained on 32,570 augmented MNIST
  examples) classifies it live, with top-3 probabilities and a 14×14
  preview of what the network actually sees.

Proposed replacement (SUPERSEDED — integration done, do not paste;
kept as 2026-12-04 history):

- **Draw a digit, a letter, or a word** — draw a digit (0–9) or a
  letter (A–Z) on the canvas and a tiny CNN (Conv2D + pooling +
  Dense) classifies it live, with top-3 probabilities and a 14×14
  preview of what the network actually sees. The digit model was
  trained on 32,570 augmented MNIST examples; the letter model
  (toggle **Letters**) on the full 124,800-image EMNIST Letters set
  and scores 87.79% raw / 87.40% canvas on its 20,800-image test
  set. The **Words** toggle is experimental: it splits the drawing
  into letters at the gaps between strokes and reads the whole word
  with the letter CNN — on 200 synthetic test words it gets 50.5%
  fully right (86.1% of letters right), because letter errors
  multiply, and touching letters break the segmentation outright.

Current paragraph after the bullets (verbatim, last sentence of the
"JS was verified with Node" paragraph — for reference only, no
change proposed here):

> The demo was also opened in a real browser: the XOR visualizer
> worked perfectly, and live tests caught real defects in the old
> MLP demo model (a hand-drawn 7 read as 3 at 99.6%, then 4 and 8
> read as 5, then 0/6 on a final test) that the CNN model replaced
> — the CNN first scored 2/5 live (4→3, 6→8, 3→8), which exposed
> the real culprit: a preprocessing bug in the page itself, where
> the 28×28 normalisation grid was filled black and the input
> formula turned the border around every digit into ink. After that
> one-line fix the live re-test passed **5/5**: 4 at 99.4%, 8 at
> 99.5%, 6 at 99.9%, 3 and 7 at 100.0%. Hand-drawn digits still
> differ from MNIST digits, so live accuracy will be below the
> 96.87–97.02% full-test figures — five digits is a small sample,
> but every previously failing shape now passes.

### 2. Project structure (README.md, "## Project structure")

Suggested additions under the existing `src/` / `benchmarks/` /
`tools/` / `demo/` listings (Track 4's additions from
`docs/letters_notes.md` §3 still apply alongside these):

- `src/wordrec.py` — word recognition: column-gap segmentation,
  per-segment normalisation (bit-identical to the letter canvas
  transform), recognition with the Track 4 letter CNN, synthetic
  word composition, word list from Tiny Shakespeare
- `benchmarks/run_words.py` — evaluates word + per-letter accuracy
  on 200 synthetic words (normal + tight spacing), writes
  `benchmarks/word_results.json` and `tools/word_check_vectors.json`
- `tools/verify_words_js.js` — JS-vs-Python check for the word demo
  (segments exact, max input |diff| 4.90e-7, max prob |diff|
  3.10e-6)
- `demo/word.js` — word segmentation + per-segment normalisation +
  recognition in plain JS (no DOM in the pure functions)

### 3. What the integration must NOT do

- Do not present 50.5% as a success: the bullet above says
  "experimental" and gives the number with the reason (letter
  errors multiply) and the touching-letters limit.
- Do not add a 'words' entry to `src/nn.py` here — Track 3 owns
  the registry; the entry stays pending until integration.
- Do not claim a live-browser word test: none was run in this
  track (parent's job).

## Files created / changed (Track 5)

Created (new, nothing overwritten):
- `src/wordrec.py` — segmentation, per-segment normalisation,
  recognition, synthetic word composition, Shakespeare word list
- `benchmarks/run_words.py` — 200-word evaluation (normal + tight
  spacing), check-vector writer
- `benchmarks/word_results.json` — every number + config
- `benchmarks/word_synth.log` — full evaluation log (gitignored,
  like the other `*.log` files)
- `demo/word.js` — JS segmentation + normalisation + recognition
  (pure functions, node-verifiable) + WORD_MODEL_INFO
- `tools/word_check_vectors.json` — 4 vectors (3 at 28-scale, 1
  canvas-scale 280-row, rebuilt from its stored 28-scale strip in
  the verifier) with Python segments, inputs and probabilities
- `tools/verify_words_js.js` — JS-vs-Python check (PASS)
- `tests/test_words.py` — 11 regression tests
- `docs/words_notes.md` — this file

Changed (small, delimited edits only):
- `demo/index.html` — Words mode button + `word.js` script tag,
  heading "Draw a digit, a letter, or a word", one sentence in the
  demo paragraph and one in the "How it works" legend
- `demo/digit.js` — mode `'word'`, `classifyWord()`, word branches
  in `promptText()` / `classify()` / `updateInfo()` / `setMode()`;
  the digit and letter paths are byte-identical in behaviour (the
  word branch returns before `canvasToInput()` is reached)

Verified untouched: `src/nn.py` (registry — Track 3 owns it),
`README.md`, all shipped model files, all Track 4 files
(`benchmarks/run_emnist_letters.py`, `data/emnist_letter_model.json`,
`demo/cnn_letter.js`, `demo/letter_weights.js`,
`tools/verify_letters_js.js`, `tests/test_emnist_letters.py`,
`docs/letters_notes.md`), and all other demo files.

## Still needs the parent

- **Live-browser test** (parent's job — not claimed here): switch
  to Words mode in the demo, draw a few words with clear gaps
  between letters (e.g. THE, HELLO, WORLD) and confirm the word
  prediction and per-letter bars work; also draw a word with
  letters touching and confirm it degrades the way the notes say
  it will (merged segments, wrong word) rather than crashing; and
  confirm Digit and Letter modes are unchanged.
- **README integration** using the exact text above (covers Track 4
  + Track 5 in one edit to the same bullet).
- **Push** to GitHub (and nothing to Hugging Face for this track).
- One real defect was found and fixed during this track (not in a
  shipped file): the first `compose_word` truncated the flat strip
  to a narrower width without repacking the rows, which corrupted
  every row after the first and made segmentation return one
  segment per word. Fixed by laying out cell offsets before
  pasting and repacking rows on trim. Also fixed: the first
  `segment_to_input` fitted the segment bounds instead of the ink
  bbox, so it disagreed with `canvas_transform` by up to 0.657 on
  a single letter; the ink-bbox fix made it bit-identical (max
  |diff| 0.00e+00 over 5 letters) — caught by the new test, not by
  the benchmark, which is why the test exists.
