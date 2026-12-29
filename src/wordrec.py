#!/usr/bin/env python3
"""Word recognition (Track 5, experimental): segment a drawn word into
letters and read each one with the Track 4 letter CNN.

Boss: "Iske baad group of letter aur group of words bhi try karna"
(after letters, try groups of letters / words). This track tries the
honest, simple path first and measures it:

    drawn word -> column-gap segmentation -> one 14x14 letter input
    per segment (same bbox-fit + bilinear resample the letter model
    was trained on) -> Track 4 LetterCNN per segment -> join letters.

No new model is trained here: the letter recognizer is Track 4's
`data/emnist_letter_model.json` (tiny CNN, 20,266 params, 88.45% raw
/ 88.11% canvas on the full EMNIST Letters test set, 5 epochs). Word
accuracy is therefore bounded by per-letter accuracy: for a 5-letter
word at 88.1% per letter, independent errors give ~0.881**5 = 53%
whole-word accuracy even with PERFECT segmentation. That 53% is a
theoretical bound, not a measurement: the measured whole-word
accuracy is 50.0% (100/200 synthetic words; see
benchmarks/word_results.json). The weak letters (canvas accuracy:
L 67.4%, G 67.2%, Q 73.4%, I 77.0%) drag words containing them down
further.
That bound is the honest headline of this track, not a failure of the
segmenter -- the evaluation below separates segmentation errors from
classification errors so the two are never conflated.

Segmentation
------------
`segment_columns` works on a column ink profile: a column is ink if
any pixel in it is ink. Ink runs separated by an empty run of
`merge_gap` columns or fewer are merged (one stray empty column
inside a letter must not split it); runs narrower than `min_width`
are dropped (pen-lift specks). The function is scale-free: the same
code runs on a 28-row synthetic word strip and on the 280x280 demo
canvas -- only `merge_gap` / `min_width` / the ink threshold change,
and the demo passes canvas-scale values. demo/word.js implements the
identical algorithm; tools/word_check_vectors.json + tools/
verify_words_js.js check the two agree exactly on fixed inputs.

Per-segment normalisation
--------------------------
`segment_to_input` generalises tools/export_digit_model_aug.py's
`canvas_transform(..., jitter=False)` to a source grid of any width:
find the segment's ink bbox (columns x0..x1, all rows), fit it into a
20x20 box centred in a 28x28 grid with the SAME bilinear resample
(the same `_bilinear` math, same operation order), then 2x2 mean-pool
to 14x14 and divide by 255 -- exactly what the letter model expects.
For a single 28x28 letter image this is bit-identical to
`canvas_transform` (asserted in tests/test_words.py), so the letter
model sees segments the way it saw training images.

Synthetic words
---------------
Real handwritten words do not exist as a dataset here, so words are
built by joining EMNIST Letters TEST images (never trained on: the
letter model trained on the train split only) with realistic spacing
-- see `compose_word` and `build_word_list` (words from
data/tiny_shakespeare.txt vocabulary, documented in
benchmarks/run_words.py). A tight-spacing variant (gap 0-1 px) is the
stress test that measures where column-gap segmentation breaks: that
is the measured limit of this approach, reported honestly in
benchmarks/word_results.json and docs/words_notes.md.

Pure Python standard library only. Run the evaluation with:
    python3 benchmarks/run_words.py
"""

import json
import math
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "benchmarks"))
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, HERE)

# The letter CNN and its helpers live outside src/ (benchmarks/ +
# tools/), so copying src/ alone used to make even `import wordrec`
# fail. Guard those imports: the module always imports, and only the
# functions that actually need the missing pieces raise (see
# _require_deps). With the full repo present nothing changes.
try:
    from run_emnist_letters import (  # noqa: E402
        LetterCNN, N_CLASSES, LETTERS, _read_idx_images,
        _read_idx_labels, transpose28, EMNIST_DIR, EMNIST_FILES)
    from run_cnn import downscale_14x14_3d  # noqa: E402
    from export_digit_model_aug import _to_uint8  # noqa: E402
    _DEPS_ERROR = None
except ImportError as _exc:  # benchmarks/ or tools/ not copied along
    LetterCNN = N_CLASSES = LETTERS = None
    _read_idx_images = _read_idx_labels = transpose28 = None
    EMNIST_DIR = EMNIST_FILES = None
    downscale_14x14_3d = _to_uint8 = None
    _DEPS_ERROR = _exc


def _require_deps():
    """Raise a clear error if benchmarks/ + tools/ were not copied."""
    if _DEPS_ERROR is not None:
        raise ImportError(
            "word recognition needs the full repo: src/wordrec.py "
            "imports the letter CNN from benchmarks/run_emnist_letters.py, "
            "benchmarks/run_cnn.py and tools/export_digit_model_aug.py, "
            "which are missing here (src/ alone is not enough for the "
            "word feature). Original error: %s" % (_DEPS_ERROR,)
        ) from _DEPS_ERROR

MODEL_JSON = os.path.join(ROOT, "data", "emnist_letter_model.json")
SHAKESPEARE = os.path.join(ROOT, "data", "tiny_shakespeare.txt")

LETTER_MODEL = None  # lazy-loaded LetterCNN (see load_letter_model)


def load_letter_model():
    """Load Track 4's shipped letter weights into a fresh LetterCNN."""
    global LETTER_MODEL
    if LETTER_MODEL is not None:
        return LETTER_MODEL
    _require_deps()
    with open(MODEL_JSON, encoding="utf-8") as f:
        m = json.load(f)
    net = LetterCNN(conv_filters=m["conv_filters"],
                    hidden=m["hidden"], seed=m["seed"])
    layers = m["layers"]
    net.conv.W = layers["conv"]["W"]
    net.conv.b = list(layers["conv"]["b"])
    net.dense1.W = [row[:] for row in layers["dense1"]["W"]]
    net.dense1.b = list(layers["dense1"]["b"])
    net.dense2.W = [row[:] for row in layers["dense2"]["W"]]
    net.dense2.b = list(layers["dense2"]["b"])
    LETTER_MODEL = net
    return net


def load_emnist_test():
    """-> (x_test, y_test): upright 28x28 TEST images only, labels 0-25.

    Same parsing/transpose as benchmarks/run_emnist_letters.py's
    load_emnist, but the train split is not loaded (the word benchmark
    only ever evaluates on held-out test letters).
    """
    _require_deps()
    n_te, x_te = _read_idx_images(os.path.join(
        EMNIST_DIR, EMNIST_FILES[2]))
    _, y_te_raw = _read_idx_labels(os.path.join(
        EMNIST_DIR, EMNIST_FILES[3]))
    assert n_te == 20800, f"unexpected EMNIST test size: {n_te}"
    x_test = [list(transpose28(row)) for row in x_te]
    y_test = [v - 1 for v in y_te_raw]
    return x_test, y_test


# ---------------------------------------------------------------------------
# Word list: common English words from the Shakespeare vocabulary
# ---------------------------------------------------------------------------

def build_word_list(path=SHAKESPEARE, min_len=3, max_len=7,
                    min_freq=3, top_n=500):
    """Most frequent words of length min_len..max_len in the text.

    Source: data/tiny_shakespeare.txt (the same corpus the GPT demo
    trains on). Words are lowercased, alphabetic only, counted, and
    ranked by (-frequency, word) so the list is deterministic. Returns
    the top `top_n` words in UPPERCASE. No word here was used to train
    anything -- the letter model trained on single EMNIST letters only,
    so every test word below is unseen as a word.
    """
    with open(path, encoding="utf-8") as f:
        text = f.read().lower()
    counts = {}
    for w in re.findall(r"[a-z]+", text):
        if min_len <= len(w) <= max_len:
            counts[w] = counts.get(w, 0) + 1
    ranked = sorted(
        ((w, c) for w, c in counts.items() if c >= min_freq),
        key=lambda wc: (-wc[1], wc[0]))
    return [w.upper() for w, _ in ranked[:top_n]], \
        {w.upper(): c for w, c in ranked[:top_n]}


# ---------------------------------------------------------------------------
# Synthetic word composition (28-row strips from EMNIST test images)
# ---------------------------------------------------------------------------

def compose_word(images, rng, gap_lo=2, gap_hi=6, vjitter=2):
    """Join upright 28x28 letter images into one word strip.

    images: list of flat 784-byte rows (one per letter, in order).
    Each letter is pasted at the next free x offset with a gap sampled
    uniformly from [gap_lo, gap_hi] px between cells and a vertical
    shift sampled uniformly from [-vjitter, vjitter] px (clipped to the
    strip). Returns (strip, width, true_segments) where strip is a flat
    list of 28*width pixel values (ink bright, 0-255) and
    true_segments is the list of (x0, x1) inclusive ink-column ranges
    per letter, measured from the pasted pixels -- the ground truth
    `segment_columns` is scored against.
    """
    n = len(images)
    if n == 0:
        raise ValueError("compose_word: images is empty")
    if any(len(im) != 784 for im in images):
        raise ValueError(
            "compose_word: every image must be a flat 784-value "
            "28x28 letter")
    # Lay out the cells first: offsets depend only on the sampled gaps,
    # so the final strip width is known before any pixel is pasted
    # (the row stride must be the final width from the start).
    offsets = []
    x = 0
    for _ in range(n):
        offsets.append(x)
        x += 28 + rng.randint(gap_lo, gap_hi)
    width = offsets[-1] + 28
    strip = [0] * (28 * width)
    true_segments = []
    for k, im in enumerate(images):
        x = offsets[k]
        dy = rng.randint(-vjitter, vjitter) if vjitter else 0
        min_c, max_c = 28, -1
        for r in range(28):
            src_r = r - dy
            if not (0 <= src_r < 28):
                continue
            base = r * width + x
            sbase = src_r * 28
            for c in range(28):
                v = im[sbase + c]
                if v:
                    strip[base + c] = v
                    # True segment edges use the same >10 ink threshold
                    # the segmenter uses, so a faint edge pixel the
                    # segmenter cannot see does not count as truth.
                    if v > 10:
                        if c < min_c:
                            min_c = c
                        if c > max_c:
                            max_c = c
        true_segments.append((x + min_c, x + max_c))
    # Trim trailing all-zero columns past the last letter's ink. The
    # strip was built with the full cell width as its row stride, so
    # trimming means repacking every row (a flat slice would corrupt
    # the rows after the first).
    old_width = width
    width = true_segments[-1][1] + 1
    if width != old_width:
        trimmed = [0] * (28 * width)
        for r in range(28):
            src = r * old_width
            dst = r * width
            trimmed[dst:dst + width] = strip[src:src + width]
        strip = trimmed
    return strip, width, true_segments


# ---------------------------------------------------------------------------
# Segmentation (scale-free; demo/word.js mirrors this exactly)
# ---------------------------------------------------------------------------

def column_ink(grid, width, height, threshold=10, ink_above=True):
    """-> list of bool, one per column: True if any pixel in it is ink.

    ink_above=True: ink is a bright pixel (value > threshold), the
    EMNIST convention. ink_above=False: ink is a dark pixel (value <
    threshold), the demo-canvas convention (black pen on white board).
    """
    if width < 0 or height < 0 or len(grid) != width * height:
        raise ValueError(
            f"column_ink: grid has {len(grid)} values but "
            f"width*height is {width}x{height}")
    ink = [False] * width
    for c in range(width):
        if ink_above:
            ink[c] = any(grid[r * width + c] > threshold
                         for r in range(height))
        else:
            ink[c] = any(grid[r * width + c] < threshold
                         for r in range(height))
    return ink


def segment_columns(ink, merge_gap=1, min_width=2):
    """Split a column ink profile into letter segments.

    ink: list of bool per column. Returns [(x0, x1), ...] inclusive
    column ranges, left to right. Runs of ink separated by an empty
    run of `merge_gap` columns or fewer are merged (one stray empty
    column inside a letter must not split it); runs narrower than
    `min_width` are dropped unless that would leave nothing.
    Deterministic and exact -- demo/word.js implements the same steps
    in the same order.
    """
    if merge_gap < 0 or min_width < 1:
        raise ValueError(
            f"segment_columns: merge_gap must be >= 0 and "
            f"min_width >= 1, got merge_gap={merge_gap} "
            f"min_width={min_width}")
    runs = []
    c = 0
    n = len(ink)
    while c < n:
        if not ink[c]:
            c += 1
            continue
        start = c
        while c < n and ink[c]:
            c += 1
        runs.append([start, c - 1])
    if not runs:
        return []
    merged = [runs[0]]
    for start, end in runs[1:]:
        if start - merged[-1][1] - 1 <= merge_gap:
            merged[-1][1] = end
        else:
            merged.append([start, end])
    kept = [r for r in merged if r[1] - r[0] + 1 >= min_width]
    if not kept:
        # Never return nothing when there is ink: keep the widest run.
        kept = [max(merged, key=lambda r: r[1] - r[0])]
    return [(a, b) for a, b in kept]


# ---------------------------------------------------------------------------
# Per-segment normalisation (generalised canvas_transform, jitter=False)
# ---------------------------------------------------------------------------

def _bilinear_grid(g, width, height, sx, sy):
    """Bilinear sample of flat grid g (0 outside), same math/order as
    tools/export_digit_model_aug.py's _bilinear (generalised 28 -> W,H).
    """
    x0 = int(math.floor(sx))
    y0 = int(math.floor(sy))
    fx, fy = sx - x0, sy - y0
    v = 0.0
    for yy, wy in ((y0, 1.0 - fy), (y0 + 1, fy)):
        if 0 <= yy < height:
            row = yy * width
            for xx, wx in ((x0, 1.0 - fx), (x0 + 1, fx)):
                if 0 <= xx < width:
                    v += wy * wx * g[row + xx]
    return v


def segment_to_input(grid, width, height, x0, x1,
                     threshold=10, ink_above=True, dx=0, dy=0):
    """Segment columns [x0, x1] -> flat 196-vector the letter CNN eats.

    Finds the segment's ink bbox, fits it into a 20x20 box centred in
    a 28x28 grid with the same bilinear resample as canvas_transform
    (jitter=False), then 2x2 mean-pools to 14x14 and divides by 255.
    For a single 28x28 letter image this equals
    downscale_14x14_3d(_to_uint8(canvas_transform(img, rng,
    jitter=False))) exactly (asserted in tests/test_words.py).
    Returns None when the segment has no ink. dx/dy shift the
    sampling centre by that many pixels in the normalised 28x28
    frame (the 5-view TTA views); 0 is the centre view, identical
    to before. Mirrors demo/word.js segmentToInput.
    """
    if len(grid) != width * height:
        raise ValueError(
            f"segment_to_input: grid has {len(grid)} values but "
            f"width*height is {width}x{height}")
    if not 0 <= x0 <= x1 < width:
        raise ValueError(
            f"segment_to_input: segment [{x0}, {x1}] is outside "
            f"the grid width {width}")
    # Ink-bright float grid (canvas ink is dark, so invert it).
    if ink_above:
        g = [float(v) for v in grid]
    else:
        g = [255.0 - float(v) for v in grid]
    # Ink bbox WITHIN the segment columns (not the segment bounds:
    # a caller may pass a wider range, e.g. the whole 28x28 image --
    # and the fit must follow the ink, exactly as canvas_transform
    # does. For segments from segment_columns the first/last columns
    # are ink by construction, so this changes nothing there.)
    min_x, max_x = x1 + 1, -1
    min_y, max_y = height, -1
    for r in range(height):
        base = r * width
        for c in range(x0, x1 + 1):
            if (g[base + c] > threshold if ink_above
                    else grid[base + c] < threshold):
                if c < min_x:
                    min_x = c
                if c > max_x:
                    max_x = c
                if r < min_y:
                    min_y = r
                if r > max_y:
                    max_y = r
    if max_y < 0:
        return None
    scale = 20.0 / max(max_x - min_x + 1, max_y - min_y + 1)
    bcx = (min_x + max_x) / 2.0 + dx / scale
    bcy = (min_y + max_y) / 2.0 + dy / scale
    out = [0.0] * 784
    for y in range(28):
        for x in range(28):
            out[y * 28 + x] = _bilinear_grid(
                g, width, height,
                bcx + (x - 13.5) / scale, bcy + (y - 13.5) / scale)
    _require_deps()
    flat3d = downscale_14x14_3d(_to_uint8(out))
    return [v for row in flat3d[0] for v in row]


# ---------------------------------------------------------------------------
# Recognition
# ---------------------------------------------------------------------------

def recognize_word(net, grid, width, height, threshold=10,
                   ink_above=True, merge_gap=1, min_width=2,
                   tta=True):
    """-> (word, letters, segments).

    word: the joined prediction ("" when nothing is found). letters: a
    list of (letter, confidence) per segment, in order. segments: the
    [(x0, x1), ...] column ranges the prediction came from.

    tta=True (default, shipped 2026-12-29) averages each segment's
    probs over 5 views -- centre + 1px shifts in the four directions
    in the normalised 28x28 frame -- exactly like demo/word.js
    recognizeWord. Measured paired on synthetic words with the
    routed demo wrapper: 60.67% vs 57.33% centre-only and 60.33% vs
    57.17% on a fresh-seed sample (benchmarks/pilot_grind_2026-12-28.md
    Pilot 4 + confirmation). This Python path reads with the plain
    letter net (no LI/GQ routed wrapper), so its absolute number
    differs; the TTA mechanism is the same. tta=False gives the old
    centre-only path.
    """
    ink = column_ink(grid, width, height, threshold, ink_above)
    segments = segment_columns(ink, merge_gap=merge_gap,
                               min_width=min_width)
    views = ([(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]
             if tta else [(0, 0)])
    letters = []
    for x0, x1 in segments:
        avg = None
        for dx, dy in views:
            vec = segment_to_input(grid, width, height, x0, x1,
                                   threshold, ink_above, dx, dy)
            if vec is None:
                avg = None
                break
            probs = net.forward(vec_to_3d(vec))
            if avg is None:
                avg = list(probs)
            else:
                for i in range(N_CLASSES):
                    avg[i] += probs[i]
        if avg is None:
            continue
        best = max(range(N_CLASSES), key=lambda i: avg[i])
        letters.append((LETTERS[best], avg[best] / len(views)))
    return "".join(l for l, _ in letters), letters, segments


def vec_to_3d(vec196):
    """Flat 196-vector -> [1][14][14], the LetterCNN input shape."""
    if len(vec196) != 196:
        raise ValueError(
            f"vec_to_3d: expected 196 values, got {len(vec196)}")
    return [[list(vec196[r * 14:(r + 1) * 14]) for r in range(14)]]


if __name__ == "__main__":
    import sys as _sys

    _note = ("This is a library module: import it from your own code "
             "instead of running it directly. Running it directly only "
             "prints this help and does no training or file writing.")
    if _sys.argv[1:] and _sys.argv[1:] not in (["-h"], ["--help"]):
        print((__doc__ or "").strip(), file=_sys.stderr)
        print("\n" + _note, file=_sys.stderr)
        raise SystemExit(2)
    print((__doc__ or "").strip())
    print("\n" + _note)
