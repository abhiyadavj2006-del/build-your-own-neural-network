#!/usr/bin/env python3
"""Evaluate Track 5 word recognition on synthetic words (experimental).

Builds words by joining EMNIST Letters TEST images (held out from the
letter model's training) with realistic spacing, segments each word
by column gaps, classifies every segment with Track 4's shipped
letter CNN, and reports WORD-level accuracy (whole word correct) and
PER-LETTER accuracy, separately for:

  * normal spacing (gap 2-6 px between letter cells) -- the case
    column-gap segmentation is built for, and
  * tight spacing (gap 0-1 px) -- the stress test: letters nearly
    touch, which is where column-gap segmentation breaks. This is the
    measured limit of the approach.

Word list: the top 500 words (length 3-7, frequency >= 3) from
data/tiny_shakespeare.txt, of which 200 are sampled with seed 2026
for the test set. No training happens here at all (the letter model
is loaded from disk, never retrained), so "do not train on the test
words" is satisfied by construction -- and the words themselves are
unseen: the letter model trained on single letters only.

Also writes tools/word_check_vectors.json: fixed synthetic words
with the Python segmentation, per-segment 14x14 inputs and letter
probabilities, for the JS-vs-Python check (tools/verify_words_js.js),
including one canvas-style 280-scale vector (ink dark on white, the
convention the demo canvas uses).

Pure Python standard library only. Run:
    python3 benchmarks/run_words.py [--words N] [--seed S]
"""

import argparse
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "benchmarks"))
sys.path.insert(0, os.path.join(ROOT, "tools"))

from wordrec import (  # noqa: E402
    load_letter_model, load_emnist_test, build_word_list, compose_word,
    recognize_word, segment_to_input, vec_to_3d, LETTERS)
from run_cnn import downscale_14x14_3d  # noqa: E402
from export_digit_model_aug import _to_uint8, canvas_transform  # noqa: E402

RESULTS_JSON = os.path.join(HERE, "word_results.json")
LOG_PATH = os.path.join(HERE, "word_synth.log")
CHECK_JSON = os.path.join(ROOT, "tools", "word_check_vectors.json")

SEED = 2026
N_WORDS = 200
WORD_TOP_N = 500


class LetterPools:
    """Per-class pools of EMNIST test images, shuffled, no reuse until
    a pool is exhausted (then it reshuffles; reuses are counted)."""

    def __init__(self, x_test, y_test, seed):
        self.all = {c: [] for c in range(26)}
        for im, y in zip(x_test, y_test):
            self.all[y].append(im)
        self.rng = random.Random(seed)
        self.pools = {}
        for c in range(26):
            pool = list(self.all[c])
            self.rng.shuffle(pool)
            self.pools[c] = pool
        self.reuses = 0

    def take(self, letter_idx):
        pool = self.pools[letter_idx]
        if not pool:
            self.reuses += len(self.all[letter_idx])
            pool = list(self.all[letter_idx])
            self.rng.shuffle(pool)
            self.pools[letter_idx] = pool
        return pool.pop()


def evaluate(net, words, pools, rng, gap_lo, gap_hi, tag, merge_gap=1):
    """Evaluate `words` at one spacing. Returns a results dict."""
    n_words = len(words)
    word_correct = 0
    letter_correct = 0
    letter_total = 0
    seg_errors = 0
    seg_error_words = []
    examples = []
    t0 = time.time()
    for w in words:
        images = []
        for ch in w:
            images.append(pools.take(LETTERS.index(ch)))
        strip, width, true_segs = compose_word(
            images, rng, gap_lo=gap_lo, gap_hi=gap_hi)
        pred, letters, segments = recognize_word(
            net, strip, width, 28, merge_gap=merge_gap)
        seg_ok = len(segments) == len(w)
        if not seg_ok:
            seg_errors += 1
            seg_error_words.append(
                {"word": w, "found_segments": len(segments),
                 "segments": segments, "true_segments": true_segs})
        else:
            for (pred_ch, _), true_ch in zip(letters, w):
                letter_total += 1
                if pred_ch == true_ch:
                    letter_correct += 1
        if pred == w:
            word_correct += 1
        if len(examples) < 12:
            examples.append({
                "true": w, "predicted": pred,
                "segments_found": len(segments),
                "letters": [f"{c}:{p:.2f}" for c, p in letters],
            })
    return {
        "tag": tag,
        "gap_lo": gap_lo,
        "gap_hi": gap_hi,
        "merge_gap": merge_gap,
        "n_words": n_words,
        "word_correct": word_correct,
        "word_accuracy": word_correct / n_words,
        "letter_correct": letter_correct,
        "letter_total": letter_total,
        "letter_accuracy": (letter_correct / letter_total
                            if letter_total else None),
        "letter_accuracy_note": ("per-letter accuracy is measured on "
                                 "correctly-segmented words only, so "
                                 "segmentation and classification "
                                 "errors are never conflated"),
        "segmentation_errors": seg_errors,
        "segmentation_error_rate": seg_errors / n_words,
        "segmentation_error_words": seg_error_words[:10],
        "examples": examples,
        "seconds": round(time.time() - t0, 1),
    }


def build_check_vectors(net, words, pools, rng):
    """Fixed synthetic words for the JS-vs-Python check.

    3 words at 28-scale (ink bright, EMNIST convention) with the
    Python segmentation, per-segment 14x14 inputs and Python letter
    probabilities; plus 1 word upscaled 10x to 280-scale and inverted
    to the canvas convention (ink dark on white, threshold 250) so
    the demo's own code path is verified too.
    """
    vectors = []
    for w in words[:3]:
        images = [pools.take(LETTERS.index(ch)) for ch in w]
        strip, width, true_segs = compose_word(
            images, rng, gap_lo=2, gap_hi=6)
        pred, letters, segments = recognize_word(
            net, strip, width, 28)
        seg_inputs = []
        seg_probs = []
        for x0, x1 in segments:
            vec = segment_to_input(strip, width, 28, x0, x1)
            seg_inputs.append([round(v, 6) for v in vec])
            probs = net.forward(vec_to_3d(vec))
            seg_probs.append([round(p, 6) for p in probs])
        vectors.append({
            "word": w,
            "width": width,
            "height": 28,
            "grid": strip,
            "ink_above": True,
            "threshold": 10,
            "merge_gap": 1,
            "min_width": 2,
            "true_segments": [list(s) for s in true_segs],
            "python_segments": [list(s) for s in segments],
            "python_word": pred,
            "python_letters": [c for c, _ in letters],
            "segment_inputs": seg_inputs,
            "segment_probs": seg_probs,
        })
    # Canvas-scale vector: upscale a word 10x (nearest neighbour) and
    # invert to ink-dark-on-white, exactly the demo canvas convention.
    # The 280-scale grid itself is NOT stored (it would be ~450k
    # numbers in JSON): the 28-scale strip + the upscale factor are
    # stored, and the JS verifier rebuilds the big grid from them with
    # the same deterministic transform (see tools/verify_words_js.js).
    # The Python segments / inputs / probs below were computed from
    # the rebuilt big grid, so a wrong rebuild fails the check.
    w = words[3]
    images = [pools.take(LETTERS.index(ch)) for ch in w]
    strip, width, true_segs = compose_word(
        images, rng, gap_lo=2, gap_hi=6)
    big_w, big_h = width * 10, 280
    big = [255] * (big_w * big_h)
    for r in range(28):
        for c in range(width):
            v = strip[r * width + c]
            if v:
                for dr in range(10):
                    base = (r * 10 + dr) * big_w + c * 10
                    for dc in range(10):
                        big[base + dc] = 255 - v
    pred, letters, segments = recognize_word(
        net, big, big_w, big_h, threshold=250, ink_above=False,
        merge_gap=8, min_width=8)
    seg_inputs = []
    seg_probs = []
    for x0, x1 in segments:
        vec = segment_to_input(big, big_w, big_h, x0, x1,
                               threshold=250, ink_above=False)
        seg_inputs.append([round(v, 6) for v in vec])
        probs = net.forward(vec_to_3d(vec))
        seg_probs.append([round(p, 6) for p in probs])
    vectors.append({
        "word": w,
        "width": big_w,
        "height": big_h,
        "strip28": strip,
        "strip28_width": width,
        "upscale": 10,
        "grid": None,
        "ink_above": False,
        "threshold": 250,
        "merge_gap": 8,
        "min_width": 8,
        "true_segments": [[a * 10, (b + 1) * 10 - 1]
                          for a, b in true_segs],
        "python_segments": [list(s) for s in segments],
        "python_word": pred,
        "python_letters": [c for c, _ in letters],
        "segment_inputs": seg_inputs,
        "segment_probs": seg_probs,
    })
    return {"vectors": vectors}


def main():
    ap = argparse.ArgumentParser(description="Track 5 word recognition "
                                             "evaluation (synthetic words)")
    ap.add_argument("--words", type=int, default=N_WORDS)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--merge-gap", type=int, default=1,
                    help="empty columns tolerated inside one letter "
                         "(28-scale); larger values merge intra-letter "
                         "splits but risk merging adjacent letters")
    args = ap.parse_args()

    print("=" * 64)
    print("Track 5 -- word recognition (experimental, synthetic words)")
    print(f"seed: {args.seed}  words: {args.words}")
    print("=" * 64)

    t0 = time.time()
    print("\n[1/5] word list (tiny_shakespeare.txt vocabulary)")
    top_words, freqs = build_word_list(top_n=WORD_TOP_N)
    rng = random.Random(args.seed)
    test_words = rng.sample(top_words, args.words)
    print(f"  top {WORD_TOP_N} words (len 3-7, freq >= 3); "
          f"test set: {args.words} sampled with seed {args.seed}")
    print(f"  test words, first 20: {' '.join(test_words[:20])}")
    print(f"  mean word length: "
          f"{sum(len(w) for w in test_words) / len(test_words):.2f}")

    print("\n[2/5] EMNIST Letters test images (held out from training)")
    x_test, y_test = load_emnist_test()
    print(f"  loaded: {len(x_test)} test images ({time.time() - t0:.1f}s)")
    pools = LetterPools(x_test, y_test, args.seed)
    print("  per-class pools: 800 images/class, shuffled, no reuse "
          f"(reuses so far: {pools.reuses})")

    print("\n[3/5] letter model (Track 4, loaded from disk, not retrained)")
    net = load_letter_model()
    print("  data/emnist_letter_model.json: 20,266 params, "
          "87.79% raw / 87.40% canvas on the 20,800-image test set")

    print("\n[4/5] evaluation -- normal spacing (gap 2-6 px)")
    rng_eval = random.Random(args.seed + 1)
    normal = evaluate(net, test_words, pools, rng_eval, 2, 6, "normal",
                      merge_gap=args.merge_gap)
    print(f"  word accuracy: {normal['word_correct']}/{normal['n_words']} "
          f"= {normal['word_accuracy'] * 100:.1f}%")
    print(f"  per-letter accuracy: {normal['letter_correct']}/"
          f"{normal['letter_total']} "
          f"= {normal['letter_accuracy'] * 100:.2f}%")
    print(f"  segmentation errors: {normal['segmentation_errors']}/"
          f"{normal['n_words']} "
          f"({normal['segmentation_error_rate'] * 100:.1f}%)")
    for ex in normal["examples"]:
        print(f"    {ex['true']:>7} -> {ex['predicted']:<7} "
              f"segs={ex['segments_found']} "
              f"[{' '.join(ex['letters'])}]")

    print("\n[4b/5] evaluation -- TIGHT spacing (gap 0-1 px, stress test)")
    tight = evaluate(net, test_words, pools, rng_eval, 0, 1, "tight",
                     merge_gap=args.merge_gap)
    print(f"  word accuracy: {tight['word_correct']}/{tight['n_words']} "
          f"= {tight['word_accuracy'] * 100:.1f}%")
    print(f"  per-letter accuracy: {tight['letter_correct']}/"
          f"{tight['letter_total']} "
          f"= {tight['letter_accuracy'] * 100:.2f}%")
    print(f"  segmentation errors: {tight['segmentation_errors']}/"
          f"{tight['n_words']} "
          f"({tight['segmentation_error_rate'] * 100:.1f}%)")
    for ex in tight["examples"]:
        print(f"    {ex['true']:>7} -> {ex['predicted']:<7} "
              f"segs={ex['segments_found']} "
              f"[{' '.join(ex['letters'])}]")

    print("\n[5/5] check vectors for the JS-vs-Python check")
    rng_cv = random.Random(args.seed + 2)
    check = build_check_vectors(net, test_words, pools, rng_cv)
    with open(CHECK_JSON, "w") as f:
        json.dump(check, f)
    print(f"  {len(check['vectors'])} vectors -> {CHECK_JSON} "
          f"({os.path.getsize(CHECK_JSON):,} bytes)")
    for v in check["vectors"]:
        print(f"    {v['word']} ({v['width']}x{v['height']}, "
              f"ink_above={v['ink_above']}): python -> "
              f"{v['python_word']} {v['python_segments']}")

    results = {
        "track": "Track 5 -- word recognition (experimental)",
        "method": ("column-gap segmentation of a drawn word into "
                   "letters; each segment normalised exactly like a "
                   "single letter (bbox fit 20x20 in 28x28, bilinear, "
                   "2x2 pool to 14x14) and classified by Track 4's "
                   "letter CNN; letters joined into a word"),
        "letter_model": {
            "file": "data/emnist_letter_model.json",
            "params": 20266,
            "raw_test_accuracy": 0.8779,
            "canvas_test_accuracy": 0.8740,
            "test_total": 20800,
            "weak_letters": {"L": 0.594, "G": 0.604, "Q": 0.772,
                             "I": 0.791},
        },
        "word_list": {
            "source": "data/tiny_shakespeare.txt vocabulary",
            "selection": ("most frequent words, length 3-7, frequency "
                          ">= 3; top 500 ranked by (-frequency, word); "
                          "test set sampled with seed "
                          f"{args.seed}"),
            "top_n": WORD_TOP_N,
            "n_test_words": args.words,
            "seed": args.seed,
            "mean_word_length": round(
                sum(len(w) for w in test_words) / len(test_words), 2),
            "test_words": test_words,
            "frequencies": freqs,
        },
        "synthetic_words": {
            "source_images": ("EMNIST Letters TEST split only "
                              "(20,800 images, 800/class) -- held out "
                              "from the letter model's training"),
            "composition": ("each letter pasted from its own 28x28 "
                            "test image, vertical jitter +/-2 px, gap "
                            "between cells sampled per boundary"),
            "normal_gap_px": [2, 6],
            "tight_gap_px": [0, 1],
            "letter_image_reuses": pools.reuses,
        },
        "normal_spacing": normal,
        "tight_spacing": tight,
        "check_vectors_file": "tools/word_check_vectors.json",
        "total_seconds": round(time.time() - t0, 1),
    }
    with open(RESULTS_JSON, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  saved results -> {RESULTS_JSON}")
    with open(LOG_PATH, "w") as f:
        f.write(json.dumps(results, indent=2))
    print(f"  saved log -> {LOG_PATH}")

    print("\n" + "=" * 64)
    print(f"RESULT  words (normal spacing, {normal['n_words']} words): "
          f"word {normal['word_accuracy'] * 100:.1f}% "
          f"({normal['word_correct']}/{normal['n_words']}), letter "
          f"{normal['letter_accuracy'] * 100:.2f}%, seg errors "
          f"{normal['segmentation_errors']}")
    print(f"RESULT  words (tight spacing, {tight['n_words']} words): "
          f"word {tight['word_accuracy'] * 100:.1f}% "
          f"({tight['word_correct']}/{tight['n_words']}), letter "
          f"{tight['letter_accuracy'] * 100:.2f}%, seg errors "
          f"{tight['segmentation_errors']}")
    print("=" * 64)
    return results


if __name__ == "__main__":
    main()
