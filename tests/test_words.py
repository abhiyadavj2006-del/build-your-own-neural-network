#!/usr/bin/env python3
"""Tests for Track 5 word recognition (src/wordrec.py,
benchmarks/run_words.py, demo/word.js).

Column-gap segmentation of a drawn word into letters, each read by
Track 4's letter CNN. The headline numbers are measured by
benchmarks/run_words.py on 200 synthetic words (see
benchmarks/word_results.json): normal spacing 50.0% whole-word
(100/200), 87.38% per-letter (831/951), 1 segmentation error;
tight spacing 50.0% (100/200), 86.91% (823/947), 2 errors.

This file checks, against the shipped letter weights:
1. The word list is deterministic and well-formed; synthetic words
   compose and segment back to the right letter count.
2. segment_to_input is EXACTLY the single-letter canvas transform
   (canvas_transform, jitter=False) when the segment is one 28x28
   letter -- so the letter model sees segments the way it saw
   training images.
3. A 30-word accuracy sanity subset scores well above the
   thresholds below (thresholds set well under the measured 200-word
   numbers, so a failure means a real regression).
4. The measured limit: overlapping letters (negative gaps, the way
   real handwriting touches) break column-gap segmentation -- seg
   errors jump from 0/30 to 13/30 on the same words and word
   accuracy collapses. This is the honest boundary of the approach,
   asserted as a property, not hidden.
5. The Word mode is present in the demo (button + script + wiring
   in demo/index.html and demo/digit.js), demo/word.js parses, the
   JS-vs-Python check (tools/verify_words_js.js) passes, and the
   WORD_MODEL_INFO numbers in demo/word.js match
   benchmarks/word_results.json.

Pure standard library only. Run: python3 tests/test_words.py
(or: python3 tests/run_tests.py)
"""

import json
import os
import random
import subprocess
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TOOLS = os.path.join(ROOT, "tools")
BENCH = os.path.join(ROOT, "benchmarks")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, TOOLS)
sys.path.insert(0, BENCH)

from wordrec import (  # noqa: E402
    load_letter_model, load_emnist_test, build_word_list, compose_word,
    column_ink, segment_columns, segment_to_input, recognize_word,
    LETTERS)
from run_words import LetterPools, evaluate  # noqa: E402
from run_cnn import downscale_14x14_3d  # noqa: E402
from export_digit_model_aug import _to_uint8, canvas_transform  # noqa: E402

RESULTS_JSON = os.path.join(BENCH, "word_results.json")
# Shipped demo results (routed wrapper: main letter CNN + LI/GQ
# specialists, GQ bias +0.75), measured by
# benchmarks/verify_gq_ship.py -- demo/word.js WORD_MODEL_INFO must
# match THESE, not the main-model-only word_results.json.
SHIP_RESULTS_JSON = os.path.join(BENCH, "gq_ship_results.json")
WORD_JS = os.path.join(ROOT, "demo", "word.js")
INDEX_HTML = os.path.join(ROOT, "demo", "index.html")
DIGIT_JS = os.path.join(ROOT, "demo", "digit.js")
VERIFY_JS = os.path.join(TOOLS, "verify_words_js.js")
VERIFY_PREVIEW_JS = os.path.join(TOOLS, "verify_word_preview.js")
CHECK_JSON = os.path.join(TOOLS, "word_check_vectors.json")

# Thresholds, all well below the measured numbers (see module
# docstring). A failure here means a real regression.
MIN_WORD_ACCURACY_30 = 0.25
MIN_LETTER_ACCURACY_30 = 0.70
MAX_SEG_ERROR_RATE_30 = 0.10
MIN_OVERLAP_SEG_ERRORS_30 = 5


class TestWordListAndCompose(unittest.TestCase):
    def test_word_list_deterministic(self):
        top1, freqs1 = build_word_list(top_n=500)
        top2, _ = build_word_list(top_n=500)
        self.assertEqual(top1, top2)
        self.assertEqual(len(top1), 500)
        self.assertEqual(top1[0], "THE")
        for w in top1:
            self.assertTrue(w.isalpha() and w.isupper(),
                            f"bad word in list: {w!r}")
            self.assertTrue(3 <= len(w) <= 7, f"bad length: {w!r}")
        print(f"\n  word list: 500 words from tiny_shakespeare.txt, "
              f"top 5: {' '.join(top1[:5])}")

    def test_compose_and_segment_known_words(self):
        x_test, y_test = load_emnist_test()
        pools = {}
        for im, y in zip(x_test, y_test):
            pools.setdefault(y, []).append(im)
        rng = random.Random(7)
        for w in ("HELLO", "WORLD", "THE", "AND", "QUICK"):
            images = [pools[LETTERS.index(c)].pop() for c in w]
            strip, width, true_segs = compose_word(
                images, rng, gap_lo=2, gap_hi=6)
            self.assertEqual(len(strip), 28 * width)
            self.assertEqual(len(true_segs), len(w))
            ink = column_ink(strip, width, 28)
            segs = segment_columns(ink)
            self.assertEqual(len(segs), len(w),
                             f"{w}: found {len(segs)} segments, "
                             f"expected {len(w)}: {segs} vs {true_segs}")
            # Every found segment must sit inside its true segment
            # (up to the 1 px edge the >10 threshold can shave off).
            for (a, b), (ta, tb) in zip(segs, true_segs):
                self.assertGreaterEqual(a, ta - 1)
                self.assertLessEqual(b, tb + 1)
            print(f"  {w}: {len(segs)} segments, "
                  f"true {true_segs[0]}..{true_segs[-1]}")

    def test_segment_columns_unit_cases(self):
        self.assertEqual(segment_columns([False] * 10), [])
        self.assertEqual(segment_columns(
            [False, True, True, False, False]), [(1, 2)])
        # A 1-column empty run inside a letter merges (merge_gap=1);
        # a 2-column run does not. (min_width=1 here so the 1-px
        # trailing run survives to be counted; the default min_width
        # of 2 would drop it -- that is tested below.)
        ink = [True, True, False, True, True, False, False, True]
        self.assertEqual(segment_columns(ink, merge_gap=1, min_width=1),
                         [(0, 4), (7, 7)])
        self.assertEqual(segment_columns(ink, merge_gap=2, min_width=1),
                         [(0, 7)])
        # A 1-px speck is dropped unless it is the only ink.
        self.assertEqual(segment_columns(
            [True, False, False, True, True, True], min_width=2),
            [(3, 5)])
        self.assertEqual(segment_columns([False, True, False],
                                         min_width=2), [(1, 1)])
        print("  segment_columns unit cases pass")


class TestSegmentNormalisation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x_test, _ = load_emnist_test()

    def test_segment_to_input_is_canvas_transform(self):
        # A single 28x28 letter, taken as one segment, must give
        # EXACTLY the input the letter model was trained/evaluated
        # on: canvas_transform (jitter=False) + 2x2 pool to 14x14.
        rng = random.Random(0)
        max_diff = 0.0
        for im in self.x_test[:5]:
            expected = downscale_14x14_3d(_to_uint8(
                canvas_transform(im, rng, jitter=False)))[0]
            expected = [v for row in expected for v in row]
            got = segment_to_input(im, 28, 28, 0, 27)
            self.assertIsNotNone(got)
            diff = max(abs(a - b) for a, b in zip(got, expected))
            max_diff = max(max_diff, diff)
        print(f"\n  segment_to_input vs canvas_transform: max |diff| "
              f"{max_diff:.2e} over 5 single letters")
        self.assertLess(max_diff, 1e-12,
                        "segment normalisation diverges from the "
                        "canvas transform the letter model expects")


class TestWordAccuracySanity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = load_letter_model()
        cls.x_test, cls.y_test = load_emnist_test()
        top, _ = build_word_list(top_n=500)
        rng = random.Random(2026)
        cls.words = rng.sample(top, 30)
        cls.pools = LetterPools(cls.x_test, cls.y_test, 2026)

    def test_30_word_accuracy(self):
        r = evaluate(self.net, self.words, self.pools,
                     random.Random(99), 2, 6, "normal-30")
        print(f"\n  30-word sanity (normal spacing): word "
              f"{r['word_correct']}/{r['n_words']} = "
              f"{r['word_accuracy'] * 100:.1f}%, letter "
              f"{r['letter_correct']}/{r['letter_total']} = "
              f"{r['letter_accuracy'] * 100:.1f}%, seg errors "
              f"{r['segmentation_errors']}")
        self.assertGreaterEqual(r["word_accuracy"],
                                MIN_WORD_ACCURACY_30)
        self.assertGreaterEqual(r["letter_accuracy"],
                                MIN_LETTER_ACCURACY_30)
        self.assertLessEqual(r["segmentation_error_rate"],
                             MAX_SEG_ERROR_RATE_30)
        # The same words must be recognised (not just segmented) --
        # at least one whole word correct, so the pipeline is live.
        self.assertGreater(r["word_correct"], 0)

    def test_overlapping_letters_break_segmentation(self):
        # Negative gaps = cells overlap by 2-4 px, the way real
        # handwriting touches. Column-gap segmentation must get
        # MUCH worse here than on the same words at normal spacing:
        # this is the measured limit of the approach.
        normal = evaluate(self.net, self.words, self.pools,
                          random.Random(99), 2, 6, "normal-30b")
        overlap = evaluate(self.net, self.words, self.pools,
                           random.Random(99), -4, -2, "overlap-30")
        print(f"\n  overlap limit: normal seg errors "
              f"{normal['segmentation_errors']}/30, word "
              f"{normal['word_correct']}/30; overlap seg errors "
              f"{overlap['segmentation_errors']}/30, word "
              f"{overlap['word_correct']}/30")
        self.assertGreaterEqual(overlap["segmentation_errors"],
                                MIN_OVERLAP_SEG_ERRORS_30)
        self.assertGreater(overlap["segmentation_errors"],
                           normal["segmentation_errors"])
        self.assertLess(overlap["word_correct"],
                        normal["word_correct"])


class TestWordDemo(unittest.TestCase):
    def test_word_mode_present_in_demo(self):
        with open(INDEX_HTML) as f:
            html = f.read()
        for needle in ("word-mode-btn", "word.js", "Words (A–Z)",
                       "Draw a digit, a letter, or a word"):
            self.assertIn(needle, html, f"index.html missing {needle!r}")
        with open(DIGIT_JS) as f:
            js = f.read()
        for needle in ("classifyWord", "recognizeWord",
                       "WORD_MODEL_INFO", "setMode",
                       "the word ${r.word}", "word-mode-btn",
                       "drawWordPreview", "segmentToInput"):
            self.assertIn(needle, js, f"digit.js missing {needle!r}")
        # Digit and Letter modes must still be wired (Track 4 intact).
        for needle in ("digit-mode-btn", "letter-mode-btn",
                       "cnnPredictLetter"):
            self.assertIn(needle, js, f"digit.js lost {needle!r}")
        print("\n  Word mode present in demo/index.html + demo/digit.js; "
              "Digit/Letter wiring intact")

    def test_digit_js_cache_busted(self):
        """Regression (live-browser incident, 2026-12-05): the Words
        preview fix (column mask in drawWordPreview) was pushed and
        verified live on the server, but a live re-test minutes later
        still showed the old "HHI" preview -- the browser ran a STALE
        cached copy of digit.js. The script tag must therefore carry
        a version query (?v=N, bumped on every digit.js change) so
        browsers and the Pages CDN can never serve a stale copy
        again. The preview logic itself was proven correct offline
        (400-geometry sweep + old-vs-new A/B: old FAILS [2,2], new
        PASSES [1,1] on the identical drawing)."""
        with open(INDEX_HTML) as f:
            html = f.read()
        self.assertRegex(html, r'digit\.js\?v=\d+',
                         "index.html must load digit.js with a version "
                         "query (?v=N) so live tests never run a stale "
                         "cached copy")
        out = subprocess.run(["node", "--check", WORD_JS],
                             capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr)

    def test_verify_words_js_passes(self):
        out = subprocess.run(["node", VERIFY_JS], capture_output=True,
                             text=True)
        self.assertEqual(out.returncode, 0,
                         f"tools/verify_words_js.js failed:\n{out.stdout}"
                         f"\n{out.stderr}")
        self.assertIn("RESULT: PASS", out.stdout)

    def test_word_preview_draws_segments(self):
        """Regression (live-browser bug, 2026-12-05): Words mode left
        the 14x14 preview blank white -- classifyWord cleared it and
        never drew anything, because the preview was built for one
        14x14 input and a word has several segments.
        tools/verify_word_preview.js drives the real classifyWord
        path in a fake DOM (two separated bars) and checks the
        preview got one ink tile per segment, side by side.

        Second regression (live-browser bug, 2026-12-05, same day):
        drawing "HI" previewed THREE shapes ("HHI") -- each tile
        held its own letter plus a bleed of the neighbour, because
        segmentToInput's 28x28 sampling window is wider than a tall
        narrow segment. The harness's H+I case asserts exactly 2
        bands and exactly one dark connected component per tile."""
        out = subprocess.run(["node", VERIFY_PREVIEW_JS],
                             capture_output=True, text=True)
        self.assertEqual(out.returncode, 0,
                         "tools/verify_word_preview.js failed:\n"
                         f"{out.stdout}\n{out.stderr}")
        self.assertIn("RESULT: PASS", out.stdout)
        res = json.loads(out.stdout.rsplit("RESULT:", 1)[0])
        self.assertEqual(res["segments"], 2)
        self.assertEqual(res["bands"], 2)
        self.assertGreater(res["darkCells"], 0)
        h = res["cases"]["h"]
        self.assertEqual(h["segments"], 2)
        self.assertEqual(h["bands"], 2)
        self.assertEqual(h["components"], [1, 1])
        print(f"\n  word preview: {res['segments']} segments, "
              f"{res['darkCells']} dark cells in {res['bands']} bands "
              f"(word {res['word']!r}); H+I case: {h['bands']} bands, "
              f"components {h['components']} (word {h['word']!r})")

    def test_word_model_info_matches_results(self):
        # The demo ships the routed wrapper, so WORD_MODEL_INFO must
        # match benchmarks/gq_ship_results.json (verified by
        # benchmarks/verify_gq_ship.py), not the main-model-only
        # benchmarks/word_results.json.
        with open(SHIP_RESULTS_JSON) as f:
            res = json.load(f)["words"]
        with open(WORD_JS) as f:
            js = f.read()
        n = res["normal"]
        t = res["tight"]
        for needle in (
                f"wordAccuracyNormal: {n['word_accuracy']}",
                f"wordCorrectNormal: {n['word_correct']}",
                f"wordAccuracyTight: {t['word_accuracy']}",
                f"wordCorrectTight: {t['word_correct']}",
                f"wordTotal: {n['n_words']}",
                f"letterAccuracyNormal: {round(n['letter_accuracy'], 4)}",
                f"letterCorrectNormal: {n['letter_correct']}",
                f"segmentationErrorsNormal: "
                f"{n['segmentation_errors']}",
                f"segmentationErrorsTight: "
                f"{t['segmentation_errors']}"):
            self.assertIn(needle, js,
                          f"demo/word.js WORD_MODEL_INFO missing "
                          f"{needle!r}")
        print("\n  WORD_MODEL_INFO matches benchmarks/gq_ship_results.json")

    def test_check_vectors_well_formed(self):
        with open(CHECK_JSON) as f:
            check = json.load(f)["vectors"]
        self.assertEqual(len(check), 4)
        for v in check:
            self.assertEqual(len(v["python_segments"]),
                             len(v["segment_inputs"]))
            self.assertEqual(len(v["python_segments"]),
                             len(v["segment_probs"]))
            self.assertEqual(v["python_word"],
                             "".join(v["python_letters"]))
        canvas = [v for v in check if v["height"] == 280]
        self.assertEqual(len(canvas), 1)
        self.assertFalse(canvas[0]["ink_above"])
        print("\n  check vectors: 3 at 28-scale + 1 canvas-scale "
              "(280 rows, ink dark), all well-formed")


if __name__ == "__main__":
    unittest.main(verbosity=2)
