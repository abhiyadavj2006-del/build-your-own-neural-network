#!/usr/bin/env python3
"""SHIP VERIFICATION for the GQ recalibration (2026-12-11, round 4).

Re-runs the EXACT shipped configuration -- main letter model +
LI/GQ specialists, pair-mass routing threshold 0.5, GQ log-odds
bias +0.75 -- and asserts it reproduces the pilot numbers from
benchmarks/gq_recalibration_pilot.json:

  letters raw    88.41% (18,390/20,800), G 71.4% / Q 74.0% canvas
  letters canvas 88.39% (18,386/20,800)
  words normal   51.5% (103/200), letter 87.59%
  words tight    50.5% (101/200), letter 86.91%

Also asserts the shipped model data/emnist_letter_model.json is
untouched (md5 745e72ef2398eadec001a7bb67bc70f7).

And emits the JS check vectors the demo must match:
  tools/emnist_letter_routed_check_vectors.json -- 20 raw + 20
    canvas test images with the Python ROUTED probabilities
  tools/word_routed_check_vectors.json -- the fixed word vectors
    from tools/word_check_vectors.json with the Python ROUTED
    per-segment letters/probs (the JS word path must reproduce
    these through demo/word.js + demo/cnn_letter.js).

Pure Python standard library only. Run:
    nice -n 10 python3 -u benchmarks/verify_gq_ship.py
"""

import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "tools"))

from run_emnist_letters import LETTERS, flat14_to_3d  # noqa: E402
from run_cnn import downscale_14x14_3d  # noqa: E402
from export_digit_model_aug import _to_uint8, canvas_transform  # noqa: E402
from wordrec import load_letter_model, load_emnist_test  # noqa: E402
from pilot_letters_specialists import load_specialist, spec_path  # noqa: E402
from pilot_gq_recalibration import (  # noqa: E402
    RecalWrapper, eval_from_cache_recal, eval_from_cache_plain,
    word_eval, shipped_md5, PRIMARY_THRESHOLD)

SHIPPED_MD5 = "745e72ef2398eadec001a7bb67bc70f7"
BIAS = 0.75
# Expected values from benchmarks/gq_recalibration_pilot.json (b=0.75).
EXPECT = {
    "raw": 0.8841346153846154,
    "canvas": 0.8839423076923076,
    "g_canvas": 0.71375,
    "q_canvas": 0.74,
    "words_normal": 103,
    "words_tight": 101,
}
G_IDX, Q_IDX = 6, 16


def main():
    print("=" * 64)
    print("GQ ship verification -- bias +0.75, pair-mass th=0.5")
    print("=" * 64)
    t_start = time.time()

    # -- models ------------------------------------------------------------
    print("\n[1/5] models (shipped main + specialists)")
    main_net = load_letter_model()
    specialists = {}
    for tag in ("LI", "GQ"):
        net, data = load_specialist(spec_path(tag))
        specialists[tag] = net
        print(f"  specialist {tag}: {data['epochs_done']} epochs")
    md5_before = shipped_md5()
    print(f"  shipped model md5: {md5_before}")
    assert md5_before == SHIPPED_MD5, "shipped model changed -- stop!"

    # -- test data + forward-pass cache ------------------------------------
    print("\n[2/5] EMNIST test set (20,800, raw + canvas)")
    x_test, y_test = load_emnist_test()
    Xte_raw = [downscale_14x14_3d(x_test[i]) for i in range(len(x_test))]
    rng_e = random.Random(0)
    Xte_can = [downscale_14x14_3d(_to_uint8(
        canvas_transform(x_test[i], rng_e, jitter=False)))
        for i in range(len(x_test))]
    yte = list(y_test)
    print(f"  loaded {len(yte)} test images")

    print("\n[3/5] forward passes (main + both specialists), cached")
    t0 = time.time()
    cache = {}
    for tag, Xs in (("raw", Xte_raw), ("canvas", Xte_can)):
        mp, sli, sgq = [], [], []
        for x in Xs:
            mp.append(list(main_net.forward(x)))
            sli.append(list(specialists["LI"].forward(x)))
            sgq.append(list(specialists["GQ"].forward(x)))
        cache[tag] = (mp, sli, sgq)
        print(f"  {tag}: {len(mp)} images cached "
              f"({time.time() - t0:.0f}s)", flush=True)

    # -- letters eval: routed, bias +0.75 -----------------------------------
    print("\n[4/5] letters eval (routed, bias +0.75)")
    results = {}
    for tag in ("raw", "canvas"):
        mp, sli, sgq = cache[tag]
        r = eval_from_cache_recal(mp, sli, sgq, yte,
                                  PRIMARY_THRESHOLD, bias=BIAS)
        results[tag] = r
        pca = r["per_class"]
        print(f"  {tag}: {r['accuracy'] * 100:.2f}% "
              f"({r['correct']}/{r['total']}) | G "
              f"{pca[G_IDX] * 100:.1f}% Q {pca[Q_IDX] * 100:.1f}% "
              f"L {pca[11] * 100:.1f}% I {pca[8] * 100:.1f}%")
    # main-only sanity: cache must still reproduce the shipped baseline
    base = {}
    for tag in ("raw", "canvas"):
        mp, sli, sgq = cache[tag]
        base[tag] = eval_from_cache_plain(mp, sli, sgq, yte, None)
        print(f"  {tag} main-only (sanity): "
              f"{base[tag]['accuracy'] * 100:.2f}% "
              f"(expect 88.45% raw / 88.11% canvas)")
    assert abs(base["raw"]["accuracy"] - 0.8845) < 0.001
    assert abs(base["canvas"]["accuracy"] - 0.8811) < 0.001
    assert abs(results["raw"]["accuracy"] - EXPECT["raw"]) < 0.0005, \
        f"raw mismatch: {results['raw']['accuracy']} vs {EXPECT['raw']}"
    assert abs(results["canvas"]["accuracy"] - EXPECT["canvas"]) < 0.0005
    assert abs(results["canvas"]["per_class"][G_IDX]
               - EXPECT["g_canvas"]) < 0.0005
    assert abs(results["canvas"]["per_class"][Q_IDX]
               - EXPECT["q_canvas"]) < 0.0005
    print("  LETTERS: pilot numbers reproduced")

    # -- words eval ----------------------------------------------------------
    print("\n[5/5] word eval (same 200 words, seed 2026)")
    wrapper = RecalWrapper(main_net, specialists,
                           PRIMARY_THRESHOLD, bias=BIAS)
    w = word_eval(wrapper, x_test, y_test)
    print(f"  normal: {w['normal']['word_correct']}/200 = "
          f"{w['normal']['word_accuracy'] * 100:.1f}% "
          f"(letter {w['normal']['letter_accuracy'] * 100:.2f}%)")
    print(f"  tight:  {w['tight']['word_correct']}/200 = "
          f"{w['tight']['word_accuracy'] * 100:.1f}% "
          f"(letter {w['tight']['letter_accuracy'] * 100:.2f}%)")
    assert w["normal"]["word_correct"] == EXPECT["words_normal"]
    assert w["tight"]["word_correct"] == EXPECT["words_tight"]
    print("  WORDS: pilot numbers reproduced")

    md5_after = shipped_md5()
    assert md5_after == md5_before, "shipped model changed!"
    print(f"\n  shipped model md5 unchanged: {md5_after}")

    # -- JS check vectors ----------------------------------------------------
    print("\n[check vectors] routed letter vectors (20 raw + 20 canvas)")
    from pilot_gq_recalibration import route_probs_recal
    rng_v = random.Random(7)
    idx = rng_v.sample(range(len(yte)), 20)
    vecs = []
    for tag, Xs in (("raw", Xte_raw), ("canvas", Xte_can)):
        mp, sli, sgq = cache[tag]
        for i in idx:
            p = route_probs_recal(mp[i], sli[i], sgq[i],
                                  PRIMARY_THRESHOLD, bias=BIAS)
            # Xs[i] is [1][14][14] (downscale_14x14_3d); flatten the
            # single channel row-major, exactly like the JS input.
            flat = [v for row in Xs[i][0] for v in row]
            vecs.append({
                "label": yte[i], "letter": LETTERS[yte[i]],
                "transform": tag, "input": flat,
                "python_pred": max(range(26), key=lambda k: p[k]),
                "python_probs": p,
            })
    out = os.path.join(ROOT, "tools",
                       "emnist_letter_routed_check_vectors.json")
    with open(out, "w") as f:
        json.dump({"vectors": vecs,
                   "bias": BIAS, "threshold": PRIMARY_THRESHOLD}, f)
    print(f"  wrote {len(vecs)} vectors -> {out}")

    print("\n[check vectors] routed word vectors "
          "(from tools/word_check_vectors.json)")
    wv = json.load(open(os.path.join(
        ROOT, "tools", "word_check_vectors.json")))
    routed_words = []
    for v in wv["vectors"]:
        letters, probs = [], []
        for inp in v["segment_inputs"]:
            # segment_inputs are flat 196-vectors; rebuild [1][14][14]
            x3 = flat14_to_3d(inp)
            p_main = list(main_net.forward(x3))
            s_li = list(specialists["LI"].forward(x3))
            s_gq = list(specialists["GQ"].forward(x3))
            p = route_probs_recal(p_main, s_li, s_gq,
                                  PRIMARY_THRESHOLD, bias=BIAS)
            pred = max(range(26), key=lambda k: p[k])
            letters.append(LETTERS[pred])
            probs.append(p)
        routed_words.append({
            "word": v["word"],
            "segment_inputs": v["segment_inputs"],
            "python_routed_letters": letters,
            "python_routed_probs": probs,
            "python_routed_word": "".join(letters),
        })
    out2 = os.path.join(ROOT, "tools", "word_routed_check_vectors.json")
    with open(out2, "w") as f:
        json.dump({"vectors": routed_words,
                   "bias": BIAS, "threshold": PRIMARY_THRESHOLD}, f)
    print(f"  wrote {len(routed_words)} vectors -> {out2}")
    for rw in routed_words:
        print(f"    {rw['word']:>8} -> routed {rw['python_routed_word']}")

    ship = {
        "ship": "GQ recalibration, bias +0.75, pair-mass th=0.5",
        "letters": {
            tag: {"accuracy": results[tag]["accuracy"],
                  "correct": results[tag]["correct"],
                  "total": results[tag]["total"],
                  "per_class_canvas": results[tag]["per_class"]}
            for tag in ("raw", "canvas")},
        "words": w,
        "shipped_model_md5_before": md5_before,
        "shipped_model_md5_after": md5_after,
        "check_vectors": [out, out2],
        "total_seconds": round(time.time() - t_start, 1),
    }
    out3 = os.path.join(HERE, "gq_ship_results.json")
    with open(out3, "w") as f:
        json.dump(ship, f, indent=2)
    print(f"\n  saved results -> {out3}")

    print("\n" + "=" * 64)
    print(f"RESULT  letters raw {results['raw']['accuracy'] * 100:.2f}% "
          f"canvas {results['canvas']['accuracy'] * 100:.2f}% "
          f"(ship 88.45% / 88.11%)")
    print(f"RESULT  G {results['canvas']['per_class'][G_IDX] * 100:.1f}% "
          f"Q {results['canvas']['per_class'][Q_IDX] * 100:.1f}% "
          f"(ship 67.2% / 73.4%)")
    print(f"RESULT  words normal {w['normal']['word_correct']}/200 "
          f"tight {w['tight']['word_correct']}/200 (ship 100/100)")
    print("RESULT  shipped model md5 unchanged -- SHIP VERIFIED")
    print("=" * 64)
    return ship


if __name__ == "__main__":
    main()
