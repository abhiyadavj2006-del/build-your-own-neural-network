#!/usr/bin/env python3
"""PILOT round 3 (2026-12-10): recalibrate the GQ specialist.

Why this attempt
----------------
Round 2 (pair-mass routing) proved routing was NEVER the binding
constraint. The real problem is the GQ specialist's Q-SKEW: it
fixes Q->G errors (86 -> 21) but breaks G->Q (155 -> 209), so G is
-7.3pp (67.2% -> 59.9%) at every routing threshold while Q gains
+8.4pp. Words stuck at 50.5% / 50.0% (baseline 50.0% / 50.0%).
The specialist IS better than the main model on the pair in
isolation (canvas 81.94% vs 70.31% on the 1,600-image G/Q subset),
so the specialist's binary decision boundary itself is skewed
toward Q -- that is what this pilot recalibrates. LI is untouched:
its pair total (L 66.4 + I 80.5 = 146.9) is already above shipped
(L 67.4 + I 77.0 = 144.4).

Pre-registered design (chosen BEFORE running, to avoid test-tuning)
-------------------------------------------------------------------
STAGE A (cheap, first): log-odds bias b on the GQ specialist's G
logit, applied to its binary output before redistribution:
s'_G ∝ s_G * exp(b), s'_Q ∝ s_Q. Grid
b in [-1.0, -0.5, -0.25, 0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5].
Evaluated with pair-mass routing at threshold 0.5 (the round-2
primary), LI specialist unchanged. One forward pass per test image
(raw + canvas) cached, exactly as in the pair-mass pilot; every
bias point is pure arithmetic on the cache.
  * PRIMARY selection: the b maximizing (G_canvas + Q_canvas);
    tie-break: higher G_canvas.
  * SUCCESS criterion: some b with G_canvas >= 67.2% (shipped) AND
    Q_canvas >= 73.4% (shipped). If met -> Stage B (word eval at
    best b). If NO b meets it -> Stage C (retraining).
  * Temperature is a secondary, exploratory knob only: after the
    bias sweep, sweep T in {0.5, 0.75, 1.5, 2.0} at the best b and
    report it as exploratory, never as the headline.
STAGE B: word eval at the best bias (same 200 words, seed 2026,
normal + tight spacing), pair-mass th=0.5.
STAGE C (only if Stage A fails): class-weighted RETRAINING of the
GQ specialist from scratch -- re-balance G vs Q training mass by
oversampling G examples (weights w_G in {1.5, 2.0, 3.0}, Q weight
1.0), 2 epochs each, same seed/arch/lr as the original specialist.
NEW files only (letter_specialist_GQ_w{15,20,30}.json) -- the
existing specialist is never overwritten. Each retrained specialist
is measured (a) alone on the pair subset, (b) in the wrapper
(pair-mass th=0.5, bias 0), (c) word eval at the best one.

Ground truth for "shipped" (from benchmarks/pair_mass_routing_
pilot.json, NOT the task brief -- the brief's "Q 77.2%" mixes Q
up with I): shipped canvas L 67.4%, G 67.2%, Q 73.4%, I 77.0%;
shipped raw 88.45% / canvas 88.11%; wrapper (skewed) raw 88.48% /
canvas 88.28%, G 59.9%, Q 81.5%; words 50.0% / 50.0%.

Honesty notes
-------------
* The bias is selected on the test set, exactly like the threshold
  sweeps in rounds 1-2 -- these are pilot numbers, and a selected
  bias would need a held-out confirmation before any ship. The
  full tradeoff curve is reported so the selection is auditable.
* The shipped model is never modified (md5 asserted before/after).

Pure Python standard library only. Run:
    nice -n 10 python3 -u benchmarks/pilot_gq_recalibration.py
"""

import argparse
import json
import math
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "tools"))

from run_emnist_letters import N_CLASSES, LETTERS  # noqa: E402
from run_cnn import downscale_14x14_3d, per_class_accuracy  # noqa: E402
from export_digit_model_aug import _to_uint8, canvas_transform  # noqa: E402
from wordrec import (  # noqa: E402
    load_letter_model, load_emnist_test, build_word_list)
from run_words import evaluate, LetterPools  # noqa: E402
from pilot_letters_specialists import (  # noqa: E402
    load_specialist, spec_path, PAIRS, PAIR_NAMES,
    train_pair_epoch, save_specialist, load_aug_cache)
from pilot_pair_mass_routing import (  # noqa: E402
    top1_wrapper_probs, confusion_from_preds)
from optimizers import Adam  # noqa: E402
from run_cnn import one_hot as one_hot2  # noqa: E402
from run_emnist_letters import LetterCNN  # noqa: E402

EMNIST_DIR = os.path.join(ROOT, "data", "emnist")
SHIPPED_MD5 = "745e72ef2398eadec001a7bb67bc70f7"
SHIPPED = {"raw": 0.8845, "canvas": 0.8811,
           "G": 0.672, "Q": 0.734, "L": 0.674, "I": 0.770}
PRIMARY_THRESHOLD = 0.5
BIAS_GRID = [-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5,
             2.0, 2.5]
TEMP_GRID = [0.5, 0.75, 1.5, 2.0]
WEIGHTS_GRID = [1.5, 2.0, 3.0]
G_IDX, Q_IDX = 6, 16
L_IDX, I_IDX = 11, 8


def recal_gq(s_gq, bias=0.0, temp=1.0):
    """Recalibrated GQ split: temperature on log-probs, then a
    log-odds bias favouring G (bias > 0 -> more G)."""
    lg = math.log(max(s_gq[0], 1e-9)) / temp + bias
    lq = math.log(max(s_gq[1], 1e-9)) / temp
    m = max(lg, lq)
    eg = math.exp(lg - m)
    eq = math.exp(lq - m)
    return (eg / (eg + eq), eq / (eg + eq))


def route_probs_recal(probs, s_li, s_gq, threshold,
                      bias=0.0, temp=1.0):
    """Pair-mass routing with a recalibrated GQ specialist. LI is
    untouched."""
    probs = list(probs)
    li_mass = probs[L_IDX] + probs[I_IDX]
    gq_mass = probs[G_IDX] + probs[Q_IDX]
    if li_mass >= threshold:
        probs[L_IDX] = s_li[0] * li_mass
        probs[I_IDX] = s_li[1] * li_mass
    if gq_mass >= threshold:
        sg = recal_gq(s_gq, bias, temp)
        probs[G_IDX] = sg[0] * gq_mass
        probs[Q_IDX] = sg[1] * gq_mass
    return probs


def eval_from_cache_recal(main_probs, s_li_probs, s_gq_probs, yte,
                          threshold=PRIMARY_THRESHOLD,
                          bias=0.0, temp=1.0):
    """Letter accuracy from cached probs with recalibrated GQ."""
    preds = []
    for mp, sli, sgq in zip(main_probs, s_li_probs, s_gq_probs):
        p = route_probs_recal(mp, sli, sgq, threshold, bias, temp)
        preds.append(max(range(26), key=lambda i: p[i]))
    ok = sum(1 for p, y in zip(preds, yte) if p == y)
    cm = confusion_from_preds(preds, yte)
    pca = per_class_accuracy(cm)
    return {"accuracy": ok / len(yte), "correct": ok,
            "total": len(yte), "per_class": pca,
            "confusion_matrix": cm}


def eval_from_cache_plain(main_probs, s_li_probs, s_gq_probs, yte,
                          mode):
    """Same as pilot_pair_mass_routing.eval_from_cache (mode None /
    'top1' / float threshold) -- for cache validation."""
    preds = []
    for mp, sli, sgq in zip(main_probs, s_li_probs, s_gq_probs):
        if mode is None:
            p = mp
        elif mode == "top1":
            p = top1_wrapper_probs(mp, sli, sgq)
        else:
            p = route_probs_recal(mp, sli, sgq, mode)
        preds.append(max(range(26), key=lambda i: p[i]))
    ok = sum(1 for p, y in zip(preds, yte) if p == y)
    cm = confusion_from_preds(preds, yte)
    pca = per_class_accuracy(cm)
    return {"accuracy": ok / len(yte), "correct": ok,
            "total": len(yte), "per_class": pca,
            "confusion_matrix": cm}


def specialist_pair_stats(s_gq_probs, yte, bias=0.0, temp=1.0):
    """The GQ specialist ALONE on the pair subset: G/Q accuracy and
    the G->Q / Q->G counts, with and without recalibration."""
    idx = [i for i, y in enumerate(yte) if y in (G_IDX, Q_IDX)]
    g2q = q2g = g_ok = q_ok = 0
    for i in idx:
        sg = recal_gq(s_gq_probs[i], bias, temp)
        pred = G_IDX if sg[0] >= 0.5 else Q_IDX
        if yte[i] == G_IDX:
            if pred == G_IDX:
                g_ok += 1
            else:
                g2q += 1
        else:
            if pred == Q_IDX:
                q_ok += 1
            else:
                q2g += 1
    n = len(idx)
    return {"n": n, "g_correct": g_ok, "q_correct": q_ok,
            "g_acc": g_ok / 800, "q_acc": q_ok / 800,
            "pair_acc": (g_ok + q_ok) / n,
            "g_to_q": g2q, "q_to_g": q2g}


class RecalWrapper:
    """Shipped main model + specialists with pair-mass routing and a
    recalibrated GQ specialist (for word evals)."""

    def __init__(self, main, specialists, threshold, bias=0.0,
                 temp=1.0):
        self.main = main
        self.specialists = specialists
        self.threshold = threshold
        self.bias = bias
        self.temp = temp

    def forward(self, x):
        probs = list(self.main.forward(x))
        s_li = self.specialists["LI"].forward(x)
        s_gq = self.specialists["GQ"].forward(x)
        return route_probs_recal(probs, s_li, s_gq, self.threshold,
                                 self.bias, self.temp)

    def predict(self, x):
        probs = self.forward(x)
        return max(range(26), key=lambda i: probs[i])


def word_eval(wrapper, x_test, y_test):
    """Same 200 words, seed 2026, normal + tight. Returns dict."""
    top_words, _freqs = build_word_list(top_n=500)
    rng = random.Random(2026)
    test_words = rng.sample(top_words, 200)
    pools = LetterPools(x_test, y_test, 2026)
    rng_eval = random.Random(2026 + 1)
    normal = evaluate(wrapper, test_words, pools, rng_eval,
                      2, 6, "normal", merge_gap=1)
    tight = evaluate(wrapper, test_words, pools, rng_eval,
                     0, 1, "tight", merge_gap=1)
    return {"normal": normal, "tight": tight}


def train_gq_weighted(Xflat, labels, weight, epochs=2, lr=0.003):
    """Retrain the GQ specialist from scratch with G examples
    oversampled by `weight` (Q weight 1.0). New file only."""
    a, b = PAIRS["GQ"]
    g_idx = [i for i, y in enumerate(labels) if y == a]
    q_idx = [i for i, y in enumerate(labels) if y == b]
    n_extra = round((weight - 1.0) * len(g_idx))
    extra = random.Random(42 + int(weight * 10)).sample(g_idx, n_extra)
    subset = [i for i, y in enumerate(labels) if y in (a, b)] + extra
    ybin = [0 if labels[i] == a else 1 for i in subset]
    ybin_oh = [one_hot2(v, 2) for v in ybin]
    print(f"  weight w_G={weight}: {len(subset)} training examples "
          f"({ybin.count(0)} G incl. {n_extra} duplicates, "
          f"{ybin.count(1)} Q)")
    net = LetterCNN(n_classes=2, seed=42)
    opt = Adam(lr=lr)
    shuffle_rng = random.Random(42)
    train_seconds = 0.0
    tag = f"GQ_w{int(weight * 10)}"
    ckpt = os.path.join(EMNIST_DIR,
                        f"letter_specialist_{tag}_ckpt.json")
    for ep in range(1, epochs + 1):
        t0 = time.time()
        loss = train_pair_epoch(net, opt, Xflat, subset, ybin,
                                ybin_oh, shuffle_rng)
        dt = time.time() - t0
        train_seconds += dt
        print(f"    epoch {ep}/{epochs}  loss {loss:.6f} ({dt:.0f}s)",
              flush=True)
        save_specialist(ckpt, net, "GQ", ep, train_seconds)
    out = os.path.join(EMNIST_DIR, f"letter_specialist_{tag}.json")
    save_specialist(out, net, "GQ", epochs, train_seconds)
    print(f"  saved retrained specialist -> {out}")
    return net, out


def shipped_md5():
    import hashlib
    with open(os.path.join(ROOT, "data",
                           "emnist_letter_model.json"), "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def main():
    print("=" * 64)
    print("GQ specialist recalibration pilot -- round 3 (report only)")
    print(f"bias grid {BIAS_GRID}, pair-mass th={PRIMARY_THRESHOLD}")
    print("=" * 64)
    t_start = time.time()

    # -- load models -------------------------------------------------------
    print("\n[1/6] models (shipped main + trained specialists)")
    main_net = load_letter_model()
    specialists = {}
    for tag in PAIRS:
        net, data = load_specialist(spec_path(tag))
        specialists[tag] = net
        print(f"  specialist {tag} {PAIR_NAMES[tag]}: "
              f"{data['epochs_done']} epochs")
    md5_before = shipped_md5()
    print(f"  shipped model md5 (before): {md5_before}")
    assert md5_before == SHIPPED_MD5, "shipped model changed -- stop!"

    # -- test data + forward-pass cache ------------------------------------
    print("\n[2/6] EMNIST test set (20,800, raw + canvas)")
    x_test, y_test = load_emnist_test()
    Xte_raw = [downscale_14x14_3d(x_test[i]) for i in range(len(x_test))]
    rng_e = random.Random(0)
    Xte_can = [downscale_14x14_3d(_to_uint8(
        canvas_transform(x_test[i], rng_e, jitter=False)))
        for i in range(len(x_test))]
    yte = list(y_test)
    print(f"  loaded {len(yte)} test images")

    print("\n[3/6] forward passes (main + both specialists), cached")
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
    print(f"  forward passes done in {time.time() - t0:.0f}s")

    # -- validation: reproduce known numbers -------------------------------
    print("\n[4/6] validation: reproduce known numbers from cache")
    val = {}
    for tag in ("raw", "canvas"):
        mp, sli, sgq = cache[tag]
        val[tag] = {}
        val[tag]["main_only"] = eval_from_cache_plain(
            mp, sli, sgq, yte, None)
        val[tag]["top1_wrapper"] = eval_from_cache_plain(
            mp, sli, sgq, yte, "top1")
        val[tag]["pairmass_0.5"] = eval_from_cache_plain(
            mp, sli, sgq, yte, 0.5)
        print(f"  {tag} main-only: "
              f"{val[tag]['main_only']['accuracy'] * 100:.2f}% "
              f"(expect 88.45% raw / 88.11% canvas)")
        print(f"  {tag} top1-wrapper: "
              f"{val[tag]['top1_wrapper']['accuracy'] * 100:.2f}% "
              f"(expect 88.48% raw / 88.28% canvas)")
        print(f"  {tag} pair-mass th=0.5: "
              f"{val[tag]['pairmass_0.5']['accuracy'] * 100:.2f}% "
              f"(expect 88.47% raw / 88.25% canvas)")
    assert abs(val["raw"]["main_only"]["accuracy"] - 0.8845) < 0.001
    assert abs(val["canvas"]["main_only"]["accuracy"] - 0.8811) < 0.001
    assert abs(val["raw"]["top1_wrapper"]["accuracy"] - 0.8848) < 0.001
    assert abs(val["canvas"]["top1_wrapper"]["accuracy"]
               - 0.8828) < 0.001
    assert abs(val["raw"]["pairmass_0.5"]["accuracy"] - 0.8847) < 0.001
    assert abs(val["canvas"]["pairmass_0.5"]["accuracy"]
               - 0.8825) < 0.001
    print("  VALIDATION PASSED -- cache reproduces all six known "
          "numbers")

    # -- diagnostic: specialist alone on the pair subset -------------------
    print("\n[5/6] diagnostic: GQ specialist alone (pair subset)")
    diag = {}
    for bias in [0.0]:
        diag["canvas_b0"] = specialist_pair_stats(
            cache["canvas"][2], yte, bias=bias)
        diag["raw_b0"] = specialist_pair_stats(
            cache["raw"][2], yte, bias=bias)
    d = diag["canvas_b0"]
    print(f"  canvas, bias 0: pair acc {d['pair_acc'] * 100:.2f}% "
          f"(G {d['g_acc'] * 100:.1f}%, Q {d['q_acc'] * 100:.1f}%) | "
          f"G->Q {d['g_to_q']}, Q->G {d['q_to_g']} (n=1600)")
    print(f"  main model on same subset: pair 70.31% "
          f"(G 67.2%, Q 73.4% on shipped canvas)")

    # -- STAGE A: bias sweep ------------------------------------------------
    print("\n[6/6] STAGE A: bias sweep (pair-mass th=0.5)")
    sweep = {}
    for bias in BIAS_GRID:
        sweep[bias] = {}
        for tag in ("raw", "canvas"):
            mp, sli, sgq = cache[tag]
            sweep[bias][tag] = eval_from_cache_recal(
                mp, sli, sgq, yte, PRIMARY_THRESHOLD, bias=bias)
        c = sweep[bias]["canvas"]
        r = sweep[bias]["raw"]
        pca = c["per_class"]
        g = pca[G_IDX] * 100
        q = pca[Q_IDX] * 100
        cm = c["confusion_matrix"]
        print(f"  b={bias:+.2f}: raw {r['accuracy'] * 100:.2f}% "
              f"canvas {c['accuracy'] * 100:.2f}% | G {g:.1f}% "
              f"Q {q:.1f}% (pair {g + q:.1f}) | G->Q {cm[G_IDX][Q_IDX]} "
              f"Q->G {cm[Q_IDX][G_IDX]}", flush=True)
        # standalone pair-subset numbers at this bias
        sweep[bias]["pair_subset_canvas"] = specialist_pair_stats(
            cache["canvas"][2], yte, bias=bias)

    # primary selection: max (G+Q) canvas, tie-break higher G
    def pair_total(bias):
        pca = sweep[bias]["canvas"]["per_class"]
        return pca[G_IDX] + pca[Q_IDX]

    best_bias = max(BIAS_GRID,
                    key=lambda b: (pair_total(b), sweep[b]["canvas"]
                                   ["per_class"][G_IDX]))
    best = sweep[best_bias]["canvas"]
    best_g = best["per_class"][G_IDX]
    best_q = best["per_class"][Q_IDX]
    print(f"\n  PRIMARY (max G+Q canvas): b={best_bias:+.2f} | "
          f"G {best_g * 100:.1f}% Q {best_q * 100:.1f}% "
          f"(pair {(best_g + best_q) * 100:.1f}) | canvas "
          f"{best['accuracy'] * 100:.2f}%")
    success = best_g >= SHIPPED["G"] and best_q >= SHIPPED["Q"]
    print(f"  SUCCESS criterion (G>=67.2% and Q>=73.4%): "
          f"{'MET' if success else 'NOT MET'}")

    # -- exploratory temperature sweep at best bias -------------------------
    temp_sweep = {}
    print("\n[exploratory] temperature sweep at best bias "
          f"b={best_bias:+.2f}")
    for temp in TEMP_GRID:
        temp_sweep[temp] = {}
        for tag in ("raw", "canvas"):
            mp, sli, sgq = cache[tag]
            temp_sweep[temp][tag] = eval_from_cache_recal(
                mp, sli, sgq, yte, PRIMARY_THRESHOLD,
                bias=best_bias, temp=temp)
        c = temp_sweep[temp]["canvas"]
        pca = c["per_class"]
        print(f"  T={temp}: canvas {c['accuracy'] * 100:.2f}% | "
              f"G {pca[G_IDX] * 100:.1f}% Q {pca[Q_IDX] * 100:.1f}% "
              f"(pair {(pca[G_IDX] + pca[Q_IDX]) * 100:.1f})",
              flush=True)

    # -- STAGE B: word eval at best bias (only if success) ------------------
    word_results = {}
    if success:
        print(f"\n[STAGE B] word eval at best bias b={best_bias:+.2f} "
              f"(pair-mass th=0.5)")
        wrapper = RecalWrapper(main_net, specialists,
                               PRIMARY_THRESHOLD, bias=best_bias)
        word_results["best_bias"] = word_eval(wrapper, x_test, y_test)
        w = word_results["best_bias"]
        print(f"  best bias: normal {w['normal']['word_correct']}/200 "
              f"= {w['normal']['word_accuracy'] * 100:.1f}% "
              f"(letter {w['normal']['letter_accuracy'] * 100:.2f}%) | "
              f"tight {w['tight']['word_correct']}/200 = "
              f"{w['tight']['word_accuracy'] * 100:.1f}% "
              f"(letter {w['tight']['letter_accuracy'] * 100:.2f}%)")
    else:
        print("\n[STAGE B skipped] bias did not meet the success "
              "criterion -- going to STAGE C retraining")

    # -- STAGE C: class-weighted retraining (only if bias failed) -----------
    retrain_results = {}
    if not success:
        print("\n[STAGE C] class-weighted retraining of GQ specialist")
        Xflat, labels = load_aug_cache()
        for weight in WEIGHTS_GRID:
            print(f"\n  --- w_G={weight} ---")
            net, path = train_gq_weighted(Xflat, labels, weight)
            # (a) specialist alone on the pair subset + (b) wrapper
            # letter eval -- specialist forward passes computed ONCE
            # per tag and reused for both.
            pair_stats = {}
            wrapper_eval = {}
            for tag, Xs in (("raw", Xte_raw), ("canvas", Xte_can)):
                mp, sli, _sgq = cache[tag]
                s_new = [list(net.forward(x)) for x in Xs]
                pair_stats[tag] = specialist_pair_stats(
                    s_new, yte, bias=0.0)
                wrapper_eval[tag] = eval_from_cache_recal(
                    mp, sli, s_new, yte, PRIMARY_THRESHOLD, bias=0.0)
            c = wrapper_eval["canvas"]
            pca = c["per_class"]
            print(f"  w_G={weight}: specialist alone canvas pair "
                  f"{pair_stats['canvas']['pair_acc'] * 100:.2f}% "
                  f"(G {pair_stats['canvas']['g_acc'] * 100:.1f}% "
                  f"Q {pair_stats['canvas']['q_acc'] * 100:.1f}%) | "
                  f"wrapper canvas {c['accuracy'] * 100:.2f}% "
                  f"G {pca[G_IDX] * 100:.1f}% "
                  f"Q {pca[Q_IDX] * 100:.1f}% "
                  f"(pair {(pca[G_IDX] + pca[Q_IDX]) * 100:.1f})",
                  flush=True)
            retrain_results[str(weight)] = {
                "file": path,
                "pair_subset": pair_stats,
                "wrapper_letters": {
                    tag: {
                        "accuracy": wrapper_eval[tag]["accuracy"],
                        "per_class": wrapper_eval[tag]["per_class"],
                        "confusion_matrix":
                            wrapper_eval[tag]["confusion_matrix"],
                    } for tag in ("raw", "canvas")},
            }
        # best retrained by wrapper pair total (canvas)
        def rt_pair_total(w):
            pca = retrain_results[w]["wrapper_letters"]["canvas"][
                "per_class"]
            return pca[G_IDX] + pca[Q_IDX]

        best_w = max((str(w) for w in WEIGHTS_GRID),
                     key=rt_pair_total)
        print(f"\n  BEST retrained: w_G={best_w} (pair total "
              f"{rt_pair_total(best_w) * 100:.1f})")
        # (c) word eval at the best retrained specialist
        net, _ = load_specialist(
            retrain_results[best_w]["file"])
        spec_rt = dict(specialists)
        spec_rt["GQ"] = net
        wrapper = RecalWrapper(main_net, spec_rt, PRIMARY_THRESHOLD,
                               bias=0.0)
        word_results["best_retrained"] = word_eval(
            wrapper, x_test, y_test)
        w = word_results["best_retrained"]
        print(f"  best retrained word eval: normal "
              f"{w['normal']['word_correct']}/200 = "
              f"{w['normal']['word_accuracy'] * 100:.1f}% | tight "
              f"{w['tight']['word_correct']}/200 = "
              f"{w['tight']['word_accuracy'] * 100:.1f}%")
        retrain_results["best_weight"] = best_w

    # -- shipped model untouched? -------------------------------------------
    md5_after = shipped_md5()
    assert md5_after == md5_before, "shipped model changed!"

    results = {
        "pilot": ("GQ specialist recalibration (round 3), report "
                  "only"),
        "primary_threshold": PRIMARY_THRESHOLD,
        "bias_grid": BIAS_GRID,
        "temp_grid_exploratory": TEMP_GRID,
        "weights_grid": WEIGHTS_GRID if not success else [],
        "baselines": {
            "shipped_5ep": {"raw": 0.8845, "canvas": 0.8811,
                            "weak_canvas": {"L": 0.674, "G": 0.672,
                                            "Q": 0.734, "I": 0.770}},
            "skewed_wrapper": {"raw": 0.8848, "canvas": 0.8828,
                               "weak_canvas": {"L": 0.664, "G": 0.599,
                                               "Q": 0.815, "I": 0.805}},
            "words": {"normal": 0.50, "tight": 0.50},
        },
        "validation": {
            "raw_main_only": val["raw"]["main_only"]["accuracy"],
            "canvas_main_only": val["canvas"]["main_only"]["accuracy"],
            "raw_top1_wrapper": val["raw"]["top1_wrapper"]["accuracy"],
            "canvas_top1_wrapper":
                val["canvas"]["top1_wrapper"]["accuracy"],
            "raw_pairmass_0.5": val["raw"]["pairmass_0.5"]["accuracy"],
            "canvas_pairmass_0.5":
                val["canvas"]["pairmass_0.5"]["accuracy"],
        },
        "diagnostic_pair_subset": diag,
        "bias_sweep": {
            str(b): {
                "raw_accuracy": sweep[b]["raw"]["accuracy"],
                "canvas_accuracy": sweep[b]["canvas"]["accuracy"],
                "per_class_canvas": sweep[b]["canvas"]["per_class"],
                "confusion_matrix_canvas":
                    sweep[b]["canvas"]["confusion_matrix"],
                "pair_subset_canvas": sweep[b]["pair_subset_canvas"],
            } for b in BIAS_GRID},
        "best_bias": best_bias,
        "best_bias_pair_total_canvas": pair_total(best_bias),
        "bias_success": success,
        "temp_sweep_exploratory": {
            str(t): {
                "raw_accuracy": temp_sweep[t]["raw"]["accuracy"],
                "canvas_accuracy": temp_sweep[t]["canvas"]["accuracy"],
                "per_class_canvas": temp_sweep[t]["canvas"]["per_class"],
            } for t in TEMP_GRID},
        "word_results": word_results,
        "retrain_results": retrain_results,
        "shipped_model_md5_before": md5_before,
        "shipped_model_md5_after": md5_after,
        "total_seconds": round(time.time() - t_start, 1),
    }
    out = os.path.join(HERE, "gq_recalibration_pilot.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  saved results -> {out}")
    print(f"  shipped model md5 unchanged: {md5_after}")

    print("\n" + "=" * 64)
    print(f"RESULT  best bias b={best_bias:+.2f}: letters canvas "
          f"{best['accuracy'] * 100:.2f}% (ship 88.11%), G "
          f"{best_g * 100:.1f}% (ship 67.2%), Q "
          f"{best_q * 100:.1f}% (ship 73.4%)")
    print(f"RESULT  bias success (G>=67.2% and Q>=73.4%): {success}")
    if word_results:
        for key, w in word_results.items():
            print(f"RESULT  words {key}: normal "
                  f"{w['normal']['word_accuracy'] * 100:.1f}% "
                  f"({w['normal']['word_correct']}/200), tight "
                  f"{w['tight']['word_accuracy'] * 100:.1f}% "
                  f"({w['tight']['word_correct']}/200)")
    print("=" * 64)
    return results


if __name__ == "__main__":
    main()
