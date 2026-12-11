#!/usr/bin/env python3
"""PILOT (2026-12-09): pair-specialist correction for the weak letters.

Why this attempt
----------------
The shipped 5-epoch letter model's errors are PAIRED, not diffuse
(canvas confusion matrix, full 20,800-image test set):
  L -> I 237/800,  I -> L 158/800   (L 67.4%, I 77.0%)
  G -> Q 155/800,  Q -> G  86/800   (G 67.2%, Q 73.4%)
Those four confusions are ~636 of ~2,460 total errors. Plain
continuation (cont10, 10 epochs) did NOT fix the pairs -- it just
moved the L/I boundary (L 539 -> 704, I 616 -> 356, pair total
1155 -> 1060). So the lever not yet tried is dedicated capacity:
one tiny binary LetterCNN per pair (same architecture, 2 outputs),
trained only on that pair's training images, used ONLY to
redistribute probability inside the pair when the main model already
predicts a pair member. All other letters are untouched, so the
regression surface is small. If the specialists cannot beat the main
model on the pair either, the problem is representation (14x14 /
tiny CNN), not capacity allocation -- that is itself the honest
answer.

What it does (pilot only -- report, never ship)
------------------------------------------------
1. Trains two binary specialists (L-vs-I, G-vs-Q), 2 epochs each,
   on the pair classes from the cached augmented set (the same
   canvas-bbox-fit + jitter distribution the main model trained on).
   New files only: data/emnist/letter_specialist_LI.json and
   ..._GQ.json (+ per-epoch checkpoints ..._ckpt.json).
2. Evaluates each specialist ALONE on its pair's test images
   (raw + canvas) vs the main model on the same subset.
3. Builds a wrapper (shipped main model + specialists) and measures
   the FULL 20,800-image test set (raw + canvas, per-class) and the
   SAME synthetic-word eval as benchmarks/run_words.py (200 words,
   seed 2026, normal + tight spacing) -- so every number is directly
   comparable to the baselines.
4. Saves benchmarks/letters_specialists_pilot.json. Never touches
   data/emnist_letter_model.json, the letter checkpoint, the demo,
   or any other file.

Pure Python standard library only. Run:
    nice -n 10 python3 -u benchmarks/pilot_letters_specialists.py
    nice -n 10 python3 -u benchmarks/pilot_letters_specialists.py --eval-only
"""

import argparse
import array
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

from run_emnist_letters import (  # noqa: E402
    LetterCNN, flat14_to_3d, N_CLASSES, LETTERS)
from run_cnn import (  # noqa: E402
    downscale_14x14_3d, one_hot, _scale_grads_in_place,
    cross_entropy_loss, cross_entropy_grad,
    confusion_matrix, per_class_accuracy)
from optimizers import Adam  # noqa: E402
from export_digit_model_aug import _to_uint8, canvas_transform  # noqa: E402
from wordrec import (  # noqa: E402
    load_letter_model, load_emnist_test, build_word_list, LETTERS as W_LETTERS)
from run_words import evaluate, LetterPools  # noqa: E402

EMNIST_DIR = os.path.join(ROOT, "data", "emnist")
AUG_CACHE = os.path.join(EMNIST_DIR, "letter_train_aug.f32")
AUG_LABELS = os.path.join(EMNIST_DIR, "letter_train_labels.bin")
AUG_META = os.path.join(EMNIST_DIR, "letter_train_aug.json")
N_TRAIN = 124800
SEED = 42
PAIRS = {"LI": (11, 8), "GQ": (6, 16)}  # (L, I), (G, Q) as label indices
PAIR_NAMES = {"LI": ("L", "I"), "GQ": ("G", "Q")}


def spec_path(tag):
    return os.path.join(EMNIST_DIR, f"letter_specialist_{tag}.json")


def spec_ckpt_path(tag):
    return os.path.join(EMNIST_DIR, f"letter_specialist_{tag}_ckpt.json")


def load_aug_cache():
    """Cached augmented set (built by run_emnist_letters, seed 42)."""
    with open(AUG_META) as f:
        meta = json.load(f)
    assert meta.get("seed") == SEED and meta.get("train_n") == N_TRAIN, \
        f"aug cache meta mismatch: {meta}"
    flat = array.array("f")
    with open(AUG_CACHE, "rb") as f:
        flat.frombytes(f.read())
    with open(AUG_LABELS, "rb") as f:
        labels = list(f.read())
    assert len(flat) == N_TRAIN * 196 and len(labels) == N_TRAIN, \
        f"aug cache size mismatch: {len(flat)} floats, {len(labels)} labels"
    print(f"  aug cache loaded: {len(labels)} examples, "
          f"{len(flat) * 4 / 1e6:.0f} MB")
    return flat, labels


def train_pair_epoch(net, opt, Xflat, subset, ybin, ybin_oh, shuffle_rng,
                     batch_size=32):
    """One epoch over the pair subset. subset: global indices into Xflat."""
    idx = list(range(len(subset)))
    shuffle_rng.shuffle(idx)
    epoch_loss = 0.0
    for start in range(0, len(subset), batch_size):
        batch = idx[start:start + batch_size]
        net.zero_grad()
        batch_loss = 0.0
        for j in batch:
            gi = subset[j]
            x = flat14_to_3d(Xflat[gi * 196:(gi + 1) * 196])
            probs, relu_out = net.forward_train(x)
            batch_loss += cross_entropy_loss(probs, ybin_oh[j])
            net.backward(probs, ybin_oh[j], relu_out)
        for layer in net.trainable:
            _scale_grads_in_place(layer, 1.0 / len(batch))
        opt.step(net.trainable)
        epoch_loss += batch_loss
    return epoch_loss / len(subset)


def save_specialist(path, net, pair, epochs_done, train_seconds):
    data = {
        "format": "emnist-letter-specialist-v1",
        "pair": pair,
        "pair_letters": PAIR_NAMES[pair],
        "n_classes": 2,
        "conv_filters": net.conv_filters,
        "hidden": net.hidden,
        "seed": SEED,
        "epochs_done": epochs_done,
        "train_seconds": train_seconds,
        "layers": {
            "conv": {"W": net.conv.W, "b": net.conv.b},
            "dense1": {"W": net.dense1.W, "b": net.dense1.b},
            "dense2": {"W": net.dense2.W, "b": net.dense2.b},
        },
    }
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f)
    os.replace(tmp, path)


def load_specialist(path):
    with open(path) as f:
        data = json.load(f)
    assert data.get("format") == "emnist-letter-specialist-v1", path
    net = LetterCNN(conv_filters=data["conv_filters"],
                    hidden=data["hidden"], n_classes=2, seed=data["seed"])
    layers = data["layers"]
    net.conv.W = layers["conv"]["W"]
    net.conv.b = list(layers["conv"]["b"])
    net.dense1.W = [row[:] for row in layers["dense1"]["W"]]
    net.dense1.b = list(layers["dense1"]["b"])
    net.dense2.W = [row[:] for row in layers["dense2"]["W"]]
    net.dense2.b = list(layers["dense2"]["b"])
    return net, data


def train_specialist(tag, Xflat, labels, epochs, lr=0.003):
    """Train (or resume) the binary specialist for one pair."""
    a, b = PAIRS[tag]
    subset = [i for i, y in enumerate(labels) if y in (a, b)]
    ybin = [0 if labels[i] == a else 1 for i in subset]
    ybin_oh = [one_hot(v, 2) for v in ybin]
    print(f"\n  pair {tag} {PAIR_NAMES[tag]}: {len(subset)} training "
          f"examples ({ybin.count(0)} x {LETTERS[a]}, "
          f"{ybin.count(1)} x {LETTERS[b]})")
    ckpt = spec_ckpt_path(tag)
    if os.path.exists(ckpt):
        net, data = load_specialist(ckpt)
        epochs_done = data["epochs_done"]
        train_seconds = data["train_seconds"]
        print(f"  RESUMED specialist {tag} from checkpoint: "
              f"{epochs_done}/{epochs} epochs")
    else:
        net = LetterCNN(n_classes=2, seed=SEED)
        epochs_done = 0
        train_seconds = 0.0
        print(f"  fresh binary LetterCNN (2 outputs) for {tag}")
    opt = Adam(lr=lr)
    shuffle_rng = random.Random(SEED)
    for ep in range(epochs_done + 1, epochs + 1):
        t0 = time.time()
        loss = train_pair_epoch(net, opt, Xflat, subset, ybin, ybin_oh,
                                shuffle_rng)
        dt = time.time() - t0
        train_seconds += dt
        print(f"    epoch {ep}/{epochs}  loss {loss:.6f} ({dt:.0f}s)",
              flush=True)
        save_specialist(ckpt, net, tag, ep, train_seconds)
    save_specialist(spec_path(tag), net, tag, epochs, train_seconds)
    print(f"  saved specialist -> {spec_path(tag)}")
    return net


class PairWrapper:
    """Shipped main model + pair specialists.

    forward() returns 26 probs. When the main model's top prediction
    is in a confused pair, the specialist redistributes that pair's
    total probability mass between the two members -- the specialist
    only ever decides WITHIN the pair, never across it.
    """

    def __init__(self, main, specialists):
        self.main = main
        self.specialists = specialists  # {"LI": net, "GQ": net}

    def forward(self, x):
        probs = list(self.main.forward(x))
        top = max(range(26), key=lambda i: probs[i])
        for tag, (a, b) in PAIRS.items():
            if top in (a, b):
                s = self.specialists[tag].forward(x)
                mass = probs[a] + probs[b]
                probs[a] = s[0] * mass
                probs[b] = s[1] * mass
                break
        return probs

    def predict(self, x):
        probs = self.forward(x)
        return max(range(26), key=lambda i: probs[i])


def eval_pair_subset(net, Xte_raw, Xte_can, yte, pair):
    """Accuracy of `net` on one pair's test images, raw + canvas.

    NOTE (bug fixed 2026-12-09): a binary specialist's predict() returns
    0/1, but the test labels are 0-25. Comparing 0/1 to the 26-class
    label scored every specialist at 0.00% in the first pilot run.
    Map binary 0/1 back to the pair's labels before comparing.
    """
    a, b = PAIRS[pair]
    idx = [i for i, y in enumerate(yte) if y in (a, b)]
    binary = getattr(net, "n_classes", 26) == 2

    def pred_label(x):
        p = net.predict(x)
        return (a if p == 0 else b) if binary else p

    raw_ok = sum(1 for i in idx if pred_label(Xte_raw[i]) == yte[i])
    can_ok = sum(1 for i in idx if pred_label(Xte_can[i]) == yte[i])
    return {"n": len(idx), "raw": raw_ok / len(idx),
            "canvas": can_ok / len(idx),
            "raw_correct": raw_ok, "canvas_correct": can_ok}


def main():
    ap = argparse.ArgumentParser(description="Letters pair-specialist "
                                             "pilot (report only)")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=0.003)
    ap.add_argument("--eval-only", action="store_true",
                    help="skip training, evaluate existing specialist files")
    args = ap.parse_args()

    print("=" * 64)
    print("Letters pair-specialist pilot -- L/I and G/Q (report only)")
    print("=" * 64)
    t_start = time.time()

    # -- training data (cached augmented set) ------------------------------
    print("\n[1/5] augmented training set (cache)")
    Xflat, labels = load_aug_cache()

    # -- train / load specialists ------------------------------------------
    print("\n[2/5] pair specialists")
    specialists = {}
    if args.eval_only:
        for tag in PAIRS:
            net, _ = load_specialist(spec_path(tag))
            specialists[tag] = net
            print(f"  loaded specialist {tag} from {spec_path(tag)}")
    else:
        for tag in PAIRS:
            specialists[tag] = train_specialist(tag, Xflat, labels,
                                                args.epochs, lr=args.lr)

    # -- test data + transforms --------------------------------------------
    print("\n[3/5] EMNIST test set (20,800, raw + canvas)")
    x_test, y_test = load_emnist_test()
    Xte_raw = [downscale_14x14_3d(x_test[i]) for i in range(len(x_test))]
    rng_e = random.Random(0)
    Xte_can = [downscale_14x14_3d(_to_uint8(
        canvas_transform(x_test[i], rng_e, jitter=False)))
        for i in range(len(x_test))]
    yte = list(y_test)
    print(f"  loaded {len(yte)} test images")

    # -- specialists alone, on their pair's test images --------------------
    print("\n[4/5] specialists alone vs main model (pair subsets)")
    main_net = load_letter_model()
    pair_results = {}
    for tag in PAIRS:
        spec = specialists[tag]
        s = eval_pair_subset(spec, Xte_raw, Xte_can, yte, tag)
        m = eval_pair_subset(main_net, Xte_raw, Xte_can, yte, tag)
        pair_results[tag] = {"specialist": s, "main_model": m}
        a, b = PAIR_NAMES[tag]
        print(f"  {tag} ({a}/{b}, n={s['n']}): specialist raw "
              f"{s['raw'] * 100:.2f}% canvas {s['canvas'] * 100:.2f}% | "
              f"main raw {m['raw'] * 100:.2f}% canvas "
              f"{m['canvas'] * 100:.2f}%")

    # -- wrapper: full letter eval ------------------------------------------
    print("\n[5/5] wrapper (main + specialists): full letter eval")
    wrapper = PairWrapper(main_net, specialists)
    raw_ok = sum(1 for x, y in zip(Xte_raw, yte)
                 if wrapper.predict(x) == y)
    can_ok = sum(1 for x, y in zip(Xte_can, yte)
                 if wrapper.predict(x) == y)
    cm = confusion_matrix(wrapper, Xte_can, yte, n_classes=N_CLASSES)
    pca = per_class_accuracy(cm)
    print(f"  wrapper raw: {raw_ok}/{len(yte)} = "
          f"{raw_ok / len(yte) * 100:.2f}%  (shipped: 88.45%)")
    print(f"  wrapper canvas: {can_ok}/{len(yte)} = "
          f"{can_ok / len(yte) * 100:.2f}%  (shipped: 88.11%)")
    print("  wrapper canvas per-letter %: " +
          " ".join(f"{LETTERS[i]}:{a * 100:.1f}"
                   for i, a in enumerate(pca)))
    for ch in "LGQI":
        i = LETTERS.index(ch)
        row = cm[i]
        top = sorted(range(26), key=lambda j: -row[j])[:3]
        print(f"    {ch}: {row[i]}/{sum(row)} correct, top confusions: "
              + ", ".join(f"{LETTERS[j]}:{row[j]}"
                          for j in top if j != i))

    # -- word eval with the wrapper (same words/seeds as run_words.py) -----
    print("\n[6/6] word eval with wrapper (same 200 words, seed 2026)")
    top_words, _freqs = build_word_list(top_n=500)
    rng = random.Random(2026)
    test_words = rng.sample(top_words, 200)
    pools = LetterPools(x_test, y_test, 2026)
    rng_eval = random.Random(2026 + 1)
    normal = evaluate(wrapper, test_words, pools, rng_eval, 2, 6,
                      "normal", merge_gap=1)
    tight = evaluate(wrapper, test_words, pools, rng_eval, 0, 1,
                     "tight", merge_gap=1)
    print(f"  normal: word {normal['word_correct']}/200 = "
          f"{normal['word_accuracy'] * 100:.1f}% "
          f"(baseline 50.0%), letter "
          f"{normal['letter_accuracy'] * 100:.2f}% (baseline 87.38%), "
          f"seg errors {normal['segmentation_errors']} (baseline 1)")
    print(f"  tight:  word {tight['word_correct']}/200 = "
          f"{tight['word_accuracy'] * 100:.1f}% "
          f"(baseline 50.0%), letter "
          f"{tight['letter_accuracy'] * 100:.2f}% (baseline 86.91%), "
          f"seg errors {tight['segmentation_errors']} (baseline 2)")

    results = {
        "pilot": "letters pair specialists (L/I, G/Q), report only",
        "epochs_per_specialist": args.epochs,
        "lr": args.lr,
        "baselines": {
            "shipped_5ep": {"raw": 0.8845, "canvas": 0.8811,
                            "weak": {"L": 0.674, "G": 0.672,
                                     "Q": 0.734, "I": 0.770}},
            "cont10": {"raw": 0.8770, "canvas": 0.8824},
            "words_normal": {"word": 0.50, "letter": 0.8738,
                             "seg_errors": 1},
            "words_tight": {"word": 0.50, "letter": 0.8691,
                            "seg_errors": 2},
        },
        "pair_subsets": pair_results,
        "wrapper_letters": {
            "raw": raw_ok / len(yte), "raw_correct": raw_ok,
            "canvas": can_ok / len(yte), "canvas_correct": can_ok,
            "test_total": len(yte),
            "per_class_canvas": pca,
            "confusion_matrix_canvas": cm,
        },
        "wrapper_words_normal": normal,
        "wrapper_words_tight": tight,
        "files": {
            "specialists": [spec_path(t) for t in PAIRS],
            "checkpoints": [spec_ckpt_path(t) for t in PAIRS],
        },
        "total_seconds": round(time.time() - t_start, 1),
    }
    out = os.path.join(HERE, "letters_specialists_pilot.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  saved results -> {out}")

    print("\n" + "=" * 64)
    print(f"RESULT  wrapper letters: raw {raw_ok / len(yte) * 100:.2f}% "
          f"(ship 88.45%), canvas {can_ok / len(yte) * 100:.2f}% "
          f"(ship 88.11%)")
    print(f"RESULT  wrapper words: normal {normal['word_accuracy'] * 100:.1f}% "
          f"(base 50.0%), tight {tight['word_accuracy'] * 100:.1f}% "
          f"(base 50.0%)")
    print("=" * 64)
    return results


if __name__ == "__main__":
    main()
