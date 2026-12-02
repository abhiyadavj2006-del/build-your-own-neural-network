#!/usr/bin/env python3
"""Train the digit-demo MLP with augmentation that matches the browser canvas.

Why this exists (diagnosis, 2026-12-02, see report):
----------------------------------------------------
The live demo misclassified a clearly drawn "7" as "3" at 99.6%.
Reproducing in Python with the CURRENT exported weights (93.1% raw):

  raw MNIST test (100/class):        94.0%  (7: 92%)
  + canvas bbox -> 20x20 transform:  74.2%  (7: 11% (!), 9: 48%, 4/5: ~76%)
  + bbox + dilate (thick strokes):   73.9%  (7: 20%, 40 of 100 7s -> 3)
  + bbox + dilate + rot +/-8 deg:    ~71-73%

A pure 2 px shift of a raw 28x28 image drops accuracy 94% -> 65-69%:
the model has essentially NO translation invariance. MNIST digits are
centered by CENTER OF MASS, but the canvas (demo/digit.js canvasToInput)
centers by BOUNDING BOX. For a top-heavy digit like 7 the bbox centre
sits ~2.1 px BELOW its mass centre (and ~1.0 px left) in the 28-grid,
so the canvas moves every 7 down ~2 px relative to where the model
expects it -- and the model reads the shifted 7 as a 3. Stroke
thickness is secondary (dilate barely changes the bbox numbers).

Fix: train on images transformed the way the canvas transforms them
(bbox fit into a 20x20 box centred in 28x28, bilinear resampling),
plus jitter the exact things a hand drawing varies: rotation (+/-10 deg),
shift (+/-2 px), scale (0.92-1.08x), stroke thickening (dilation) and
thinning (erosion). 7s are oversampled (a second, differently augmented
copy of every 7) and 300 synthetic 7s drawn honestly from stroke
primitives (top bar + diagonal, varying slant/length/width, some with a
crossbar) are added. Architecture stays 196->48->10 so the existing
node verifier (which asserts W1 is 48 wide) still passes.

Pure Python standard library only, like export_digit_model.py.
Reuses load_mnist / downscale_14x14 / MLP from export_digit_model.py.

Usage:
    python3 tools/export_digit_model_aug.py [--mnist PATH]
        [--train N] [--epochs E] [--test N]
"""
import argparse
import json
import math
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DEMO_DIR = os.path.join(ROOT, "demo")
sys.path.insert(0, HERE)

from export_digit_model import (  # noqa: E402
    load_mnist,
    downscale_14x14,
    MLP,
)

DEFAULT_MNIST = "/home/hatch/workspace/neural-network/data/mnist.npz"


# ------------------------------------------------------- image transforms
def _bilinear(g, sx, sy):
    """Sample 28x28 float grid g at fractional coords (bilinear, 0 outside)."""
    x0, y0 = int(math.floor(sx)), int(math.floor(sy))
    fx, fy = sx - x0, sy - y0
    v = 0.0
    for yy, wy in ((y0, 1.0 - fy), (y0 + 1, fy)):
        if 0 <= yy < 28:
            row = yy * 28
            for xx, wx in ((x0, 1.0 - fx), (x0 + 1, fx)):
                if 0 <= xx < 28:
                    v += wy * wx * g[row + xx]
    return v


def _bbox(img):
    minx, miny, maxx, maxy = 28, 28, -1, -1
    for y in range(28):
        for x in range(28):
            if img[y * 28 + x] > 10:
                if x < minx:
                    minx = x
                if x > maxx:
                    maxx = x
                if y < miny:
                    miny = y
                if y > maxy:
                    maxy = y
    if maxx < 0:
        return None
    return minx, miny, maxx, maxy


def canvas_transform(img28, rng, jitter=True):
    """Canvas-equivalent transform, with optional random jitter.

    Fits the ink bbox into a 20x20 box centred in 28x28 (exactly what
    demo/digit.js does with drawImage), in ONE bilinear resampling pass
    that also applies rotation / scale / shift jitter. With jitter=False
    this is the deterministic canvas transform used for evaluation.
    Returns a 28x28 list of floats (0-255 scale).
    """
    g = [float(v) for v in img28]
    bb = _bbox(g)
    if bb is None:
        return g
    minx, miny, maxx, maxy = bb
    bcx, bcy = (minx + maxx) / 2.0, (miny + maxy) / 2.0
    if jitter:
        rot = math.radians(rng.uniform(-10.0, 10.0))
        scale = (20.0 / max(maxx - minx + 1, maxy - miny + 1)) * rng.uniform(0.92, 1.08)
        shx, shy = rng.uniform(-2.0, 2.0), rng.uniform(-2.0, 2.0)
        box_jitter = rng.uniform(19.0, 21.0)  # target box size varies a little
        scale *= box_jitter / 20.0
    else:
        rot, scale, shx, shy = 0.0, 20.0 / max(maxx - minx + 1, maxy - miny + 1), 0.0, 0.0
    c, s = math.cos(rot), math.sin(rot)
    out = [0.0] * 784
    for y in range(28):
        for x in range(28):
            dx, dy = x - 13.5 - shx, y - 13.5 - shy
            rx = c * dx + s * dy
            ry = -s * dx + c * dy
            out[y * 28 + x] = _bilinear(g, bcx + rx / scale, bcy + ry / scale)
    # Stroke thickening / thinning (morphology on the 28x28 grid).
    # Erosion is kept rare (8%): a 3x3 min-filter can erase a thin
    # stroke entirely, which teaches the model garbage labels.
    if jitter:
        r = rng.random()
        if r < 0.25:
            out = _morph(out, max)   # dilate: thicker strokes
        elif r < 0.33:
            out = _morph(out, min)   # erode: thinner strokes
    return out


def plain_affine(img28, rng):
    """Rotation/shift/scale about the image centre (no bbox refit).

    Used for ~20% of training images so the model keeps its raw-MNIST
    performance too instead of only ever seeing bbox-fitted digits.
    """
    g = [float(v) for v in img28]
    rot = math.radians(rng.uniform(-10.0, 10.0))
    scale = rng.uniform(0.9, 1.1)
    shx, shy = rng.uniform(-2.0, 2.0), rng.uniform(-2.0, 2.0)
    c, s = math.cos(rot), math.sin(rot)
    out = [0.0] * 784
    for y in range(28):
        for x in range(28):
            dx, dy = x - 13.5 - shx, y - 13.5 - shy
            rx = c * dx + s * dy
            ry = -s * dx + c * dy
            out[y * 28 + x] = _bilinear(g, 13.5 + rx / scale, 13.5 + ry / scale)
    r = rng.random()
    if r < 0.25:
        out = _morph(out, max)
    elif r < 0.33:
        out = _morph(out, min)
    return out


def _morph(g, op):
    """Separable 3x3 min/max filter (dilation with max, erosion with min)."""
    init = 0.0 if op is max else 255.0
    tmp = [init] * 784
    for y in range(28):
        for x in range(28):
            v = g[y * 28 + x]
            if x > 0:
                v = op(v, g[y * 28 + x - 1])
            if x < 27:
                v = op(v, g[y * 28 + x + 1])
            tmp[y * 28 + x] = v
    out = [init] * 784
    for y in range(28):
        for x in range(28):
            v = tmp[y * 28 + x]
            if y > 0:
                v = op(v, tmp[(y - 1) * 28 + x])
            if y < 27:
                v = op(v, tmp[(y + 1) * 28 + x])
            out[y * 28 + x] = v
    return out


def _draw_line(g, x0, y0, x1, y1, width, val=255.0):
    """Stamp discs along a segment onto a 28x28 float grid (a pen stroke)."""
    steps = int(max(abs(x1 - x0), abs(y1 - y0)) * 2) + 1
    r = width / 2.0
    for i in range(steps + 1):
        t = i / steps
        cx, cy = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
        for yy in range(int(cy - r - 1), int(cy + r + 2)):
            for xx in range(int(cx - r - 1), int(cx + r + 2)):
                if 0 <= xx < 28 and 0 <= yy < 28:
                    d = math.hypot(xx - cx, yy - cy)
                    if d <= r:
                        g[yy * 28 + xx] = max(g[yy * 28 + xx], val * (1.0 - 0.4 * d / max(r, 0.1)))


def synthetic_seven(rng):
    """A 7 drawn honestly from stroke primitives: top bar + diagonal.

    Varies top-bar length/height, diagonal slant and foot position,
    stroke width, and sometimes adds the European crossbar.
    Returns a 28x28 list of ints (0-255).
    """
    g = [0.0] * 784
    w = rng.uniform(2.0, 3.2)
    top_y = rng.uniform(5.0, 8.0)
    x_left = rng.uniform(5.0, 7.0)
    x_right = rng.uniform(20.0, 23.0)
    _draw_line(g, x_left, top_y, x_right, top_y + rng.uniform(-0.5, 0.8), w)
    foot_x = rng.uniform(8.0, 12.0)
    foot_y = rng.uniform(21.0, 23.5)
    _draw_line(g, x_right - rng.uniform(0.0, 1.5), top_y, foot_x, foot_y, w)
    if rng.random() < 0.35:  # European 7 crossbar
        cy = rng.uniform(11.0, 14.0)
        _draw_line(g, rng.uniform(9.0, 11.0), cy, rng.uniform(16.0, 18.0), cy + rng.uniform(-0.5, 0.5), w * 0.8)
    return [int(round(max(0.0, min(255.0, v)))) for v in g]


# ------------------------------------------------------------------- export
def fmt(f):
    return f"{f:.6f}"


def export_js(model, meta, path):
    def mat(rows):
        return "[" + ",".join(
            "[" + ",".join(fmt(v) for v in row) + "]" for row in rows
        ) + "]"

    def vec(v):
        return "[" + ",".join(fmt(x) for x in v) + "]"

    js = f"""/* digit_weights.js -- weights for the "Draw a digit" demo.
   Trained by tools/export_digit_model_aug.py on real MNIST data
   (see the header of that script for the full pipeline and the
   diagnosis that motivated it: the canvas bbox-centering shift
   collapsed 7 accuracy to 11% for the previous weights).
   Architecture: 196 inputs (14x14 downscaled digit, values in [0, 1])
     -> {meta['hidden']} hidden units (tanh) -> 10 outputs (softmax).
   Test accuracy on held-out MNIST: {(meta['test_accuracy'] * 100):.2f}%
   ({meta['test_correct']}/{meta['test_total']} correct,
   trained on {meta['train_size']} examples, {meta['epochs']} epochs).
   Canvas-equivalent (bbox-transformed) test accuracy:
   {(meta['canvas_accuracy'] * 100):.2f}% ({meta['canvas_correct']}/{meta['test_total']}).
   Plain data, no code: demo/digit.js does the forward pass.
*/
const DIGIT_MODEL_INFO = {{
  testAccuracy: {meta['test_accuracy']:.4f},
  testCorrect: {meta['test_correct']},
  testTotal: {meta['test_total']},
  canvasAccuracy: {meta['canvas_accuracy']:.4f},
  canvasCorrect: {meta['canvas_correct']},
  trainSize: {meta['train_size']},
  epochs: {meta['epochs']},
  warmStart: {str(meta.get('warm_start', False)).lower()},
  hidden: {meta['hidden']},
  source: "MNIST (storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz)",
  preprocessing: "28x28 -> canvas bbox fit 20x20 + aug (rot +/-10deg, shift +/-2px, scale, dilate/erode) -> 2x2 mean-pool -> 14x14, /255"
}};

const DIGIT_WEIGHTS = {{
  input: 196,
  hidden: {meta['hidden']},
  output: 10,
  W1: {mat(model.W1)},
  b1: {vec(model.b1)},
  W2: {mat(model.W2)},
  b2: {vec(model.b2)}
}};

if (typeof module !== 'undefined' && module.exports) {{
  module.exports = {{ DIGIT_WEIGHTS, DIGIT_MODEL_INFO }};
}}
"""
    with open(path, "w") as f:
        f.write(js)


def _to_uint8(img28_floats):
    return [int(round(max(0.0, min(255.0, v)))) for v in img28_floats]


def _per_digit(model, xs, ys):
    per = {d: [0, 0] for d in range(10)}
    for x, y in zip(xs, ys):
        per[y][1] += 1
        if model.predict(x)[0] == y:
            per[y][0] += 1
    return per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mnist", default=DEFAULT_MNIST)
    ap.add_argument("--train", type=int, default=12000)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--hidden", type=int, default=48)
    ap.add_argument("--test", type=int, default=2000)
    ap.add_argument("--init", default=None,
                    help="Path to a digit_weights.js to warm-start from "
                         "(continues training instead of starting fresh)")
    args = ap.parse_args()

    rng = random.Random(20261202)
    x_train, y_train, x_test, y_test = load_mnist(args.mnist)
    print(f"MNIST loaded: {len(x_train)} train, {len(x_test)} test images")

    print("Augmenting training images (canvas bbox fit + rot/shift/scale/dilate/erode) ...", flush=True)
    train_x, train_y = [], []
    base = list(zip(x_train[: args.train], y_train[: args.train]))
    for i, (im, y) in enumerate(base):
        if rng.random() < 0.8:
            t = canvas_transform(im, rng, jitter=True)
        else:
            t = plain_affine(im, rng)
        train_x.append(downscale_14x14(_to_uint8(t)))
        train_y.append(y)
        if y in (7, 4):  # oversample 7s and 4s: a second, differently
            # augmented copy (4 was the weakest digit after round 1: 65%)
            t2 = canvas_transform(im, rng, jitter=True)
            train_x.append(downscale_14x14(_to_uint8(t2)))
            train_y.append(y)
        if (i + 1) % 3000 == 0:
            print(f"  augmented {i + 1}/{len(base)} ...", flush=True)
    # 300 synthetic 7s from stroke primitives, also canvas-transformed.
    for _ in range(300):
        s7 = synthetic_seven(rng)
        t = canvas_transform(s7, rng, jitter=True)
        train_x.append(downscale_14x14(_to_uint8(t)))
        train_y.append(7)
    print(f"Augmented training set: {len(train_x)} examples "
          f"(incl. {sum(1 for y in train_y if y == 7)} 7s, 300 synthetic)", flush=True)

    model = MLP(196, args.hidden, 10)
    if args.init:
        import subprocess as _sp
        code = ("const w = require(process.argv[1]);"
                "console.log(JSON.stringify(w.DIGIT_WEIGHTS));")
        out = _sp.run(["node", "-e", code, os.path.abspath(args.init)],
                      capture_output=True, text=True, check=True)
        w = json.loads(out.stdout)
        model.W1, model.b1, model.W2, model.b2 = w["W1"], w["b1"], w["W2"], w["b2"]
        print(f"Warm-started from {args.init}", flush=True)
    print(f"Training 196->{args.hidden}->10 MLP on {len(train_x)} examples, "
          f"{args.epochs} epochs, batch 64, lr 0.5 ...", flush=True)
    model.train(train_x, train_y, args.epochs)

    test_y = y_test[: args.test]
    # (a) raw MNIST test, (b) deterministic canvas-equivalent transform,
    # (c) canvas transform + dilation (thick hand-drawn strokes).
    raw_x = [downscale_14x14(im) for im in x_test[: args.test]]
    canvas_x = [downscale_14x14(_to_uint8(canvas_transform(im, rng, jitter=False)))
                for im in x_test[: args.test]]
    thick_x = [downscale_14x14(_to_uint8(_morph(canvas_transform(im, rng, jitter=False), max)))
               for im in x_test[: args.test]]

    def _acc(xs):
        return sum(1 for x, y in zip(xs, test_y) if model.predict(x)[0] == y)

    raw_c, canvas_c, thick_c = _acc(raw_x), _acc(canvas_x), _acc(thick_x)
    print(f"HELD-OUT RAW TEST ACCURACY: {raw_c / len(test_y) * 100:.2f}% ({raw_c}/{len(test_y)})")
    print(f"HELD-OUT CANVAS-EQUIV TEST ACCURACY: {canvas_c / len(test_y) * 100:.2f}% ({canvas_c}/{len(test_y)})")
    print(f"HELD-OUT CANVAS+DILATE TEST ACCURACY: {thick_c / len(test_y) * 100:.2f}% ({thick_c}/{len(test_y)})")
    per = _per_digit(model, canvas_x, test_y)
    print("Canvas-equiv per-digit %: " +
          " ".join(f"{d}:{per[d][0] / per[d][1] * 100:.1f}" for d in range(10)))
    per7 = [model.predict(x)[0] for x, y in zip(canvas_x, test_y) if y == 7]
    from collections import Counter
    print("Canvas-equiv 7s predicted as:", dict(sorted(Counter(per7).items())))

    meta = {
        "hidden": args.hidden,
        "epochs": args.epochs,
        "train_size": len(train_x),
        "test_total": len(test_y),
        "test_correct": raw_c,
        "test_accuracy": raw_c / len(test_y),
        "canvas_correct": canvas_c,
        "canvas_accuracy": canvas_c / len(test_y),
        "warm_start": bool(args.init),
        "source": "MNIST (storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz)",
        "preprocessing": "28x28 -> canvas bbox fit 20x20 + aug -> 2x2 mean-pool -> 14x14, /255",
    }
    out_js = os.path.join(DEMO_DIR, "digit_weights.js")
    export_js(model, meta, out_js)
    print(f"Weights exported to {out_js} ({os.path.getsize(out_js)} bytes)")

    check = {"vectors": []}
    for i in range(20):
        pred, probs = model.predict(raw_x[i])
        check["vectors"].append({
            "label": test_y[i],
            "input": [round(v, 6) for v in raw_x[i]],
            "python_pred": pred,
            "python_probs": [round(p, 6) for p in probs],
        })
    check_path = os.path.join(HERE, "digit_check_vectors.json")
    with open(check_path, "w") as f:
        json.dump(check, f)
    print(f"Check vectors written to {check_path}")

    # Vectors for tools/verify_all_digits.js: first 5 test images of each
    # class as RAW 28x28 uint8 pixels (the JS script applies the canvas
    # bbox pipeline itself), so the JS-side transform is genuinely tested.
    by_class = {d: [] for d in range(10)}
    for im, y in zip(x_test, y_test):
        if len(by_class[y]) < 5:
            by_class[y].append(im)
        if all(len(v) >= 5 for v in by_class.values()):
            break
    all_digits = {"vectors": []}
    for d in range(10):
        for im in by_class[d]:
            all_digits["vectors"].append({"label": d, "pixels28": im})
    vec_path = os.path.join(HERE, "digit_all_digits_vectors.json")
    with open(vec_path, "w") as f:
        json.dump(all_digits, f)
    print(f"All-digits vectors written to {vec_path} "
          f"({len(all_digits['vectors'])} vectors)")
    print("Done. Verify with: node tools/verify_digit_model.js && node tools/verify_all_digits.js")


if __name__ == "__main__":
    sys.exit(main())
