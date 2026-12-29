#!/usr/bin/env python3
"""Export the GAN soup (alpha 0.5) weights to demo JS weights.

The soup is NOT a new training run: it is the plain average
0.5 * v6 + 0.5 * ep17, where v6 is data/gan_v6_full_model.json
(the shipped GAN v6) and ep17 is
data/gan_v7_teeno_2026-12-24_ep17_model.json (an epoch-17 snapshot
of the 24-25 Dec 2026 continuation training, whose final model
missed its bar). Averaged weights live locally in
data/gan_soup_alpha05_model.json; this script rebuilds that average
from the two source files and writes demo/gan_soup_weights.js in
the same flat layout as demo/gan_v6_weights.js (floats rounded to
6 decimals), so demo/gan.js loadWeights() validates it exactly
like the v6 JSON. demo/gan_v6_weights.js stays in the repo as the
record/fallback.

Verified results (benchmarks/gan_soup_pilot_2026-12-28.md, bar
written before eval): fresh 1,000 samples, seed 20261213,
independent classifiers score the soup MLP 975/1000 (97.5%) /
CNN 965/1000 (96.5%) vs v6 970/962, with smaller stroke gaps
(ink +0.0062 vs +0.0113, stroke +0.0583 vs +0.0836). A fresh-seed
check (20261226) kept the same direction. Margins are small (a
few points on 1,000 samples) -- "pakka behtar" ka daava nahi hai.
The v6 training-critic number (198/200 = 99.0%) belongs to v6,
not to the soup, and is not claimed for it.

Pure Python standard library only. Run from the repo root:

    python3 tools/export_gan_soup_weights.py --overwrite-shipped

WARNING: ye SHIPPED demo/gan_soup_weights.js overwrite karega.
Isliye bina --overwrite-shipped flag ke ye script kuch nahi
likhti.
"""

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_V6 = os.path.join(ROOT, "data", "gan_v6_full_model.json")
SRC_EP17 = os.path.join(
    ROOT, "data", "gan_v7_teeno_2026-12-24_ep17_model.json")
DST = os.path.join(ROOT, "demo", "gan_soup_weights.js")
ALPHA = 0.5

INFO = {
    "model": "GAN soup alpha 0.5 (average of v6 and ep17 weights; "
             "no new training)",
    "format": "gan-v6-weights-v1",
    "latentDim": 100,
    "nClasses": 10,
    "generatorParams": 179905,
    "discriminatorParams": 6369,
    "totalParams": 186274,
    "soupAlpha": 0.5,
    "independentMlpAccuracy": 0.975,
    "independentCnnAccuracy": 0.965,
    "independentSamples": 1000,
    "v6IndependentMlpAccuracy": 0.970,
    "v6IndependentCnnAccuracy": 0.962,
    "source": "0.5 * data/gan_v6_full_model.json + 0.5 * "
              "data/gan_v7_teeno_2026-12-24_ep17_model.json "
              "(benchmarks/gan_soup_pilot_2026-12-28.md)",
}

HEADER = """/* gan_soup_weights.js -- weights for the GAN demo
   (demo/gan.html). This is a weight average ("model soup"),
   not a new training run: 0.5 * GAN v6 + 0.5 * ep17, where
   ep17 is an epoch-17 snapshot of the Dec 24-25 2026
   continuation training. Same conditional DCGAN shape as v6:
   z(100)+one-hot(10) -> Dense 1568 (LeakyReLU 0.2) -> 32x7x7 ->
   upsample -> Conv 32->16 -> upsample -> Conv 16->8 -> Conv 8->1
   (tanh), plus the strided-conv discriminator. 186,274
   parameters. Fresh 1,000 samples (seed 20261213) scored by
   independent classifiers: MLP 97.5% / CNN 96.5%, vs v6
   97.0% / 96.2%, with stroke closer to real MNIST (ink gap
   +0.0062 vs +0.0113, stroke gap +0.0583 vs +0.0836). Margins
   are small; a fresh-seed check kept the same direction.
   benchmarks/gan_soup_pilot_2026-12-28.md has the bar, both
   seeds and the caveats. demo/gan_v6_weights.js remains in
   the repo as the v6 record/fallback.
   Exported by tools/export_gan_soup_weights.py (floats rounded
   to 6 decimals). Plain data, no code: demo/gan.js does the
   forward pass.
*/
"""


def fmt(x):
    """6-decimal float, trailing zeros trimmed (v6 export style)."""
    s = f"{x:.6f}"
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    if s in ("-0", ""):
        s = "0"
    return s


def flat(values):
    return "[" + ",".join(fmt(v) for v in values) + "]"


def layer(saved):
    return '{"W":%s,"b":%s}' % (flat(saved["W"]), flat(saved["b"]))


def average(a, b):
    if isinstance(a, dict):
        return {k: average(a[k], b[k]) for k in a}
    if isinstance(a, list):
        return [average(x, y) for x, y in zip(a, b)]
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return (1.0 - ALPHA) * a + ALPHA * b
    return a


def main():
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        print(__doc__.strip())
        return
    if sys.argv[1:] not in ([], ["--overwrite-shipped"]):
        print(f"usage: python3 {sys.argv[0]} --overwrite-shipped  "
              f"(only that flag; got: {' '.join(sys.argv[1:])})",
              file=sys.stderr)
        raise SystemExit(2)
    if "--overwrite-shipped" not in sys.argv[1:]:
        print(
            "WARNING: ye script SHIPPED demo/gan_soup_weights.js "
            "overwrite karega.\n"
            "Agar sach me overwrite karna hai to saaf taur par "
            "--overwrite-shipped flag ke saath chalao.\n"
            "Bina flag: kuch nahi padha/likha gaya.",
            file=sys.stderr)
        raise SystemExit(2)
    with open(SRC_V6, encoding="utf-8") as f:
        v6 = json.load(f)
    with open(SRC_EP17, encoding="utf-8") as f:
        ep17 = json.load(f)
    for name, data in (("v6", v6), ("ep17", ep17)):
        if data.get("format") != "gan-v6-weights-v1":
            raise SystemExit(
                f"{name}: unknown format {data.get('format')!r}")
    gen = average(v6["generator"], ep17["generator"])
    disc = average(v6["discriminator"], ep17["discriminator"])
    counts = {
        "generator": sum(len(gen[k]["W"]) + len(gen[k]["b"])
                         for k in ("fc1", "conv1", "conv2", "conv3")),
        "discriminator": sum(len(disc[k]["W"]) + len(disc[k]["b"])
                             for k in ("conv1", "conv2", "fc")),
    }
    assert counts["generator"] == INFO["generatorParams"], counts
    assert counts["discriminator"] == INFO["discriminatorParams"], counts

    weights = (
        '{"format":"gan-v6-weights-v1"'
        ',"latent_dim":%d,"n_classes":%d,"alpha":%s'
        ',"generator":{"fc1":%s,"conv1":%s,"conv2":%s,"conv3":%s}'
        ',"discriminator":{"conv1":%s,"conv2":%s,"fc":%s}}'
        % (v6["latent_dim"], v6["n_classes"], fmt(v6["alpha"]),
           layer(gen["fc1"]), layer(gen["conv1"]),
           layer(gen["conv2"]), layer(gen["conv3"]),
           layer(disc["conv1"]), layer(disc["conv2"]),
           layer(disc["fc"])))

    with open(DST, "w", encoding="utf-8", newline="\n") as f:
        f.write(HEADER)
        f.write("const GAN_SOUP_INFO = ")
        f.write(json.dumps(INFO, indent=2))
        f.write(";\n\nconst GAN_SOUP_WEIGHTS = ")
        f.write(weights)
        f.write(";\n\n")
        f.write('if (typeof module !== "undefined" && module.exports) {\n')
        f.write("  module.exports = { GAN_SOUP_INFO, GAN_SOUP_WEIGHTS };\n")
        f.write("}\n")
    print(f"wrote {DST} ({os.path.getsize(DST):,} bytes, "
          f"{counts['generator'] + counts['discriminator']:,} params)")


if __name__ == "__main__":
    main()
