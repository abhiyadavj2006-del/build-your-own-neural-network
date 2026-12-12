#!/usr/bin/env python3
"""Export the GAN v6 FULL weights to demo JS weights.

Reads data/gan_v6_full_model.json (format gan-v6-weights-v1: the
conditional DCGAN generator z(100)+one-hot(10) -> Dense 1568 ->
32x7x7 -> upsample -> Conv 32->16 -> upsample -> Conv 16->8 ->
Conv 8->1 tanh, plus the strided-conv discriminator), trained on
the FULL 60,000-image MNIST set for 10 epochs with per-class
feature matching on the frozen digit CNN (src/gan_v6.py;
benchmarks/gan_v6_full_results.json). Writes
demo/gan_v6_weights.js in the same flat layout, floats rounded to
6 decimals (the letter-specialist export pattern), so
demo/gan.js loadWeights() validates it exactly like the JSON.

Verified results (quoted in GAN_V6_INFO and on the demo page):
conditional accuracy 198/200 = 99.0% on the frozen training
critic; independent classifiers that never saw the training
objective score fresh 1,000 samples at MLP 97.0% / CNN 96.2%
(benchmarks/gan_v6_independent_eval.json). Samples are readable
digits, thicker/noisier than real MNIST -- not clean MNIST.

Pure Python standard library only. Run from the repo root:

    python3 tools/export_gan_v6_weights.py
"""

import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "data", "gan_v6_full_model.json")
DST = os.path.join(ROOT, "demo", "gan_v6_weights.js")

INFO = {
    "model": "GAN v6 (DCGAN + per-class feature matching)",
    "format": "gan-v6-weights-v1",
    "latentDim": 100,
    "nClasses": 10,
    "generatorParams": 179905,
    "discriminatorParams": 6369,
    "totalParams": 186274,
    "trainImages": 60000,
    "epochs": 10,
    "conditionalAccuracyCritic": 0.990,
    "conditionalCorrectCritic": "198/200",
    "independentMlpAccuracy": 0.970,
    "independentCnnAccuracy": 0.962,
    "independentSamples": 1000,
    "source": "data/gan_v6_full_model.json "
              "(benchmarks/gan_v6_full_results.json, "
              "benchmarks/gan_v6_independent_eval.json)",
}

HEADER = """/* gan_v6_weights.js -- weights for the GAN v6 demo
   (demo/gan.html). Conditional DCGAN generator
   z(100)+one-hot(10) -> Dense 1568 (LeakyReLU 0.2) -> 32x7x7 ->
   upsample -> Conv 32->16 -> upsample -> Conv 16->8 -> Conv 8->1
   (tanh), plus the strided-conv discriminator (Conv 1->16 s2 ->
   Conv 16->32 s2 -> Dense 1568->1 sigmoid). 186,274 parameters.
   Trained from scratch in pure Python (src/gan_v6.py) on the
   FULL 60,000-image MNIST set, 10 epochs, with per-class feature
   matching on the frozen digit CNN's 64-dim hidden features.
   Conditional accuracy 198/200 = 99.0% on that training critic;
   independent classifiers (never used in training) score fresh
   1,000 samples at MLP 97.0% / CNN 96.2%. Readable digits,
   thicker and noisier than real MNIST -- not clean MNIST.
   Exported from data/gan_v6_full_model.json by
   tools/export_gan_v6_weights.py (floats rounded to 6 decimals).
   Plain data, no code: demo/gan.js does the forward pass.
*/
"""


def fmt(x):
    """6-decimal float, trailing zeros trimmed (letter-export style)."""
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


def main():
    with open(SRC) as f:
        data = json.load(f)
    if data.get("format") != "gan-v6-weights-v1":
        raise SystemExit(f"{SRC}: unknown format {data.get('format')!r}")
    gen, disc = data["generator"], data["discriminator"]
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
        % (data["latent_dim"], data["n_classes"], fmt(data["alpha"]),
           layer(gen["fc1"]), layer(gen["conv1"]),
           layer(gen["conv2"]), layer(gen["conv3"]),
           layer(disc["conv1"]), layer(disc["conv2"]),
           layer(disc["fc"])))

    with open(DST, "w") as f:
        f.write(HEADER)
        f.write("const GAN_V6_INFO = ")
        f.write(json.dumps(INFO, indent=2))
        f.write(";\n\nconst GAN_V6_WEIGHTS = ")
        f.write(weights)
        f.write(";\n\n")
        f.write('if (typeof module !== "undefined" && module.exports) {\n')
        f.write("  module.exports = { GAN_V6_INFO, GAN_V6_WEIGHTS };\n")
        f.write("}\n")
    print(f"wrote {DST} ({os.path.getsize(DST):,} bytes, "
          f"{counts['generator'] + counts['discriminator']:,} params)")


if __name__ == "__main__":
    main()
