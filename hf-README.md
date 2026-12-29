---
license: mit
tags:
- gan
- mnist
- image-generation
- conditional-generation
- feature-matching
language:
- en
---

# GAN on MNIST — from scratch (Python, no ML libraries)

GANs trained from scratch in Python (standard library only — no
NumPy, no PyTorch; the v2/v6 training runs used the project's
optional hand-written C matmul accelerator, recorded as
`matmul_backend: "c"` in their results JSONs, with a pure-Python
fallback), part of the
[build-your-own-neural-network](https://github.com/abhiyadavj2006-del/build-your-own-neural-network)
project. Live project: https://abhiyadav.cv/ — GAN demo:
https://abhiyadav.cv/demo/gan.html

Dataset credit: MNIST — LeCun, Cortes and Burges.

License scope: the MIT license declared above covers this project's
own code and, where it applies, its trained weights — it does not
relicense the MNIST dataset. MNIST stays under whatever terms its
creators set, so check the original MNIST source before reusing the
data itself (including for commercial use).

## GAN soup alpha 0.5 (latest — what the live demo runs, 29 Dec 2026)

Weight averaging ("model soup"), **no new training**: the v6 weights
below and an epoch-17 snapshot of a later cleaner-digit run (which on
its own did not beat v6) were averaged 50/50.

Measured on a fresh 1,000 generated samples with the same independent
classifiers used for v6 (never used in training):

| Metric | Soup alpha 0.5 | v6 |
| --- | --- | --- |
| Independent MLP | **975/1,000 = 97.5%** | 970/1,000 = 97.0% |
| Independent CNN | **965/1,000 = 96.5%** | 962/1,000 = 96.2% |
| Ink gap vs real MNIST | +0.0062 | +0.0113 |
| Stroke gap vs real MNIST | +0.0583 | +0.0836 |

Honest caveat: the margins over v6 are small (a handful of samples in
1,000), so this is "slightly better on this measure, strokes a bit
closer to real", not a proven large improvement. No critic score is
claimed for the soup. Full pilot record: `gan_soup_pilot_2026-12-28.md`.

Soup files:

- `gan_soup_alpha05_model.json` — averaged weights (4,041,604 bytes)
- `gan_soup_pilot_2026-12-28.md` — pilot protocol, bar and numbers

The live demo (https://abhiyadav.cv/demo/gan.html) runs this soup
since 29 Dec 2026 from JS weights shipped in the GitHub repo
(`demo/gan_soup_weights.js`); the old v6 JS weights stay in the repo
as record/fallback.

## GAN v6 (readable digits)

Per-class **feature matching** against a frozen pretrained digit CNN:
the generator loss is BCE(fool D) + 0.25 × MSE(64-dim hidden features
of the fake image, mean feature centroid of the target digit class).
The generator is conditional (latent z=100 + one-hot target digit).

- Generator + discriminator: 179,905 + 6,369 = **186,274 params**
- Training: full MNIST, **60,000 images, 10 epochs**, batch 32, seed 42, lr_g 2e-4 / lr_d 1e-4, fm_weight 0.25
- Wall time ≈ 22 h 47 m including restart/resume gaps (10 machine
  restarts, resumed from checkpoints; the results JSON's
  `training_time_seconds` 2,476 is only the final segment)

### Results (measured)

| Metric | Value |
| --- | --- |
| Conditional accuracy, frozen training critic | **198/200 = 99.0%** |
| Conditional accuracy, independent MLP (fresh 1,000 samples) | **970/1,000 = 97.0%** |
| Conditional accuracy, independent CNN (fresh 1,000 samples) | **962/1,000 = 96.2%** |
| Per-digit conditional accuracy (critic) | 0.95–1.00 for every digit |
| Feature-matching MSE | 0.973 → 0.444 |
| Samples readable by eye | 20/20 |

### Honest caveats

- The 99.0% figure is measured on the same frozen critic whose
  features the feature-matching loss optimises, so it overstates true
  quality. The independent classifiers above (never used in training)
  put it at ~96–97%. For scale, on the first 1,000 real MNIST test
  images those same classifiers score MLP 964/1,000 and CNN 984/1,000.
- Samples are readable digits, but strokes are **thicker and noisier
  than real MNIST** — not clean MNIST quality.
- The discriminator collapsed (P(real) ≈ 0.455 real / 0.431 fake);
  the digit signal came from the feature-matching term, not from
  adversarial realism.

### v6 files (this staging package)

- `README.md` — this model card
- `gan_v6_full_model.json` — trained weights (4,041,022 bytes = 4.04 MB)
- `gan_v6_full_results.json` — full training results record
- `gan_v6_independent_eval.json` — independent-classifier evaluation
- `gan_v6_full_samples.txt` — generated samples as ASCII art

Note: gan_v6_independent_eval.json references the local training checkpoint (not in this package) for its exact-replay protocol; the recorded numbers are readable here, but that replay cannot be re-run from this package alone.

### Project / registry status (29 Dec 2026)

The GitHub project has a 15-model registry (`src/nn.py`). A fresh
clone of GitHub main checked 23 Dec 2026 loaded 14/15 models from
repo files; the one exception is `load("gan")` (v1): download
`gan_model.json` (9.42 MB) from this Hugging Face repo and put it at
`data/gan_model.json`, or retrain. `load("gan-v6")` works from the
browser-demo weights `demo/gan_v6_weights.js` in the repo. The soup
weights above are the demo's current generator; they are not yet a
registry entry.

---

## Earlier versions (v1 / v2 — honest negatives, kept for the record)

(v3–v5 were also tried — all negative, no readable digits — and are
documented in the GitHub repo; only v1/v2 weights are in the earlier
Hugging Face staging set below.)

### GAN v1 (vanilla)

## Model

- Generator: 100 (latent) → 256 (LeakyReLU) → 784 (tanh) — 227,344 params
- Discriminator: 784 → 256 (LeakyReLU) → 1 (sigmoid) — 201,217 params
- Total: 428,561 params

## Training

- 12 epochs on 2,000 MNIST images (seed 42, batch 32)
- Balance knobs that fixed the original collapse: generator steps 3 per
  discriminator step, label smoothing 0.1, lr_g 3e-4 / lr_d 1e-4
- Training took ~2 h 40 m of summed per-epoch time on a shared CPU
  machine (resumed across restarts)

## Results (measured, re-verified from these weights)

| Metric | Value |
| --- | --- |
| Final D loss / G loss | 0.7329 / 0.6973 (near equilibrium, ln 2 ≈ 0.693) |
| D(real) mean P(real) | 0.816 (99% of real images called real) |
| D(fake) mean P(real) | 0.685 (re-verified 0.694 on a fresh noise draw) |
| Generated images fooling D | 85% (re-verified 86% on a fresh noise draw) |

## Honest caveat

The training metrics are fixed, but the samples are mode-collapsed bright-noise
textures — no recognisable digit. Fooling the discriminator is not the same as
learning digits. The next step is architectural (minibatch discrimination /
feature matching), not more training. See `gan_results.json` for the full
record, including the 3-config search that picked these balance knobs.

## Earlier-version files (separate v1/v2 staging set — NOT in this v6 package)

These belong to the earlier v1/v2 upload set and are **not** included
in the local `hf-upload-v6/` staging package, so check they are
present in the target repo before relying on this list:

- `gan_model.json` — v1 trained weights (9,418,990 bytes = 9.42 MB)
- `gan_final.json` — v1 full final-run results
- `gan_results.json` — v1 complete results record (all runs, verification)
- `gan_samples_final.txt` — v1 generated samples as ASCII art
- `gan_v2_model.json` — GAN v2 weights (minibatch discrimination, 9,636,829 bytes = 9.64 MB)
- `gan_v2_results.json` — GAN v2 results record (honest negative, see below)
- `gan_final_checkpoint.json` — v1 training checkpoint (29,464,719 bytes,
  resume state; local `data/` only, not staged in either package)
- `gan_A_weights.json` / `gan_B_weights.json` (winning config) /
  `gan_baseline_weights.json` — v1 config-search weights (~9.4 MB each;
  local `data/` only, not staged in either package)

## GAN v2 (experimental — honest negative result)

Minibatch discrimination was tried as the architectural fix: diversity is fixed (mean pairwise cosine similarity of generated samples 0.654, vs 0.720 for real digits) but the samples are still blobby noise — no recognisable digit. The run was stopped at epoch 6 of 12 because the discriminator dominated (epochs 1–6: D loss 1.03 → 0.44, G loss 1.11 → 1.73; G loss at epoch 2 was 0.82). See `gan_v2_results.json` for the full record. At the time of the v2 upload the live demo still used the v1 weights; v6 (above) supersedes both.

## Try it in your browser

Live demo (no install): https://abhiyadav.cv/demo/gan.html — the page
now runs the **soup alpha 0.5** generator (digit picker, readable
digits with the honest numbers and caveats above) from weights shipped
in the GitHub repo (`demo/gan_soup_weights.js`); it does not fetch
weights from this repo. The v1/v2/v6 weights in this repo are kept as
the honest record.

## Verify / use from Python

The registry push landed in Dec 2026; a fresh clone of GitHub main
checked 23 Dec 2026 loaded 14/15 registry models (only v1 `load("gan")`
needs `gan_model.json` from this repo placed at `data/gan_model.json`).

```python
import sys; sys.path.insert(0, "src")   # in a clone of the GitHub repo
from nn import load
g = load("gan-v6")                    # readable digits, see status note above
images = g.generate(n=8, digit=7)     # 8 x 784, values in [-1, 1]
```

For the v1 numbers: clone the GitHub repo, put `gan_model.json` at
`data/gan_model.json`, and run `python3 tools/verify_gan.py`. It
re-scores D(real), D(fake) and the fool rate from the saved weights.
