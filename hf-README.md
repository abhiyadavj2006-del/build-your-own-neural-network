---
tags:
- gan
- mnist
- image-generation
language:
- en
---

# Vanilla GAN on MNIST — from scratch (pure Python stdlib)

A vanilla GAN (Goodfellow et al., 2014) trained from scratch in pure Python
(standard library only — no NumPy, no PyTorch), part of the
[build-your-own-neural-network](https://github.com/abhiyadavj2006-del/build-your-own-neural-network)
project.

## Model

- Generator: 100 (latent) → 256 (LeakyReLU) → 784 (tanh) — 227,344 params
- Discriminator: 784 → 256 (LeakyReLU) → 1 (sigmoid) — 201,217 params
- Total: 428,561 params

## Training

- 12 epochs on 2,000 MNIST images (seed 42, batch 32)
- Balance knobs that fixed the original collapse: generator steps 3 per
  discriminator step, label smoothing 0.1, lr_g 3e-4 / lr_d 1e-4
- Training took ~2 h 40 m on a single CPU thread

## Results (measured, re-verified from these weights)

| Metric | Value |
| --- | --- |
| Final D loss / G loss | 0.7329 / 0.6973 (near equilibrium, ln 2 ≈ 0.693) |
| D(real) mean P(real) | 0.816 (99% of real images called real) |
| D(fake) mean P(real) | 0.685 |
| Generated images fooling D | 85% (re-verified 86% on a fresh noise draw) |

## Honest caveat

The training metrics are fixed, but the samples are mode-collapsed bright-noise
textures — no recognisable digit. Fooling the discriminator is not the same as
learning digits. The next step is architectural (minibatch discrimination /
feature matching), not more training. See `gan_results.json` for the full
record, including the 3-config search that picked these balance knobs.

## Files

- `README.md` — this model card
- `gan_model.json` — trained weights (architecture + config + weights, 9.4 MB)
- `gan_final.json` — full final-run results
- `gan_results.json` — complete results record (all runs, verification)
- `gan_samples_final.txt` — generated samples as ASCII art
- `gan_final_checkpoint.json` — training checkpoint (29.5 MB, resume state)
- `gan_A_weights.json` — config A weights (9.4 MB)
- `gan_B_weights.json` — config B weights, the winning config (9.4 MB)
- `gan_baseline_weights.json` — baseline config weights (9.4 MB)

## Try it in your browser

Live demo (no install): https://abhiyadavj2006-del.github.io/build-your-own-neural-network/demo/gan.html — it fetches these weights from this repo and generates samples in your browser. The page states the honest caveat: the generator is mode-collapsed and draws noise, not digits.

## Verify

Clone the GitHub repo and run `python3 tools/verify_gan.py` with this file at
`data/gan_model.json`. It re-scores D(real), D(fake) and the fool rate from
the saved weights.
