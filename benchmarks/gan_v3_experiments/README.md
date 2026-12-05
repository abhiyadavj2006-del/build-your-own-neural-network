# GAN v3 small experiments (E1–E12) — summary

Conditional GAN on MNIST (src/gan_v3.py), all small runs: 5,000 train
images, batch 128, Adam lr_g 3e-4 / lr_d 1e-4, label smoothing 0.1,
seed 42. Evaluator: the project's CNN digit recognizer
(data/cnn_digit_model.json, 96.87% raw / 97.02% canvas; control on
real test images through the same pipeline: 94.5%). Chance conditional
accuracy is 10%. Cosine: real digits 0.720 (lower = more diverse).

| exp | config | D | G | CLS(D) | CLS(G) | clsAcc | cos | condAcc | topShare |
|-----|--------|---|---|--------|--------|--------|-----|---------|----------|
| E1  | none, g3 | 1.88 | 0.06 | – | – | – | 0.97 | 0.10 | 1.00 |
| E2  | stddev, g3 | 1.88 | 0.06 | – | – | – | 0.97 | 0.10 | 1.00 |
| E3  | md, g3 | 2.40 | 0.07 | – | – | – | 0.43 | 0.10 | 0.85 |
| E4  | md, g1 | 1.06 | 0.79 | – | – | – | 0.40 | 0.10 | 0.84 |
| E5  | md, g1, label_scale 5 | 1.07 | 0.81 | – | – | – | 0.41 | 0.07 | 0.76 |
| E6  | md, g1, label_scale 10 | 1.28 | 0.83 | – | – | – | 0.33 | 0.03 | 0.56 |
| E7  | md, g1, AC-GAN λ1 | 0.53 | 1.94 | 0.56 | 2.29 | 0.90 | 0.51 | 0.07 | 0.51 |
| E8  | md, g1, AC-GAN λ3 | 0.69 | 1.43 | 0.46 | 1.75 | 0.90 | 0.50 | 0.07 | 0.56 |
| E9  | md, g2, AC-GAN λ3 | 1.35 | 0.48 | 0.48 | 0.42 | 0.90 | 0.48 | 0.11 | 0.64 |
| E10 | md, g3, AC-GAN λ3 | 1.67 | 0.25 | 0.49 | 0.24 | 0.90 | 0.52 | 0.12 | 0.79 |
| E11 | md, g1, AC-GAN λ3, deep G 512×512 | 1.58 | 0.45 | 0.48 | 0.35 | 0.89 | 0.66 | 0.10 | 0.63 |
| E12 | md, g2, AC-GAN λ3, deep G 512×512 | 2.17 | 0.12 | 0.48 | 0.08 | 0.89 | 0.58 | 0.12 | 0.71 |

CLS(D) = classifier CE on real images (chance ln 10 ≈ 2.30);
CLS(G) = classifier CE on fakes vs requested label. clsAcc =
classifier-head accuracy on 200 real test images. condAcc = CNN
conditional accuracy (200 samples, 20 per requested digit).
topShare = largest predicted-class share (10% = label respected).

## What was tried, in order

1. **Plain conditional GAN (E1–E2).** One-hot label concatenated
   to G (z+y) and D (image+y). Failed: G collapsed to one image
   (cos 0.97), D completely fooled (D loss 1.88, G loss 0.06).
2. **Minibatch discrimination (E3–E4).** Fixed diversity
   (cos 0.97 → 0.40) and balanced the game at g_steps=1
   (D 1.06 / G 0.79), but samples stayed blobby noise and the
   conditional accuracy stayed at chance. Diagnosis: D never
   learned to use its label input — D(real, true label) and
   D(real, wrong label) were both 0.989 — so G got no label signal.
3. **Label scale (E5–E6).** One-hot magnitude 5×/10× (at init the
   same-noise/different-label output difference grows 0.18 → 0.71).
   Made it worse (condAcc 6.5% / 2.5%).
4. **AC-GAN head (E7–E10).** Auxiliary 10-way classifier on D's
   hidden features, label-blind by construction (it reads a
   zero-label hidden pass, so it cannot cheat by reading the
   requested label from its input), own Adam lr 1e-3. The head
   WORKS: 89–90% on real test images, CLS(D) 1.9 → 0.46. But G
   only learns to fool the weak head adversarially: CLS(G) falls
   (E8: 2.32 → 1.75; E10: → 0.24) while the independent CNN stays
   at 7–12%. D/G balance was swept (g_steps 1/2/3): D-dominant at
   g1, G-winning at g2/g3 — neither draws digits.
5. **Deeper/wider generator (E11–E12).** G 110 → 512 → 512 → 784
   (was 110 → 256 → 784). Even better at fooling D's head
   (CLS(G) 0.35 / 0.08) and still chance on the CNN (10% / 12%).
   Samples are scattered-dot speckle, not strokes; the CNN reads
   almost everything as "2" or "8" (E12 histogram: 137× "2",
   63× "8", nothing else).

## Verdict: NEGATIVE

Neither lever produces recognisable digits. The best CNN
conditional accuracy across 12 experiments is 12.0% (E12, chance
10%; ±2% sampling noise on 200 samples), independently re-verified
with tools/verify_gan_v3.py (11.5% on a fresh noise draw, D(real)
exact match, control 94.5%). The proxy metric (CLS(G)) improves
steadily while the real metric (CNN condAcc) stays flat — the
signature of adversarial fooling of D's weak classifier, not of
digits emerging. A full run was NOT done: there is no winning
setup, and the flat CNN trend vs improving CLS(G) predicts a full
run would only produce a better adversarial fooler.

## Files

Per experiment: `<name>.json` (results), `<name>.txt` (ASCII
samples), `<name>.log` (per-epoch losses), `<name>_weights.json`
(generator+discriminator+classifier weights, gan-weights-v3),
`<name>_ckpt.json` (resumable checkpoint). Total ~544 MB, mostly
checkpoints. No full-run files exist (no data/gan_v3_model.json,
no benchmarks/gan_v3_results.json) — no full run was attempted.
No shipped v1/v2 file was touched; demo/gan.html still serves v1
(no demo/gan_v3.js was built, since nothing draws digits).

## What would be needed next (not attempted)

A different generator family (convolutional — the project's CNN
proves conv features work on MNIST, an MLP generator does not
learn strokes here) or a different training signal (e.g. a frozen
pretrained recognizer as critic, with a held-out evaluator to keep
the metric honest). Both are bigger changes than this job's two
levers.
