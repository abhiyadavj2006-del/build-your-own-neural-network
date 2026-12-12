# GAN v6 FULL run — feature matching at full scale: 99.0% conditional accuracy, readable digits — 2026-12-12

Local work only. Nothing pushed to GitHub, nothing uploaded to Hugging
Face, no live-demo change, no v4 file modified. Boss approved on
2026-12-12 00:37 IST ("Aage karo") after the medium pilot hit 70.5%.

## Config (same mechanism as the medium pilot, full scale)

60,000 images (medium: 10,000), 10 epochs (medium: 5), batch 32,
seed 42, --cnn-eval, lr_g 2e-4, lr_d 1e-4 (diagD balance point),
beta1 0.5, label smoothing 0.1, fm_weight 0.25, CE critic OFF.
Loss: BCE(fool D) + 0.25 * MSE(64-dim hidden features(fake), class
centroid of the target digit), centroids from all 60,000 images
(counts 5421–6742 per class, min pairwise centroid distance 6.469
vs medium 6.339).

## Run history — 10 VM restarts, zero lost work

- Launched 2026-12-11 19:10 UTC (00:40 IST Dec 12). Tests 7/7
  green before launch (grad checks 7.4e-11, 2.5e-10); quick smoke
  test through the driver passed on /tmp outputs. Critic md5
  recorded before: 72811813408bae3a6f672d5cc0218456.
- A monitor script (benchmarks/gan_v6_full_monitor.sh) relaunched
  the training with identical args whenever it died; the driver
  resumed bit-identically from the mid-epoch checkpoint each time
  (verified after every restart: batches_done advanced past the
  pre-restart value, never reset).
- Restarts killed the run at: epoch 1 batch ~150, epoch 1 batch
  ~1450, epoch 3 batch ~800, epoch 4 batch ~700, epoch 5 batch
  ~900, epoch 6 batch ~400, epoch 7 batch ~1000, epoch 8 batch
  ~150, epoch 9 batch ~200, epoch 10 batch ~1250. Twelve launches
  total; no work lost beyond at most the batches since the last
  mid-save (≤50 batches, re-done identically).
- Finished 2026-12-12 17:57 UTC (23:27 IST). Total wall ≈ 22h47m
  including all restarts and resume gaps. NOTE: results JSON says
  training_time_seconds 2476 — that is only the final segment (the
  same driver quirk as the medium run: checkpoints store
  train_seconds 0.0 during training, so each resume resets the
  counter). True wall time is ~22.8h as above.

## Results — full run vs medium pilot vs v6 pilot vs diagD

| metric | v6 FULL (60k, 10 ep) | v6 medium (10k, 5 ep) | v6 pilot (2k, 3 ep) | diagD |
|---|---|---|---|---|
| D losses / epoch | 0.669, 0.653, 0.651, 0.658, 0.663, 0.669, 0.667, 0.669, 0.669, 0.669 | 0.655, 0.668, 0.676, 0.673, 0.672 | 0.672, 0.634, 0.640 | 0.681, 0.672, 0.683 |
| G losses / epoch | 0.797, 0.852, 0.859, 0.853, 0.847, 0.841, 0.844, 0.842, 0.840, 0.839 | 0.691, 0.808, 0.810, 0.822, 0.823 | 0.661, 0.644, 0.665 | 0.648, 0.614, 0.667 |
| FM MSE / epoch | 0.973, 0.528, 0.470, 0.486, 0.487, 0.485, 0.463, 0.474, 0.461, **0.444** | 1.653, 1.097, 0.908, 0.780, 0.720 | 1.953, 1.799, 1.668 | — |
| D mean P(real) real / fake | 0.455 / 0.431 | 0.458 / 0.442 | 0.574 / 0.504 | 0.505 / 0.495 |
| fraction fake called real | 0.095 | 0.03 | 0.57 | 0.40 |
| fraction real called real | 0.22 | 0.07 | 0.97 | 0.57 |
| mean pairwise cosine fake / real | 0.673 / 0.720 | 0.746 / 0.720 | 0.617 / 0.720 | 0.727 / 0.720 |
| CNN hist, 200 fakes | 0:23, 1:16, 2:14, 3:21, 4:24, 5:17, 6:22, 7:22, 8:20, 9:21 | 8:44, 3:32, 4:24, 7:22, 2:19, 0:18, 9:15, 5:14, 6:7, 1:5 | 8:136, 4:30, 2:23 | 8:123, 4:39, 2:20 |
| CNN mean top-1 conf | **0.947** | 0.839 | 0.657 | 0.640 |
| conditional accuracy (frozen critic) | **198/200 = 99.0%** | 141/200 = 70.5% | 33/200 = 16.5% | 18/200 = 9.0% |
| per-digit conditional | 0:1.00, 1:1.00, 2:1.00, 3:1.00, 4:1.00, 5:0.95, 6:1.00, 7:1.00, 8:1.00, 9:0.95 | 3:0.95, 0:0.90, 8:0.90, 4:0.85, 7:0.85, 5:0.80, 2:0.65, 6:0.60, 9:0.35, 1:0.20 | 8:0.90, 2:0.35, 5:0.15 | 8:0.55, 2:0.30 |
| conditional mean top-1 conf | 0.979 | 0.842 | — | — |
| critic weights unchanged | true (md5 72811813408bae3a6f672d5cc0218456, before = after) | true | true | — |

## Visual verdict (all 20 ASCII samples inspected by eye)

**All 20 samples are readable as their target digit without the
label.** Both 0s are clear closed loops; both 1s vertical strokes
(one with a bottom flag); both 2s arc + diagonal + base; both 3s
two lobes; both 4s diagonal + vertical + crossbar; both 5s top
bar + bottom curve; both 6s descending stroke into a bottom loop;
both 7s top bar + diagonal; both 8s two stacked loops; both 9s
top loop + descending stroke. The medium pilot had ~15–17/20 with
the right topology and visible noise; the full run is 20/20.

They are still NOT clean MNIST: strokes are thicker than real
MNIST, a few samples have heavy/filled regions (sample 1's bottom,
sample 8's top) or stray marks. Honest claim: "readable digits,
thicker and noisier than real MNIST" — a clear step beyond the
medium pilot's "recognisable but noisy".

## Two honest caveats (do not skip these)

1. **99.0% is still partly "teaching to the test".** The
   conditional eval uses the SAME frozen critic whose 64-dim
   features the FM term optimises, so a generator trained to match
   the critic's features is expected to score near-perfectly on
   that critic. The independent corroboration is strong this time,
   though: the canvas-pipeline CNN histogram is now balanced
   across all 10 digits (14–24 each, no dominant class; medium had
   8 at 44/200 and 1 at 5/200) with mean confidence 0.947, and
   the human-eye verdict is 20/20 readable. The fake cosine (0.673)
   is below the real cosine (0.720), so there is no mode collapse
   hiding behind the score. The signal is real and large; 99.0%
   still overstates true digit accuracy — an independent classifier
   that never saw the FM objective would be the cleanest check.
2. **The discriminator stayed collapsed.** D's mean P(real) is
   0.455 on real images and 0.431 on fakes; only 22% of REAL
   images are called real (up from the medium's 7%, but still a
   non-discriminator). D outputs ~0.45 for almost everything. The
   digit-identity signal came entirely from the FM/critic term,
   NOT from adversarial realism. It did not matter for the result
   — FM carried everything — but this is not a GAN success story;
   it is a feature-matching success story with a passenger D.

## Open questions from the medium pilot — answered

- **Does conditional accuracy climb toward 85%+ or plateau near
  70%?** It climbed far past 85%: 70.5% → **99.0%** (on the
  training critic; see caveat 1). No plateau at 70%.
- **Do 1 (0.20) and 9 (0.35) catch up?** Yes, completely:
  1 → 1.00, 9 → 0.95. Every digit is at 0.95+.
- **Do samples get cleaner?** Yes: 20/20 readable (medium
  ~15–17/20 right topology), though still thicker/noisier than
  real MNIST.
- **Does D stay collapsed, and does it matter?** D stayed
  collapsed (P(real) 0.455/0.431). It did not matter — the FM
  term alone produced the digits.

FM MSE note: it fell fast (0.973 → 0.470 in 3 epochs), plateaued
around 0.46–0.49 for epochs 4–9, then dropped to 0.444 in epoch
10. The conditional accuracy presumably saturated well before the
FM MSE stopped moving — matching the critic's feature centroids
closely enough was reached early; the remaining epochs refined
readability/confidence (CNN conf 0.947 vs medium 0.839).

## Limits honored

Local only — no push, no HF upload, no demo change, no v4
modification. Pilot files untouched (Dec 10 14:44), medium files
untouched (Dec 11 07:19). Critic weights bit-identical (md5
verified before = after). Stdlib only. No further scaling started;
any next step (demo replacement, HF upload, independent-classifier
eval) needs Boss's approval.

## Files (new, local only)

- `benchmarks/gan_v6_full_results.json` — full results
- `examples/gan_v6_full_samples.txt` — 20 ASCII samples + real MNIST sample
- `data/gan_v6_full_model.json` — final weights (local only, 4.0 MB)
- `data/gan_v6_full_checkpoint.json` — final epoch-10 checkpoint
- Logs: `benchmarks/gan_v6_full.log` (per-epoch lines),
  `benchmarks/gan_v6_full_full.log` (full stdout),
  `benchmarks/gan_v6_full_monitor.log` (restart history)
- `benchmarks/gan_v6_full_monitor.sh` — relaunch watchdog used
- This summary: `benchmarks/gan_v6_full_summary.md`
