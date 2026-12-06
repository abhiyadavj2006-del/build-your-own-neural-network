# GAN v4 (DCGAN) — run log

## 2026-12-06 ~15:30 IST — v4 built
- New: `src/gan_v4.py` (BatchedConv2D via im2col + C matmul, Upsample2D,
  Generator4/Discriminator4/GANv4), `benchmarks/run_gan_v4.py` (per-epoch
  checkpointing, resume, CNN eval), `tests/test_gan_v4.py` (6 tests).
- Grad checks caught TWO real bugs before any training:
  1. Generator backward had leaky/upsample in the wrong order
     (gradients silently truncated -> IndexError).
  2. `forward_cache` fed conv3 the RAW conv2 output instead of the
     leaky-activated output (forward/backward mismatch, caught by the
     full-generator dL/dz finite-difference check, err was 1.32).
  After fixes: all 6 tests green, generator dL/dz max err 1.2e-08.
- Speed: 118 ms/sample (3.76 s/batch of 32). C matmul backend confirmed.

## 2026-12-06 ~15:40 IST — PILOT (2000 images, 3 epochs, batch 32)
- Losses: D 0.6725 -> 0.6537 -> 0.6641; G 0.6980 -> 0.6870 -> 0.6990.
  Balanced throughout -- NO discriminator dominance (v1: D 0.47/G 1.0,
  v2: D 0.44/G 1.73). First time a GAN in this repo stayed balanced.
- Eval (200 fakes): D mean P(real) real 0.544 / fake 0.491; fake called
  real 45%, real called real 72%. Cosine fake 0.622 vs real 0.720
  (diverse; v1 was 0.912 collapsed).
- CNN recognizer: hist {2:37, 3:7, 4:39, 5:4, 6:5, 7:1, 8:105, 9:2},
  mean top-1 conf 0.652. Skewed to 8 -- same "blobs read as 8" pattern
  as v2 (74/200). NOT digits yet.
- Visual (examples/gan_v4_samples.txt): localized high-contrast ink
  blobs with structure -- NOT uniform static/checkerboard noise like
  v1, NOT digits yet. Real signal, not success.
- Decision: SCALE UP. DCGAN/MNIST normally needs ~10 epochs on full
  60k. Pilot used 1/30 of the data and 3 epochs.
- Files: benchmarks/gan_v4_results.json, examples/gan_v4_samples.txt,
  data/gan_v4_model.json (pilot weights, LOCAL ONLY -- blobs, not useful).

## 2026-12-06 ~15:47 IST — FULL RUN launched
- 60,000 images, 10 epochs, batch 32, lr 2e-4, beta1 0.5, label
  smoothing 0.1. Est ~19.7h at 0.118 s/sample-epoch. Per-epoch
  checkpoint: data/gan_v4_checkpoint.json (resume-safe).
- Mid-run evals from the checkpoint (load + CNN score + ASCII) after
  epochs ~4-5; stop early if digits appear and hold.

## 2026-12-06 ~16:01 IST — push BLOCKED (approval expired)
- v4 code + pilot results + README update ready to push (7 files,
  ~127 KB, one batch; remote head verified a7c8dffa, README base
  verified no-divergence, all 6 new paths confirmed absent remotely).
- `github push-files` returned approval_expired
  (approval_id connector-attempt-a449764906acd48ca45a509714e086c66fa99...):
  the egress approval timed out, NOTHING was pushed. The approval
  card may still be available -- Boss needs to approve it in the main
  chat, then the push can be retried. Do NOT retry blindly.
- Full test suite green (430/430) BEFORE the push attempt.
