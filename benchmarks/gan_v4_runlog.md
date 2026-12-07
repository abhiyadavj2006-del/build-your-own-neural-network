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

## 2026-12-06 ~19:35 IST — ANOMALY: epoch-1 checkpoint discriminator collapsed
- Mid-run eval script smoke test (benchmarks/eval_gan_v4_checkpoint.py,
  new) on the epoch-1 checkpoint: D(real) mean 0.000009, D(fake)
  0.000006 (logits ~-13), although recorded epoch-1 losses are healthy
  (D 0.6337, G 0.9131; the collapsed D would imply D 9.87, G 16.08).
- Generator is fine: structured blobs, cosine fake 0.579 vs real 0.720,
  CNN recognizer reads 8s (7/20, conf 0.78).
- Ruled out: stale BatchedDense _WT cache (verified WT()==transpose(W));
  batch-size artifact (bsz=32 train path also collapsed, logits -13.6);
  save/load round-trip (bit-identical on a fresh model); pilot weights
  load healthy (D(real) 0.59).
- Collapse self-heals within 3 D-steps on the loaded model (batch loss
  6.12 -> 3.27 -> 0.91; D(real) 0.83 after). Root cause not yet
  established. Practical impact small: the resumed run recovers in its
  first batches. Verdict point: epoch-2 loss line (~20:50 IST) -- if
  D ~0.6-0.8 the run is healthy; if D >> 1, stop and investigate.
- Files: benchmarks/gan_v4_midrun_ep1.json,
  examples/gan_v4_midrun_ep1.txt (D numbers there reflect the collapsed
  D, faithfully measured -- not an eval-script bug).

## 2026-12-06 ~21:55 IST — epoch 2 done: D 0.5795, G 1.6994 (D pulling ahead)
- Epoch 2 finished just before the 3rd VM restart; checkpoint saved
  (epochs_done=2). D improved 0.6337 -> 0.5795 (healthy), but G JUMPED
  0.9131 -> 1.6994: D now rejects ~82% of fakes (p_fake ~0.18). Pilot
  was balanced (D ~0.66, G ~0.69). This is the v1/v2 D-dominance
  pattern starting. One epoch is not a verdict -- watch epoch 3: if G
  keeps climbing past ~2 while D keeps falling, the run is dying the
  same way and the lever is frozen-recognizer critic (planned) or
  G-steps > D-steps; if G falls back toward ~1.0, it was the
  post-collapse recovery transient (epoch-1 checkpoint D was collapsed,
  recovered in epoch 2's first batches).
- VM restarted 3rd time (~16:25 UTC). /etc WIPED (service unit +
  canary gone): the VM is REPLACED, not rebooted -- the systemd unit
  only survives plain reboots, so it is reinstalled on every manual
  resume as belt-and-braces. Training resumed from epoch-2 checkpoint
  (PID 1886, ~16:26 UTC). Epoch 3 due ~23:56 IST.

## 2026-12-07 ~01:28 IST — epoch 3 done: D 0.5509, G 1.3412 (recovering)
- Epoch 3 finished minutes before the 5th VM restart; checkpoint saved
  (epochs_done=3). D 0.6337 -> 0.5795 -> 0.5509 (steady, healthy).
  G 0.9131 -> 1.6994 -> 1.3412: CAME DOWN from the epoch-2 spike --
  NOT a runaway D-dominance spiral. Consistent with the epoch-2 spike
  being the post-collapse recovery transient (epoch-1 checkpoint D was
  collapsed; it recovered in epoch 2's first batches). Run is alive;
  balance improving, still not at pilot balance (D ~0.66, G ~0.69).
  Mid-run eval after epoch 4 (~03:28 IST) will check recognisability.
- 5th VM restart ~19:57 UTC; /etc wiped again; resumed from epoch-3
  checkpoint (PID 1897, 19:58 UTC), service + canary reinstalled.
  Restart times so far (UTC): ~13:18, ~14:21, ~16:25, ~18:00, ~19:57.

## 2026-12-07 ~03:40 IST — epoch 4 done: D 0.5289, G 1.4305 + mid-run eval
- Epoch 4: D 0.6337 -> 0.5795 -> 0.5509 -> 0.5289; G 0.9131 -> 1.6994
  -> 1.3412 -> 1.4305 (stable ~1.4 after the spike, not spiralling).
- MID-RUN EVAL (epoch-4 checkpoint, eval_n=200):
  D(real)=0.7015, D(fake)=0.6086, 74.5% of fakes called real,
  cosine fake 0.6758 vs real 0.7202 (diverse, no mode collapse),
  CNN recognizer hist 4:52, 8:40, 9:32, 7:19, 2:14 (spread, no
  single-class collapse), mean top-1 conf 0.762.
  ASCII samples (examples/gan_v4_midrun_ep4.txt): structured ink
  strokes -- loops, diagonals, parallel bars -- clearly beyond v1
  noise and pilot blobs, but NO sample is unambiguously a digit a
  human would confidently read. Verdict: progress, not success.
  Run continues to epoch 10; next eval ~epoch 7-8.
- D ANOMALY, investigated (diagnostics in benchmarks/):
  * eval D (0.70/0.61) implies losses D 0.75 / G 0.46, but recorded
    epoch-4 losses are D 0.53 / G 1.43. The gap is REAL (confirmed on
    a 20+20 subset: D(real)=0.6575, D(fake)=0.6345).
  * _WT cache: clean (None right after load, WT()==transpose(W)).
  * Batch consistency: generate == generate_batch, discriminate ==
    batched forward, maxdiff 0.0 -- batched/single paths identical.
  * Self-heal test: 3 D-steps on the loaded model did NOT heal this
    time (unlike epoch 1): D(real) 0.66 -> 0.30 -> 0.36 -> 0.55,
    D(fake) 0.63 -> 0.28 -> 0.33 -> 0.50; outputs move in lockstep,
    gap stays ~0.04; batch D losses 0.81/0.75/0.66 vs recorded mean
    0.53. The D's outputs are bias-dominated: the fc layer sees
    little real-vs-fake signal in the conv features.
  * Conclusion: the recorded per-epoch losses OVERSTATE D's strength
    at the checkpoint -- D weakens within each epoch (epoch 1:
    catastrophic collapse; epoch 4: moderate). Mechanism still
    unknown. PRACTICAL RULE: judge the run by the eval (D outputs,
    CNN hist, ASCII), not the loss curve. If epochs 7-10 still show
    no digits, the next lever is the frozen digit-CNN critic.
  * Files: benchmarks/diag_d_rest_state.py, benchmarks/diag_d_rest_state.log,
    benchmarks/diag_batch_consistency.py, benchmarks/gan_v4_midrun_ep4.json.
- 6th VM restart ~22:16 UTC; resumed from epoch-4 checkpoint
  (PID 2395, 22:20 UTC), service + canary reinstalled. Epoch 5 due
  ~05:50 IST. Restart times (UTC): ~13:18, ~14:21, ~16:25, ~18:00,
  ~19:57, ~22:16.

## 2026-12-07 ~13:15 IST — ROOT CAUSE FOUND + FIXED: stale _WT cache (v4 STOPPED at epoch 7)
- Epoch-7 mid-run eval: D(real)=0.1167, D(fake)=0.1335 (D rejects 98%
  of REAL images; at epoch 4 it accepted 70%/61% -- the checkpoint D
  swings wildly while the recorded losses stay ~0.55/1.35). Samples
  still structured strokes, no clear digits. CNN hist 2:40, 4:37,
  8:37, conf 0.793.
- ROOT CAUSE: BatchedDense caches W transposed (_WT) on first forward;
  BatchedAdam.step updates W IN PLACE and never invalidates the cache;
  the v4 training path NEVER called mark_dirty() (grep: zero hits in
  src/gan_v4.py / benchmarks/run_gan_v4.py; Discriminator4/Generator4
  did not even have a mark_dirty method -- v2/v3 DO call it after
  every Adam step). So both fc layers' forwards used the transpose of
  their INITIAL weights for the whole run. Recorded losses were
  computed with the frozen-init fc (moderate, stable); the checkpoint
  saves the TRUE (garbage-trained, forward/backward-mismatched) W,
  which is what every eval measured. BatchedConv2D has no weight cache
  (only an input im2col cache, rebuilt each forward), so the convs
  DID learn -- hence strokes, not digits. The grad checks never
  caught it: forward then backward once, no Adam step in between.
- DECISION: v4 full run STOPPED at epoch 7 (PID 1786 killed; checkpoint
  preserved, resume-able). The 7 epochs are contaminated by the
  mismatch -- not worth finishing. Next: fix + pilot.
- FIX (src/gan_v4.py): mark_dirty() added to Generator4,
  Discriminator4 (iterating layers) and a no-op to BatchedConv2D;
  _train_discriminator_batch calls self.discriminator.mark_dirty()
  after opt_d.step; _train_generator_batch calls
  self.generator.mark_dirty() after opt_g.step.
- REGRESSION TEST (tests/test_gan_v4_stale_cache.py, 3 tests, 0.56s):
  BatchedDense cache contract + fc-forward-must-move-after-a-step
  for both D and G (fixed fc input, so conv learning cannot mask the
  bug). NEGATIVE CONTROL verified: with the two mark_dirty CALLS
  removed, 2/3 tests fail; with the fix, 3/3 pass. (An end-to-end
  D-separation test on random noise was tried and dropped -- 1 epoch
  on 64 random images separates by only 0.018, too weak/flaky for
  the suite; real-MNIST separation is the pilot eval's job.)
- NEXT: fixed pilot (2,000 images, 3 epochs, ~12 min) + eval. If the
  pilot's eval D separates real/fake and samples improve clearly vs
  the old pilot, launch a FRESH full run (10 epochs, 60k) -- the old
  weights are contaminated, resume is not the right call.

## 2026-12-07 ~13:47 IST — FIXED PILOT: bug is gone (losses track the checkpoint exactly)
- Fixed pilot (2,000 images, 3 epochs, 709s): D 0.6441 -> 0.6018 ->
  0.6382; G 0.6649 -> 0.7233 -> 0.8038. Balanced, no collapse.
- VALIDATION: eval on the pilot checkpoint gives D(real)=0.4824,
  D(fake)=0.4236, which implies D loss 0.637 and G loss 0.859 --
  vs recorded D 0.6382 / G 0.8038. THE GAP IS GONE (broken run:
  implied D 0.75 vs recorded 0.53 at ep4; implied D ~1.04 vs 0.56
  at ep7). The fc layers now learn; the recorded losses are honest.
- Pilot sample quality (3 epochs, 2k images -- too small/short to
  judge the full run): D separates weakly (gap 0.06), cosine fake
  0.7849 vs real 0.7202 (mode-narrowed), CNN hist 8:111, 4:50 of 200,
  conf 0.623; ASCII samples are noisier/more diffuse than the broken
  run's clean strokes (the frozen fc1 had produced a fixed 7x7 layout
  -- an artifact, not learning). The pilot answers "is training
  honest now" (YES, decisively) and "does it crash/diverge" (NO).
  Whether the fixed setup makes digits is a full-run question.
- Files: benchmarks/gan_v4_results_fixed_pilot.json,
  benchmarks/gan_v4_midrun_ep3.json,
  examples/gan_v4_midrun_ep3.txt, examples/gan_v4_samples_fixed_pilot.txt,
  data/gan_v4_checkpoint_fixed_pilot.json. (Pilot overwrote
  data/gan_v4_model.json with its own weights; the broken ep7 run's
  state lives in data/gan_v4_checkpoint.json, untouched.)
- PLAN: GPT size-compare (500 steps, cosine) first, then letters
  continuation + Words re-eval, then the combined push tonight;
  FRESH full GAN run launches after the push prep (old ep7 checkpoint
  moved aside first so it cannot resume contaminated weights).

## Fresh full run (post stale-cache fix) — launched 2026-12-07 12:03 UTC (17:33 IST)
- Contaminated ep7 state moved aside first: data/gan_v4_checkpoint.json ->
  data/gan_v4_checkpoint_ep7_broken.json (11.6 MB, preserved, NEVER resumed);
  pilot weights data/gan_v4_model.json -> data/gan_v4_model_fixed_pilot.json.
  Old logs archived: benchmarks/gan_v4_full.log -> *_broken_run.log,
  benchmarks/gan_v4.log -> gan_v4_broken_run.log.
- Fresh run: PID 5401, `python3 -u benchmarks/run_gan_v4.py --train-n 60000
  --epochs 10 --batch-size 32 --cnn-eval`, log benchmarks/gan_v4_full.log.
  Header confirms FRESH start (no RESUMED line), seed 42, 170,594 params.
  Systemd service reinstalled + enabled (auto-resume on next VM restart;
  manual process is the live one -- do NOT start the service while it runs).
- Expected ~20 h + restart losses (~120 min/epoch). Judge by the EVAL
  (D outputs, CNN hist, ASCII), not the loss curve -- the broken run
  taught that. Mid-run evals planned at epochs ~4-5 and ~7-8.
