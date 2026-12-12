# GAN v5 diagnosis summary — D/G balance + critic term (2026-12-09)

Local work only. Nothing pushed to GitHub, nothing uploaded to Hugging
Face, no live-demo change, no v4 file modified. Boss approved the
diagnosis run at 22:06 IST ("Haan, diagnosis run karo").

## Question

The two v5 pilots (critic_weight 1.0 and 0.25, 2,000 images, 3 epochs,
batch 32, lr_g = lr_d = 2e-4) BOTH diverged the same way: D loss
collapsed (0.56 -> 0.26), G loss exploded (0.72 -> 2.05), fool rate
0.00, conditional accuracy ~11% (chance 10%), samples are noise.
Lowering the critic weight 4x changed nothing, so the weight was not
the destabiliser. Diagnosis, one variable at a time, same pilot
config (2,000 images, 3 epochs, batch 32, seed 42, --cnn-eval):

- **diagA**: lr_d 2e-4 -> 5e-5, critic_weight 1.0 (rebalance D)
- **diagB**: warm-start generator from v4 fixed-pilot weights,
  default lrs 2e-4/2e-4, critic_weight 1.0 (cold start test)
- **diagC**: critic_weight 0.0, lr_d 5e-5 (critic ablation, at the
  balance point found by diagA)

## Results

| metric | v5 pilot 1 (w=1.0) | v5 pilot 2 (w=0.25) | diagA (lr_d 5e-5, w=1.0) | diagB (warm-start) | diagC (w=0, lr_d 5e-5) | v4 pilot (ref) |
|---|---|---|---|---|---|---|
| D losses / epoch | 0.56, 0.44, 0.26 | 0.61, 0.47, 0.31 | 0.66, 0.56, 0.57 | 0.54, 0.27, 0.22 | 0.70, 0.70, 0.71 | 0.64, 0.60, 0.64 |
| G losses / epoch | 0.72, 0.94, 2.05 | 0.65, 0.88, 1.61 | 0.70, 0.70, 0.62 | 1.13, 2.34, 3.18 | 0.65, 0.59, 0.59 | 0.66, 0.72, 0.80 |
| critic CE / epoch | 3.44, 2.82, 2.66 | 3.53, 2.84, 2.83 | 3.41, 2.74, 2.63 | 3.35, 2.50, 2.49 | 0 (off) | — |
| D mean P(real) real / fake | 0.88 / 0.09 | 0.84 / 0.20 | 0.78 / 0.56 | 0.89 / 0.04 | 0.55 / 0.54 | 0.48 / 0.42 |
| fraction fake called real | 0.00 | 0.00 | 1.00 | 0.00 | 1.00 | 0.04 |
| mean pairwise cosine fake / real | 0.897 / 0.721 | 0.689 / 0.721 | 0.781 / 0.721 | 0.999 / 0.721 | 0.569 / 0.721 | 0.785 / 0.721 |
| CNN hist, 200 fakes | 2:91, 8:109 | 8:138, 2:52 | 2:164, 8:36 | spread, conf 0.24 | 8:104, 2:61, 4:27 | 8:111, 4:50 |
| CNN mean top-1 conf | 0.418 | 0.520 | 0.440 | 0.240 | 0.657 | 0.623 |
| conditional accuracy (frozen critic) | 11.5% | 10.5% | 11.0% | 12.5% | 11.0% | — |
| per-digit conditional (best) | 8: 0.95 | 8: 0.75 | 8: 0.95 | 6: 0.40 | 8: 0.60, 2: 0.45 | — |
| training time | ~17.5 min | ~17 min | 1546 s (~26 min) | 1178 s (~20 min) | 730 s (~12 min) | — |
| critic weights unchanged | true | true | true | true | true | — |

Times are slower than the original pilots because two sibling tracks
(GPT readability pilot, Words + weak letters pilot) ran on the same
1.5-CPU cell at the same time.

## Visual verdicts (samples inspected by eye)

- **diagA**: diffuse, low-contrast, full-frame noise — no strokes, no
  loops, no digit shape, identical grey static for every target digit.
  Worse than the v4 pilot's structured blobs. The "8" the critic
  reads 95% of the time is texture, not a digit.
- **diagB**: essentially BLANK frames — total collapse. A couple of
  stray dots in 20 samples. Matches cosine 0.9987 (all samples
  identical) and fool rate 0.00. Worst outcome of any v5 run.
- **diagC**: high-contrast, structured ink strokes with clear
  localized shapes — loop-like blobs, diagonal strokes, a vague
  4-like shape, a two-loop 8-like shape. Best-looking samples of
  any v5 run, and the most diverse (cosine 0.569, below real
  0.721). Still NOT clean readable digits, and still NOT matching
  the target digit (conditional 11% = chance).

## What the diagnosis proves

1. **D/G balance is fixed by lr_d, not by warm-start.** diagA
   (lr_d 5e-5) held D at 0.66 -> 0.56 -> 0.57 and G flat at 0.70 ->
   0.62, fool rate 0.00 -> 1.00. diagB (warm-start, lr_d 2e-4)
   diverged harder than the cold-start pilots (G 3.18, blank
   samples). The divergence is D learning too fast at lr_d 2e-4,
   not G's cold start. Warm-start is dead as a lever — it made
   things worse.
2. **The critic term HURTS the balance.** diagA vs diagC differ in
   exactly one variable (critic_weight 1.0 vs 0.0, same lr_d 5e-5).
   With the critic, D drifts down (0.66 -> 0.57), G stalls (0.70),
   samples are diffuse noise. Without it, D sits dead flat at
   chance (0.70, 0.70, 0.71), G falls (0.65 -> 0.59), samples are
   the most structured and diverse of any v5 run. The critic
   gradient pulls G toward features D easily rejects.
3. **The critic term adds ZERO digit identity.** Conditional
   accuracy is 11.0% in diagA (w=1.0), 11.0% in diagC (w=0),
   11.5%/10.5% in the pilots — all chance (10%). In every run the
   only digit ever "recognised" is 8, regardless of target. The
   critic is fooled by texture, not recognising digits.
4. **lr_d 5e-5 overshoots the other way.** Fool rate 1.00 in both
   diagA and diagC, D P(fake) 0.56 / 0.54 — D is too weak to give G
   a useful signal. The balance point is between 5e-5 and 2e-4,
   probably near 1e-4. Untested (3-variant cap reached).

## Files

- `tools/make_gan_v5_warmstart.py` — builds the warm-start
  checkpoint (v4 pilot G weights into v5; fc1 one-hot rows zeroed
  so G starts exactly as the v4 pilot generator). Verified: loads
  via the driver, fc1 z-rows == v4, one-hot rows 0.0, conv == v4,
  generate(z, target=0) == generate(z, target=7) at init.
- `data/gan_v5_diagB_checkpoint.json` — the warm-start checkpoint
  (epochs_done 0, fresh Adam/RNG).
- diagA: `benchmarks/gan_v5_diagA_results.json`,
  `examples/gan_v5_diagA_samples.txt`, `data/gan_v5_diagA_model.json`,
  `benchmarks/gan_v5_diagA.log`, `benchmarks/gan_v5_diagA_full.log`
- diagB: `benchmarks/gan_v5_diagB_results.json`,
  `examples/gan_v5_diagB_samples.txt`, `data/gan_v5_diagB_model.json`,
  `benchmarks/gan_v5_diagB.log`, `benchmarks/gan_v5_diagB_full.log`
- diagC: `benchmarks/gan_v5_diagC_results.json`,
  `examples/gan_v5_diagC_samples.txt`, `data/gan_v5_diagC_model.json`,
  `benchmarks/gan_v5_diagC.log`, `benchmarks/gan_v5_diagC_full.log`
- Checkpoints: `data/gan_v5_diagA_checkpoint.json`,
  `data/gan_v5_diagB_checkpoint.json` (now 3/3 epochs),
  `data/gan_v5_diagC_checkpoint.json` (+ mid-checkpoint files).

No run died from a VM restart; no resume was needed. All three
variants completed 3/3 epochs. No v4 file was modified; v4 weights
were only read.

## Recommendation

**Drop the v5 critic term as designed — it is falsified.** It
destabilises the generator and contributes nothing to digit
identity. The diagnosis answered the question it was asked.

If Boss wants one more shot at GAN digits, the only grounded next
step is the w=0 config at a middle lr_d (~1e-4, between the too-weak
5e-5 and the too-strong 2e-4) — first as a 3-epoch pilot to find the
balance point, and only then a longer run to see whether strokes
sharpen into digits. But that is speculative: even the healthiest
run (diagC) shows strokes, not digits, and v4's full 10-epoch run
also ended in strokes. There is no evidence in any pilot that more
epochs turn strokes into readable digits. Do not run a full 60k
run on any v5 config without Boss's separate approval.
