# GAN v2 notes — experiment record (status updated 2026-12-21)

> **Status 2026-12-21 (current truth; baaki file 2026-12-04 ka
> record hai, history, 21 Dec sudhaar chhod kar):** integration is DONE —
> README carries the GAN v2 row, `load("gan-v2")` exists in the
> registry, and the live GAN demo has since moved on to the
> conditional GAN v6 (readable digits; v6 numbers: critic 99.0%
> (198/200, teaching-to-test caveat — critic training me tha),
> independent fresh-1000 MLP 97.0% / CNN 96.2%; poora record
> README me hai), so v2 is a
> documented negative result, not the demo model. Re-verified from
> the saved weights on 2026-12-21 (`tools/verify_gan_v2.py
> --results benchmarks/gan_v2_results.json --control`, exit 0):
> D(real) 0.982174 exact match, D(fake) 0.976514 (verify draw;
> results json me 0.975373), fool rate 1.000 (degenerate caveat
> below), cosine 0.694 vs 0.720 real, largest class 8 at 74/200
> (37%), mean confidence 0.638 (cosine/conf verify draw; dusra
> draw 0.654, conf 0.655), control 189/200 = 94.5% on
> real digits.
> Registry sanity in a copy containing only `src/*.py` +
> `data/gan_v2_model.json`: `load("gan-v2")` OK, generate 8×784.
> Repo status: `src/gan_v2.py`,
> `data/gan_v2_model.json` (9.64 MB, 9,636,829 bytes),
> `tools/verify_gan_v2.py` and this file ship in this repo
> (`src/gan_v2.py` is also required by gan-v3/v4/v5/v6
> imports). Registry 14/15 wala daawa sach hai:
> `src/nn.py` + `src/gan_v2.py` + `data/gan_v2_model.json` teeno
> repo me hain (see
> `benchmarks/registry_sweep_pushready_2026-12-21.md`). DO NOT PUSH: `data/gan_v2_checkpoint.json` (30,223,582 bytes) and
> `benchmarks/gan_v2_experiments/` (394,881,542 bytes of
> checkpoints) — local
> only, resume not recommended (see verdict below).
>
> Original 2026-12-04 header follows (history; jahan aaj ki sthiti
> alag hai wahan 21 Dec 2026 ka sudhaar joda hai). This file is the
> record of the v2 work; the README text below is the old
> pre-integration draft and is SUPERSEDED (integration ho chuka hai —
> asal row README me hai, draft dobara apply mat karo). The generator
> forward pass is UNCHANGED from v1 (100 → 256 LeakyReLU(0.2) → 784
> tanh, same seeds/init), so the `demo/gan.js` of that time ported it
> exactly — no `demo/gan_v2.js` was needed then. The discriminator
> DID change (minibatch features), so even that old JS could not
> D-score v2 weights: its `loadWeights` validated the discriminator's
> fc2 as (1 × hidden) and a v2 file has (1 × hidden+B); generation
> from v2 weights worked in the old JS, D-scoring did not. Aaj ka
> `demo/gan.js` GAN v6 conditional DCGAN hai: uska `loadWeights`
> sirf `gan-v6-weights-v1` format leta hai, isliye v2 weights reject
> ho jaate hain (fc2 wali jaanch ab hai hi nahi).

## What v2 is

`src/gan_v2.py` — a batched re-implementation of the vanilla GAN plus
two architectural fixes, pure Python stdlib (plus the project's own
optional C matmul kernel, `src/accel/`):

- **Batched training.** A whole mini-batch is one flat matrix, so
  every dense op is a single matmul through the C kernel (zero-copy
  `array('d')` handoff; `fastmath` fallback when the kernel is absent).
  Measured: 18–47 ms/sample vs ~500 ms/sample for the per-sample v1 —
  a ~10.6–27.8× speedup (~500 ke andaaz par: 500/47 ≈ 10.6,
  500/18 ≈ 27.8), which is what makes a full-60k run possible at all.
- **Minibatch discrimination** (Salimans et al., 2016): the
  discriminator sees, per sample, how similar it is to every other
  sample in the batch (`o_b(x_i) = Σ_j exp(-‖M_b(x_i) − M_b(x_j)‖₁)`
  over a learned projection `M = h·T`, 8 kernels × dim 5). A generator
  emitting one image over and over is caught immediately.
- **Minibatch standard deviation** (Karras et al., 2017): the cheap
  cousin — mean per-feature stddev across the batch as one extra
  discriminator feature.
- **Feature matching** (Salimans et al., 2016): generator loss gains
  `λ·‖E[h(x_real)] − E[h(x_fake)]‖²` on the discriminator's hidden
  activations.

All new backward paths are gradient-checked against central finite
differences in `tests/test_gan_v2.py` (max error ~1e-10), the batched
forward matches v1 for the same seed (purana naap 1e-15 likha tha;
aaj ka test sirf 1e-9 tolerance / `places=9` tak jaanchta hai, isliye
1e-15 wala number aaj ke test se verify NAHI hota), and checkpoint
resume is bit-identical (weights + Adam moments + rng state).

## Small experiments (2,000 images × 3 epochs, batch 64, config-B balance)

Config-B balance throughout: g_steps 3, label smoothing 0.1,
lr_g 3e-4, lr_d 1e-4, seed 42. Evaluation: the project's CNN digit
recognizer (`data/cnn_digit_model.json`, control 94.5% on 200 real
test images through the same pipeline) over 200 generated images,
plus mean pairwise cosine similarity (real digits: 0.720).

| exp | config | D loss | G loss | D(real) | D(fake) | fool | cos gen | CNN top class (of 200) |
|-----|--------|--------|--------|---------|---------|------|---------|------------------------|
| E0 | none (control) | 1.57 | 0.10 | 0.862 | 0.941 | 1.00 | 0.953 | 2: 187 (94%), conf 0.54 |
| E1 | MD | 0.76 | 0.65 | 0.987 | 0.828 | 1.00 | **0.605** | 8: 135 (68%), conf 0.48 |
| E2 | MD + FM λ=1.0 | 0.51 | 1.36 | 0.967 | 0.910 | 1.00 | 0.853 | 8: 199 (100%), conf 0.60 |
| E3 | stddev + FM λ=1.0 | 0.64 | 0.96 | 0.498 | 0.439 | 0.21 | 0.932 | 8: 200 (100%), conf 0.70 |
| E4 | MD+stddev + FM λ=1.0 | 0.51 | 1.36 | 0.966 | 0.909 | 1.00 | 0.853 | 8: 199 (100%), conf 0.60 |
| E5 | MD + FM λ=0.1 | 0.77 | 0.74 | 0.940 | 0.836 | 1.00 | 0.785 | 8: 197 (98.5%), conf 0.59 |
| E6 | MD, 6 epochs | 0.77 | 0.69 | 0.947 | 0.932 | 1.00 | 0.588 | 8: 199 (100%), conf 0.70 |
| E7 | MD, lr_d 5e-5 (halved) | 1.21 | 0.24 | 0.997 | 0.932 | 1.00 | 0.597 | 2: 114 (57%) + 8: 86 (43%), conf 0.44 |

Readings:

- **Minibatch discrimination works** (E1 vs E0): identical-output
  collapse is gone — cosine 0.953 → 0.605 (below real digits' 0.720,
  i.e. more varied than real digits) and the CNN's single-class share
  falls 94% → 68%. The samples are still noise, not digits, at this
  scale — but the collapse mechanism is fixed.
- **Feature matching hurts** (E2, E4, E5 vs E1): at λ=1.0 AND at
  λ=0.1 it pulls the generator toward the *average* real feature
  vector, and the easiest way to match a mean is to emit the average
  digit — a blurry 8. Cosine goes back up (0.85) and the CNN reads
  199/200 as 8. Dropped for the full run.
- **Minibatch stddev + FM is the worst** (E3): fool rate 0.21, D at
  chance on reals (0.498) — the stddev scalar lets D trivially reject
  collapsed fakes while unbalancing the game.
- **More epochs at small scale do not help** (E6 vs E1): 6 epochs of
  MD still converge to 8-blobs, now with higher CNN confidence
  (0.70). The mean-digit attractor is a small-data effect — or a
  capacity effect. The full run is the test that distinguishes them.
- **Halving lr_d flips the failure, it does not fix it** (E7, resume
  worker 2026-12-04): lr_d 1e-4 → 5e-5 gives D loss 1.21 (D cannot
  learn) and G loss 0.24 (G fools D trivially); the samples are pure
  unstructured speckle across the whole frame, CNN reads only 2 and 8
  (114/86 of 200, conf 0.44). The balance window is narrow and neither
  side of it produces digits at this capacity — us samay ka next
  lever architectural tha (deeper/wider generator, or a conditional
  GAN), not learning-rate tuning. (Conditional lever baad me v3–v6
  me aazmaya gaya; v6 readable digits deta hai — upar status dekho.)

Pace probe (MD alone, 6,000 images, 1 epoch): batch 128 → 32
ms/sample (~32 min per full 60k epoch); batch 256 → 43 ms/sample
(~43 min/epoch). MD's pairwise loop costs O(batch²) per step, so
larger batches are slower per epoch, not faster. Batch 128 chosen.

## Full run — STOPPED at epoch 6 of 12 (resume worker, 2026-12-04)

Config: MD alone (`--md-mode md --fm-lambda 0.0`), full MNIST
60,000, 12 epochs planned, batch 128, config-B balance, seed 42.
Command: `benchmarks/gan_v2_experiments/run_full.sh`
(checkpoint after every epoch → `data/gan_v2_checkpoint.json`).

> **Note (21 Dec 2026, `--overwrite-shipped` guard):** upar wali
> command us samay ki hai, jaisi chali thi. Ab ye script shipped
> destinations par likhti hai (`data/gan_v2_model.json` — upar wala
> epoch-6-of-12 stopped shipped model — `data/gan_v2_checkpoint.json`,
> `benchmarks/gan_v2_results.json`, `examples/gan_v2_samples.txt`,
> `benchmarks/gan_v2.log`), isliye command jaisi likhi hai waisi
> (bina flag) chalane par script WARNING ke saath exit 2 dekar ruk
> jayegi aur kuch nahi chalegi/likhegi — ye kharabi nahi,
> jaan-boojh kar rakhi rok hai taaki shipped file galti se
> overwrite na ho. Asal me wahi shipped file badalni ho tabhi
> jaanboojh kar chalao:
> `bash benchmarks/gan_v2_experiments/run_full.sh --overwrite-shipped`

The VM/runtime restarted mid-run after epoch 6; the resume worker
verified the checkpoint loads cleanly, evaluated the epoch-6
generator immediately, and STOPPED the run instead of burning ~3.5 h
on epochs 7–12.

- sec/epoch (measured): 1837–2310 s (mean ~2032 s, ~34 min/epoch)
- ms/sample (measured): 31–38, mean 33.9 ms/sample (banked 12,194 s / 360,000 images)
- D loss per epoch: 1.0327, 0.7420, 0.6111, 0.4829, 0.4562, 0.4397
- G loss per epoch: 1.1135, 0.8192, 1.0520, 1.4864, 1.6836, 1.7304
- FM loss: 0.0000 throughout (FM off)
- D(real) / D(fake) / fool rate: 0.982 / 0.977 / 1.000 (D(fake)
  rounded hai; verify draw 0.976514, results json me 0.975373 —
  0.977 ka asal draw record me labelled NAHI hai) — BUT see the
  caveat below; single-sample discrimination makes the MD features
  degenerate (batch of 1), so this fool rate overstates fooling and
  is not a trustworthy signal for MD models. The same caveat applies
  to the E0–E7 fool rates in the table above.
- mean pairwise cosine, generated vs real: 0.694 vs 0.720 (first eval
  draw; a second draw gave 0.654 — both close to real digits, no
  collapse; for comparison E0 collapsed at 0.953)
- CNN recognizer on 200 generated images (pehla eval draw):
  0:8, 1:2, 2:35, 3:11, 4:33, 5:10, 6:8, 7:1, 8:74, 9:18 —
  largest class 8 at 74/200 (37%), mean top-1 confidence 0.638.
  Dusre draw par conf 0.655 tha aur log kehta hai top class 8
  dono draws me 74/200 tha; par "identical histogram" NAHI kaha
  ja sakta — `benchmarks/gan_v2_results.json` ka histogram alag
  hai (0:4, 1:4, 2:30, 3:18, 4:35, 5:10, 6:4, 7:4, 8:74, 9:17;
  conf 0.655, cosine 0.654 ke saath), aur record se tay NAHI hota
  ki json wala dusra draw hai ya koi aur draw. Far less collapsed
  than E1/E6 (68–100% on one class) but still far from real
  digits (~10% per class, ~0.97 conf).
- Visual samples (`examples/gan_v2_samples.txt`, 16 more in
  `benchmarks/gan_v2_experiments/epoch6_samples.txt`): blobby,
  noisy shapes with no recognizable digit, plus a systematic
  artifact — bright speckles at fixed positions (top-right corner,
  bottom-left edge) in nearly every sample regardless of noise.
- Verdict (real digits or not): **NO. Negative result.** The loss
  trend (D falling, G rising monotonically for 4 straight epochs)
  says the discriminator was dominating and the game was getting
  worse, not better; E6 had already shown more epochs do not help
  at small scale, and E7 showed lr tuning only flips the failure
  mode. Final weights/results/samples are saved to the v2 files
  only (`data/gan_v2_model.json`, `benchmarks/gan_v2_results.json`,
  `examples/gan_v2_samples.txt`); the checkpoint is preserved at
  `data/gan_v2_checkpoint.json` so the run could in principle be
  resumed, but the evidence says not to.
- Next lever (us samay ka nishkarsh, historical): a deeper/wider
  generator (100 → 256 → 512 → 784) or a conditional GAN — dono
  generator forward pass badalte aur us samay `demo/gan_v2.js`
  port chahiye hota. Learning-rate/balance tuning us samay
  exhausted maani gayi (E7). Baad me conditional GAN v3–v6 me
  aazmaya gaya aur v6 readable digits deta hai (upar status).

## Files

- `src/gan_v2.py` — batched GAN v2 (MD / stddev / FM, C-accelerated)
- `benchmarks/run_gan_v2.py` — resumable driver (v2 outputs only;
  refuses protected v1 paths)
- `tools/verify_gan_v2.py` — independent re-verification from saved
  weights: D metrics, cosine diversity, CNN digit-recognizer scoring
- `tests/test_gan_v2.py` — 20 tests (gradient checks, v1 equivalence,
  save/load, bit-identical resume, save guards, JS compatibility)
- `data/gan_v2_model.json` — full-run weights, STOPPED at epoch 6 of 12
  (negative result; D dominance)
- `data/gan_v2_checkpoint.json` — full-run resume checkpoint, epoch 6,
  12,194 s banked (preserved; resume not recommended — see verdict)
- `benchmarks/gan_v2_results.json` — full-run results, epoch 6, stopped
- `benchmarks/gan_v2.log` — per-epoch log, epochs 1–6 + stop line
- `examples/gan_v2_samples.txt` — full-run ASCII samples (epoch 6)
- `docs/gan_v2_notes.md` — yehi file (v2 experiment record)
- `demo/gan.js` — aaj GAN v6 conditional DCGAN hai; v2 weights
  reject karta hai (upar header dekho)
- `benchmarks/gan_v2_experiments/` — small-experiment + pace-probe
  artifacts (E0–E7, pace_bs128/256) and the sweep/probe/full scripts,
  plus `eval_checkpoint.py`, `finalize_epoch6.py`, `epoch6_samples.txt`
- Khatra note (21 Dec 2026): `finalize_epoch6.py` (upar wale
  experiments folder me) shipped v2 files overwrite karta hai
  (`data/gan_v2_model.json`, `examples/gan_v2_samples.txt`,
  `benchmarks/gan_v2_results.json`) aur `benchmarks/gan_v2.log` me
  append karta hai; round 286 ke baad bina `--overwrite-shipped`
  flag ke wo exit 2 dekar ruk jaata hai. Use import mat karo —
  import par guard NAHI chalta, top-level kaam shipped files likh
  sakta hai.

## README text for the later integration step (SUPERSEDED / historical — integration ho chuka hai, dobara apply mat karo)

Ye section 2026-12-04 ka pre-integration draft hai. Integration ho
chuka hai aur asal GAN v2 row README me hai; draft ke number asal
row se alag hain (draft cosine 0.694 / conf 0.638, asal row cosine
0.654 / conf 0.655), isliye is draft ko dobara apply karne se README
ke number peeche chale jayenge. Neeche ka draft sirf history ke liye
rakha hai. Us samay ka instruction tha: Replace the Vanilla GAN row
in the "Generative models" table with:

> | **GAN v2** (`src/gan_v2.py`, `benchmarks/run_gan_v2.py`) | Generator 100 → 256 → 784, Discriminator 784 → 256 → [minibatch features] → 1, **438,809 params**, Adam lr_g 3e-4 / lr_d 1e-4, g_steps 3, label smoothing 0.1, minibatch discrimination (8 kernels × dim 5), 6 epochs on the FULL 60,000 MNIST images (~3.4 h training, 33.9 ms/sample) | D loss **0.44**, G loss **1.73**, D(real) **0.982**, D(fake) **0.977** — **100% of generated images fool the discriminator** (but see the caveat: single-sample D-scoring makes the minibatch features degenerate, so this overstates fooling). Mean pairwise cosine similarity **0.694** (real digits 0.720). CNN digit recognizer on 200 generated images: **largest class 8 at 74/200 (37%), mean confidence 0.638** — spread across all 10 classes but no recognizable digits. Verdict: **negative — no real digits; the run was stopped at epoch 6 of 12 because the discriminator was dominating (D loss 1.03 → 0.44 while G loss 0.82 → 1.73) and the samples are blobby noise**. Minibatch discrimination fixed the identical-output collapse (cosine 0.953 → 0.694) but did not produce digits. Batched + C-accelerated (33.9 ms/sample vs ~500 ms/sample for v1). Re-verified from the saved weights (`tools/verify_gan_v2.py`: D(real) exact). Sample images are saved as ASCII art in `examples/gan_v2_samples.txt`. The generator is unchanged from v1, so the `demo/gan.js` of that time ported it; the discriminator's minibatch features meant even that old demo could not D-score v2 weights (aaj ka `demo/gan.js` v6 hai aur v2 weights reject karta hai; see `docs/gan_v2_notes.md`). |

Us samay ka agla kadam tha: update the "What works / what doesn't"
table GAN row and the "Honest limits" section with the same verdict
— ye instruction ab lagu NAHI hai (integration ho chuka hai, aur
README me "Honest limits" naam ka section aaj hai hi nahi). Next
lever wala hissa bhi historical hai: deeper/wider generator
(100 → 256 → 512 → 784) ya conditional GAN, dono ke liye
`demo/gan_v2.js` port chahiye hota; conditional GAN baad me v3–v6
me aazmaya gaya aur v6 readable digits deta hai (upar status
dekho). Learning-rate tuning is exhausted as a lever: halving lr_d
(E7) only flipped the failure to G-dominance with pure-noise
samples.
