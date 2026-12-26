# Three trainings in parallel — summary (24–25 Dec 2026)

**Verdict: all three missed their pre-written bar — NOT MET, NOT MET,
NOT MET. Nothing was shipped.** The live demo still runs the previous
models: GAN v6, the shipped GPT long-run best-val weights, and the old
letter/word wrapper. The new weights from this round are kept locally
only (listed at the end); they are not in the demo and were not
uploaded anywhere.

On 24 Dec 2026 three remaining trainings were run in parallel, each
with its success bar written down *before* training started, backups
taken first, and old best weights never overwritten. Full log:
`benchmarks/training_teeno_2026-12-24.md`.

## 1) GPT — longer training: NOT MET

Continuation from the shipped long-run best (val 1.6178 @ 14,250
steps), fresh Adam, LR warmup 250 steps to peak 0.00015 then cosine
to 0.00002, 6,000 more steps. Earlier 200-step pilots had already
missed their bar (see README caveats); this longer run was tried
anyway, with that known up front.

| | baseline (shipped) | bar | measured |
|---|---|---|---|
| best val | 1.6178 | ≤ 1.60 | **1.6077** @ step 5,800 |
| real-word, temp 0.6 + top-p 0.95 | 91.95% (2353/2559) | ≥ 93.95% | **92.46%** (1189/1286) |

A small real improvement (+0.51pp real-word, val −0.010), but both
halves of the bar missed. Text is still garbled; no readability is
claimed. Steps 6000/6000, train time 54,738 s. Detail:
`benchmarks/gpt_teeno_2026-12-24_results.md`.

## 2) GAN — cleaner digits from v6: NOT MET

Continuation from the v6 checkpoint for +10 epochs (11–20), 60,000
images, batch 32, seed 42, with feature-matching weight lowered
0.25 → 0.15 (less pull toward class-average strokes), lr_d raised
1e-4 → 2e-4 (the v6 discriminator had collapsed), lr_g lowered
2e-4 → 1e-4. Cumulative training time 92,937 s (~25.8 h).

Bar: independent fresh-1000 MLP ≥ 97.0% AND CNN ≥ 96.2% (the v6
baseline) AND both stroke gaps vs real MNIST smaller than v6's
(ink-coverage gap +0.0113, stroke-width gap +0.0836).

| final (epoch 20) | bar / v6 baseline | measured |
|---|---|---|
| independent MLP | ≥ 97.0% (970/1000) | **95.0%** (950/1000) |
| independent CNN | ≥ 96.2% (962/1000) | **94.3%** (943/1000) |
| ink-coverage gap | \|gap\| < 0.0113 | **−0.0098** (gen 0.1227 vs real 0.1325) |
| stroke-width gap | \|gap\| < 0.0836 | **−0.1689** (gen 1.9051 vs real 2.0740 px) |

Digits are still readable (95%), but identity fell below v6 and the
strokes overshot: v6 strokes were too thick, epoch-20 strokes are
too thin. The training critic scored 95.6% (956/1000) — that number
is not independent and is not used for the verdict. Detail:
`benchmarks/gan_teeno_final_v7_eval.json`,
`benchmarks/gan_teeno_stroke_final_v7.json`.

### Epoch snapshots 11–19 (measured 26 Dec 2026)

Snapshot selection was pre-registered to use the same bar, so all
ten snapshots (epochs 11–20) were measured on the same fresh-1000
protocol (seed 20261213). **No snapshot meets the bar** — identity
(MLP/CNN) is below v6 at every epoch. Best identity: epoch 13 MLP
965/1000, epoch 12 CNN 957/1000, still below v6's 970/962.

One real trade-off: **epoch 17** has stroke gaps close to real MNIST
(ink gap +0.0002, stroke gap −0.0399, vs v6 +0.0113/+0.0836 and
epoch-20 −0.0098/−0.1689) at MLP 962/1000, CNN 951/1000. A fresh-seed
confirmation (seed 20261226) told the same story: epoch 17 MLP
961/1000, CNN 961/1000, stroke gap +0.0136; v6 MLP 983/1000, CNN
965/1000, stroke gap +0.1201. Cleaner strokes, slightly weaker digit
identity — and since the bar was written before training, the
decision stays **v6 in the demo**.

## 3) Words G/Q — class-weighted retraining: NOT MET

G/Q specialist retrained with class weight w_G chosen on a validation
split (candidates 1.0/1.5/2.0/3.0; w_G = 2.0 won, val G+Q 233/400),
wrapper bias 0, threshold 0.5, main/LI models unchanged. Bar: G and Q
both above baseline on the full test set, overall canvas accuracy not
below baseline, word accuracy (normal) ≥ 51.5%.

| | baseline (shipped wrapper) | measured |
|---|---|---|
| canvas accuracy | 88.39% (18,386/20,800) | **88.14%** (18,334/20,800) |
| G | 71.4% (571/800) | **79.9%** (639/800) — up |
| Q | 74.0% (592/800) | **58.6%** (469/800) — down |
| words normal | 51.5% (103/200) | 51.5% (103/200) |
| words tight | 50.5% (101/200) | 51.0% (102/200) |

G improved, Q and overall canvas got worse — oversampling G pushes
the G/Q boundary further than the old bias did. The old wrapper
(bias +0.75) was reproduced exactly through the same path as a
sanity check (18,386, G 571, Q 592), so the comparison is sound.
Detail: `benchmarks/words_gq_teeno_2026-12-24.json`.

## Decision

Keep what is shipped: **GAN v6, the GPT long-run best-val weights,
and the old letter/word wrapper.** None of the three new models beat
the bar that was written before they trained, so none replaces the
demo. Epoch-17 GAN is the only near-miss worth remembering (real-like
stroke width, weaker identity); it stays a documented trade-off, not
a ship.

New weights from this round are local only, under separate names —
`data/gpt_model_teeno_2026-12-24_best.json`,
`data/gan_v7_teeno_2026-12-24_model.json` (+ epoch snapshots
`..._ep11`–`..._ep20`), `data/emnist_letter_gq_teeno_2026-12-24.json`
— not in the demo, not uploaded. Old best weights and the live demo
were verified untouched (sha256 before/after evaluation).
