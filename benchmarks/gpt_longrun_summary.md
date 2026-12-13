# GPT long run — summary (Dec 2026)

**Verdict: val baseline beaten decisively; real-word bar met mid-run,
not at the end; text still garbled.** Much longer training was the
last untested lever after full-corpus continuation, Adam-carry,
fresh-at-5k, and dropout/weight-decay all failed to beat the shipped
5,250-step excerpt model (val 1.7238, real-word 83.5%). It worked on
val and did not hold on real-word.

## Design

- Continued the fresh full-corpus model from 5,000 total steps
  (val 1.8000) for **+10,000 steps (15,000 total)**, single cosine LR
  **0.0015 → 0.00005** sized for the full run, Adam state carried
  (t=5000, never reset), RNG carried, no dropout/weight decay.
- Corpus: full Tiny Shakespeare, 1,115,394 chars, with the old
  excerpt's val span removed from training text; val measured on the
  same fixed excerpt val split (8 batches) as every earlier model,
  so val numbers are directly comparable.
- Same architecture (2 layers, n_embd 64, 4 heads, block 64,
  vocab 61, 107,453 params), same prompts/seeds/real-word method.
- Val every 250 steps; best-val weights saved at each new best;
  checkpoint every 25 steps with monitor relaunch (10 machine
  restarts survived, zero lost work beyond in-flight chunks).
- Pre-registered success: val < 1.7238 **and** real-word > 83.5% at
  the same eval point. Wall time 65,732 s banked training (~18.3 h).
  Driver: `benchmarks/run_gpt_longrun.py`; full numbers in
  `benchmarks/gpt_longrun_results.json`.

## Headline numbers

| | shipped excerpt model | long run |
|---|---|---|
| steps | 5,250 | 15,000 (best @ 14,250) |
| corpus | 160 KB excerpt | full 1,115,394 chars |
| best val loss | 1.7238 | **1.6178** (−0.106) |
| final val loss | 1.7238 | 1.6269 |
| real-word | 83.5% | 77.6% at best-val point, 79.2% final |

The ~1.80 val at 5,000 steps was undertraining, not a capacity
ceiling: val was still inching down at the end (last evals in the
1.6178–1.6269 band).

## Val curve (key points, total step → val)

5,000: 1.8000 · 5,500: 1.8457 (restart/LR transient peak) ·
6,250: 1.7985 · 6,750: 1.7652 · 8,500: 1.7189 (first below the
1.7238 baseline) · 9,000: 1.7051 · 9,750: 1.6726 · 10,250: 1.6595 ·
11,000: 1.6402 · 12,000: 1.6290 · 12,500: 1.6250 · 13,750: 1.6211 ·
**14,250: 1.6178 (best)** · 15,000: 1.6269 (final). Full 41-point
curve in the results JSON.

## Real-word pattern (honest caveat)

Real-word was measured only at start, at each new-best-val point,
and at the end — 72–87 tokens each, so ±4–5 percentage points of
sampling noise. Start 77.9% (60/77). The pre-registered success
criterion **was met at three mid-run eval points**, where both bars
held simultaneously:

- step 8,500: val 1.7189, real-word **89.7%** (78/87)
- step 9,000: val 1.7051, real-word **88.2%** (67/76)
- step 10,250: val 1.6595, real-word **86.5%** (64/74)

As val improved past ~1.66, measured real-word at best points
drifted down (81.9%, 74.0%, 77.3%, 82.4%, 77.6% at the best-val
point, 79.2% final). Whether that is sampling noise or a sharper
distribution hurting temperature-0.8 samples is unresolved. Note:
`gpt_longrun_results.json` records `"success": false` because the
driver only checked the best-val point — narrower than the
pre-registered "any eval point" criterion. Durable claim: **val
clearly beaten; real-word beaten mid-run, not at the end.**

## Samples (still garbled — do not claim readability)

Best-val weights, temperature 0.8, top_k 40, verbatim from the
results JSON:

> `First Citizen:` → "Yorkly are the chains of about have I am
> land, / Why hast at unders, is my gentlem"
>
> `To be, or not to be` → "besiaton, / That prepaces of a: my her
> lance, / And by you do creach'd my sufford in t"

More Shakespeare-shaped than earlier models (speaker labels, line
breaks, punctuation), but invented words persist and no sentence is
coherent. Val 1.62 at 107k params is still not readable text.

## What shipped

The browser demo loads the best-val weights first
(`demo/gpt_longrun_weights.js`, exported by
`tools/export_gpt_weights.py`), falling back to the LR-decay, long,
and 300-step weights. The raw weights JSON
(`data/gpt_model_longrun_best.json`) is kept local, not in this
repo; `load("gpt-longrun")` works where that file exists (see its
registry entry in `src/nn.py`). Shipped GPT files from earlier runs
were never overwritten.
