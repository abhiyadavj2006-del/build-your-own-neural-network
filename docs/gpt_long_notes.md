# GPT long run — notes for the README / demo integration step

> Status (21 Dec 2026): integration ho chuka hai — ye model registry
> me `load("gpt-long")` hai (3,250 steps, val 1.9131, fresh clone me
> chalta hai). Iske baad `load("gpt-lrdecay")` (5,250 steps, val
> 1.7238, fresh clone OK) aur full-corpus long run
> `load("gpt-longrun")` (15,000 total steps, best val 1.6178
> step 14,250 par; raw JSON local-only, lekin Python loader
> `demo/gpt_longrun_weights.js` seedha padhta hai isliye
> woh `src/nn.py` ab repo me hai, isliye fresh clone me chalta
> hai; push se pehle ke clone me nahi chalta tha — woh purani
> haalat thi) aaye — current numbers README ke
> Generative models table me hain.
> GPT quality ka imaandaar current haal (21 Dec 2026): big-sample
> real-word (temperature 0.8, top_k 40, 64 samples/model)
> longrun-best 83.19% (995/1196) vs purana 5,250-step baseline
> 84.29% (1030/1222) — farak -1.09pp, statistically significant
> nahi (p≈0.466); real-word sirf word-shape ginati hai, nonsense
> word order bhi pass ho jata hai, ye readability ka saboot nahi.
> Text ab bhi garbled hai, coherent sentences nahi bante.
> Continuation pilots dono pehle se tay bar (val8 < 1.6178 AUR
> real-word > 84.29%) par NOT MET rahe: pilot-1 val8 1.6221,
> real-word 83.87% (1014/1209); pilot-2 (ultra-low LR) val8
> 1.6193, real-word 83.97% (1011/1204). Isliye badi training
> nahi hui aur koi naya GPT model ship nahi hua — shipped model
> longrun-best hi hai (`benchmarks/gpt_pilot_2026-12-21.md`,
> `benchmarks/gpt_pilot2_2026-12-21.md`,
> `benchmarks/gpt_realword_big_eval_2026-12-21.md`).
> Temperature/decoding sweep 21 Dec 2026 ko complete ho chuka
> hai (round 231, `benchmarks/gpt_final_summary_2026-12-21.md`):
> temperature-confirm me T0.6 par real-word 89.77% (1123/1251)
> vs purane demo default T0.8 par 83.19% (995/1196), +6.57pp;
> decoding-combo me top-k chhota karne se 89.77% se upar kuch
> NAHI mila, aur text T0.6 par bhi garbled hai. Boss ne 21 Dec
> 2026 09:27 IST haan kaha: demo default 0.8 se 0.6 kar diya
> gaya hai (demo/gpt.html + demo/gpt.js, page par number/caveat
> update), aur push ke baad live page par bhi 0.6 default hai.
> Neeche ke notes us samay ke handoff record hain, current
> status nahi.
> Corpus credit: Tiny Shakespeare text public domain hai; file
> karpathy/char-rnn ke `data/tinyshakespeare/input.txt` se hai —
> poori dataset credits README ke "Dataset credits" section me hain.
> Windows note (21 Dec 2026): neeche ke notes me jahan
> `python3 ...` command hai (khaas kar "Reproduce / resume"
> hisse me), Windows par wahan `python` (ya `py` launcher)
> chalao — `python3` aksar Microsoft Store khol deta hai.
> `PYTHONPATH` set karne ka cmd/PowerShell tareeka aur
> Store-stub ka ilaaj README ke "How to run" hisse ke Windows
> note me hai; historical command yahan badle nahi gaye hain.

Track 2, 2026-12-04. This file is the handoff: the long GPT run is done,
verified, and saved to NEW files only. The README and `demo/gpt.html`
were deliberately NOT edited here; the exact replacement text is below
so a later integration step can apply it in one pass.

## What ran

- **Driver:** `benchmarks/run_gpt_long.py` — continues the 300-step model
  (`data/gpt_model_300.json`, val 2.4438) with the SAME config and the
  SAME val batches (8, seed 43), so every number is directly comparable
  to the published 300-step run. Chunked (50 steps), full checkpoint
  (weights + Adam moments + batch rng + curves) after every chunk to
  `data/gpt_long_checkpoint.json`; bit-identical resume verified
  (`<tempdir>/test_gpt_long_ckpt.py`: resumed losses exactly equal).
- **Plateau rule (as run):** stop when no val improvement of >= 0.02 has
  happened for 500 steps; hard cap 3000 additional steps. The 8-batch
  val estimate is noisy (chunk-to-chunk swings up to ~0.05), so sub-0.02
  wiggles do not reset the clock.
- **Restarts:** the VM restarted 5 times during this track. The long run
  was relaunched from its checkpoint each time (steps 700, 1550, 2800,
  3200); at most one 50-step chunk was ever lost. One relaunch
  overwrote `benchmarks/gpt_long.log` (redirect `>`, later relaunches
  used `>>`); the complete val curve lives in the checkpoint and in
  `benchmarks/gpt_results_long.json`, so nothing was lost.
- **Resume quirk (honest):** the live process tracks "best val" with the
  0.02 gate, but a resume recomputes best as the plain minimum of the
  val curve. After the 1550 restart the plateau clock therefore measured
  from step 1500 (val 2.0229) instead of step 1350 (val 2.0344); after
  the 2800 restart it measured from step 2750 (val 1.8903). Net effect:
  the run stopped at total step 3250 instead of ~3100. The stop is
  still a genuine plateau (see curve below).
- **First chunk:** the 300-step weights carry no Adam state, so the
  continuation started with a fresh Adam (t=0). No transient bump
  appeared: val went 2.4438 -> 2.3956 in the first 50 steps.

## Results (all measured, nothing estimated)

- **Steps:** 300 -> **3250 total** (2950 additional). Stop reason:
  `plateau: no >=0.02 val improvement for 500 steps (best 1.8903 at
  step 2750)`.
- **Val loss:** **2.4438 -> 1.9131** (final, step 3250); best **1.8903**
  at step 2750. The shipped model is the step-3250 plateau endpoint,
  not the best-val weights — checkpoints retain only the latest state
  by design, so the 2750 weights are not on disk.
- **Train loss (last logged chunk):** 1.6341 at step 3250 (single-batch
  values are noisy, 1.50-2.36 across chunks; use the val curve).
- **Train time banked:** 19,960 s (~5 h 33 m) across segments.
- **Pace:** 6.1-9.5 s/step during the long run (6.8 s/step average;
  14.0 s/step in the initial probe under heavier contention from
  parallel workers; 11.0 s/step in the size comparison).

Val curve (8 batches, seed 43 — same windows as the 300-step run).

| step | val | step | val |
|---|---|---|---|
| 300 | 2.4438 | 350 | 2.3956 |
| 400 | 2.3505 | 450 | 2.3910 |
| 500 | 2.3455 | 550 | 2.3002 |
| 600 | 2.2615 | 650 | 2.2635 |
| 700 | 2.2764 | 750 | 2.2559 |
| 800 | 2.2615 | 850 | 2.2184 |
| 900 | 2.2136 | 950 | 2.1626 |
| 1000 | 2.1338 | 1050 | 2.1756 |
| 1100 | 2.1104 | 1150 | 2.1334 |
| 1200 | 2.0958 | 1250 | 2.0908 |
| 1300 | 2.0647 | 1350 | 2.0344 |
| 1400 | 2.0320 | 1450 | 2.0247 |
| 1500 | 2.0229 | 1550 | 2.0523 |
| 1600 | 1.9702 | 1650 | 1.9815 |
| 1700 | 2.0585 | 1750 | 1.9982 |
| 1800 | 1.9839 | 1850 | 2.0057 |
| 1900 | 1.9673 | 1950 | 2.0179 |
| 2000 | 2.0087 | 2050 | 1.9450 |
| 2100 | 1.9915 | 2150 | 1.9524 |
| 2200 | 1.9869 | 2250 | 1.9576 |
| 2300 | 1.9813 | 2350 | 1.9979 |
| 2400 | 1.9094 | 2450 | 1.9022 |
| 2500 | 1.9296 | 2550 | 1.9228 |
| 2600 | 1.9293 | 2650 | 1.9596 |
| 2700 | 1.9273 | 2750 | **1.8903** |
| 2800 | 1.9690 | 2850 | 1.9283 |
| 2900 | 1.9079 | 2950 | 1.9079 |
| 3000 | 1.9569 | 3050 | 1.9138 |
| 3100 | 1.9255 | 3150 | 1.8920 |
| 3200 | 1.9464 | 3250 | 1.9131 |

Shape of the curve: long flat stretches (~2.26 for steps 600-800,
~1.97-2.02 for 1600-2000, ~1.91-1.96 for 2400-3250) punctuated by
0.03-0.08 drops every ~200-450 steps. That is why the 500-step
plateau window matters: a 200-step window would have stopped the run
three times too early (at ~800, ~2000 and ~2400).

## Bigger-model experiment (done first, small scale)

`benchmarks/gpt_size_compare.py`, fresh models, same seed/batch/lr,
150 steps each, val over 16 batches (seed 43):

| model | params | val @0 | val @50 | val @100 | val @150 | s/step |
|---|---|---|---|---|---|---|
| small (2 layers, n_embd 64) | 107,453 | 4.6206 | 3.2132 | 3.1804 | **2.8538** | 11.0 |
| big (3 layers, n_embd 64) | 157,181 | 4.8181 | 3.2109 | 3.1811 | 3.1922 | 13.9 |

Verdict: the bigger model was NOT clearly better — identical at 50 and
100 steps, and **worse by 0.34 at 150 steps** (3.1922 vs 2.8538), while
costing 1.26x per step. Per the task rule ("scale up ONLY if small
experiments clearly show it helps"), the architecture was NOT scaled
up. The long run kept the 2-layer model. Files:
`benchmarks/gpt_size_compare.json` (+ `_small` / `_big`),
`data/gpt_compare_small.json` / `data/gpt_compare_big.json` (+
checkpoints `data/gpt_compare_{small,big}_checkpoint.json`).

## Generated samples (verbatim, fixed prompts/seeds)

Settings: temperature=0.8, top_k=40, seed=1234, context=32, 80 new
tokens. From `benchmarks/gpt_results_long.json`:

1. Prompt `First Citizen:\n`:
   `First Citizen:\nYou, so that of faces reman the friege\nChing thou; fair cratand the to to can st`
2. Prompt `ROMEO:\n`:
   `ROMEO:\nYour poor apitiie I ware and the whe made and doow ill?\n\nThing Citizen:\nThan and`
3. Prompt `To be, or not to be`:
   `To be, or not to beth would father ea no people,\nNorse, o' that of to hare cratce it them!\nCin! Con`
4. Prompt `HAMLET:\n`:
   `HAMLET:\nYour poor aperiencans people,\nMeast Joake and eyes haps by the him.\n\nSICINIUS:\nU`

## Readability judgment (honest)

**Half the success bar is met, half is not.** Val loss is clearly
below 2.44 (1.9131 final, 1.8903 best). But the text is NOT
mostly-coherent Shakespeare-style sentences — do not claim it is.

What improved vs the 300-step run: real words now dominate
(44/64 = 69% of generated words appear in Tiny Shakespeare; 3 of the
20 misses — `ware`, `norse`, `con` — are real English words outside
this corpus excerpt, so ~73% real words), speaker labels appear
(`Thing Citizen:`, `SICINIUS:`), punctuation and line breaks work, and
short phrases read plausibly ("You, so that of faces", "Your poor ...
people", "would father ... no people"). What is still broken: roughly
1 in 4 words is invented (`reman`, `friege`, `cratand`, `apitiie`,
`doow`, `aperiencans`, `Meast`, `Joake`, `cratce`), and no sentence
is grammatical or followable end-to-end — it is word salad with real
words. Greedy decoding is worse (repeats itself): "First Citizen:\nI
what the was the w" (see JS verification below).

What would plausibly fix readability: substantially lower val loss
(well below ~1.7, judging by the slope — each 0.1 of val bought visibly
better text) and/or a bigger model trained far longer, or a word-level
model. The 107k-param char model at constant lr 0.004 has plateaued
around val 1.9; more steps at this lr will not get there. A lower
final lr (decay) or a fresh bigger-model run are the honest next
levers — neither was tried here, by design (plateau rule + the size
experiment said no).

## Files created / changed (new files only)

| file | what |
|---|---|
| `data/gpt_model_long.json` | final weights, 3250 total steps, 107,453 params |
| `data/gpt_long_checkpoint.json` | resumable checkpoint (latest state, step 3250) |
| `benchmarks/gpt_results_long.json` | full results: config, val/train curves, samples |
| `benchmarks/gpt_long.log` | full run log (segments appended) |
| `benchmarks/run_gpt_long.py` | resumable long-run driver |
| `benchmarks/gpt_size_compare.py` | fresh-vs-fresh size comparison driver |
| `benchmarks/gpt_size_compare.json` (+ `_small`, `_big`) | comparison results |
| `benchmarks/gpt_size_compare.log` | comparison log |
| `data/gpt_compare_small.json`, `data/gpt_compare_big.json` | comparison weights |
| `data/gpt_compare_small_checkpoint.json`, `data/gpt_compare_big_checkpoint.json` | comparison checkpoints |
| `demo/gpt_long_weights.js` | JS export of the long weights (arch unchanged) |
| `tests/test_gpt_long.py` | 4 regression tests (below) |
| `docs/gpt_long_notes.md` | this file |

NOT touched (verified): `data/gpt_model.json`,
`data/gpt_model_300.json`, `benchmarks/gpt_results.json`,
`benchmarks/gpt_300_run.json`, `README.md`, `demo/index.html`,
`demo/gpt.html`, `demo/gpt_weights.js`.

## Tests

`tests/test_gpt_long.py` (4 tests, all passing 2026-12-04):
architecture unchanged (2 layers / 64-dim / 107,453 params); recorded
final val loss reproduces from the shipped weights (8 batches, seed 43,
delta 0.01); generation reproduces the recorded "To be, or not to be"
sample prefix exactly (20 tokens, temp 0.8, top_k 40, seed 1234);
final val loss < 2.4438. Full suite: run `python3 tests/run_tests.py`
(see report for the final result). Caveat (21 Dec 2026): poori suite
ko pehli baar internet chahiye (kuch tests datasets download karte
hain, iraade se — bina internet fresh clone me suite green nahi
hogi) aur demo-JS tests ke liye node (na ho to woh tests wajah ke
saath skip hote hain); kuch tests HF/local-only weights na hon to
bhi wajah ke saath skip hote hain. Poori shartein README ke
"How to run" note me hain (590 tests, 21 Dec 2026).

## Demo verification (JS port exact)

Architecture UNCHANGED, so `demo/gpt.html` + `demo/gpt.js` need no
code change — only a weights-file swap. `demo/gpt_long_weights.js`
was exported with `tools/export_gpt_weights.py` (reference file
`demo/gpt_weights.js` asserted the identical `GPT_CHARS`); only the
header comment was hand-edited afterwards, to point at
`benchmarks/gpt_results_long.json` instead of `gpt_results.json`.

Verified with a parameterised copy of `tools/verify_gpt_demo.py`
(`<tempdir>/verify_gpt_long_demo.py` + `<tempdir>/gpt_long_check.js`, not
committed — they only change the weights path):

- Prompt `First Citizen:\n`: max abs logit diff JS vs Python
  **2.665e-15**, greedy 20-token continuation identical.
- Prompt `ROMEO:\n`: max abs logit diff **3.553e-15**, greedy
  20-token continuation identical.

## Exact README text for the integration step

Replace the Tiny GPT row in the "Generative models" table (currently
reads: Train loss **4.5294 → 2.4195**, val loss **4.6256 → 2.4438** on
a 160 KB Tiny Shakespeare excerpt (public domain). Samples are clearly
better than the 30-step run — real words and Shakespeare-like
fragments appear — but still mostly garbled, and greedy decoding
repeats itself ("thar thar thar"). Honest, not hidden.) with:

> | **Tiny GPT** (`src/gpt.py`, `benchmarks/run_gpt.py`, `benchmarks/run_gpt_300.py`, `benchmarks/run_gpt_long.py`) | Char-level Transformer, 2 layers, n_embd 64, 4 heads, block 64, vocab 61, **107,453 params**, Adam lr 0.004, 3250 steps (~5 h 33 m training, continued from the 300-step weights) | Train loss **4.5294 → 1.6341**, val loss **4.6256 → 1.9131** (best 1.8903) on a 160 KB Tiny Shakespeare excerpt (public domain). Samples are clearly better than the 300-step run — ~69% real words, speaker labels and working punctuation — but still not coherent sentences: about 1 word in 4 is invented and no sentence is followable end-to-end. Honest, not hidden. A 3-layer (157k-param) model was tried at 150 steps and was *worse* (val 3.19 vs 2.85), so the architecture was not scaled up. |

Replace the demo paragraph (currently: "The GPT also runs in the
browser: `demo/gpt.html` ships the real trained weights
(`demo/gpt_weights.js`, re-exported from the 300-step model) and
generates text live, verified with Node
(`tools/verify_gpt_demo.py`: logits match the Python model to
1.3e-15, greedy 20-token continuation identical).") with:

> The GPT also runs in the browser: `demo/gpt.html` ships the real
> trained weights (`demo/gpt_long_weights.js`, re-exported from the
> 3250-step model — a drop-in swap for `demo/gpt_weights.js`, same
> architecture) and generates text live, verified with Node (logits
> match the Python model to 3.6e-15, greedy 20-token continuation
> identical).

Replace the comparison-table row (currently: "| GPT text generation |
❌ | ✅ 107k-param char GPT, train loss 2.42, val loss 2.44 (300
steps), browser demo |") with:

> | GPT text generation | ❌ | ✅ 107k-param char GPT, train loss 1.63, val loss 1.91 (3250 steps, plateaued), browser demo — samples much better but still not coherent sentences |

Also update the file tree: add `data/gpt_model_long.json # trained
GPT weights, 3250 steps (val 1.91, plateaued)`,
`benchmarks/run_gpt_long.py # tiny GPT training, 3250 steps,
resumable`, `benchmarks/gpt_results_long.json`,
`demo/gpt_long_weights.js`, and `tests/test_gpt_long.py # long-run
GPT regression tests`.

## Demo wiring (for the integration step — NOT done here)

1. In `demo/gpt.html` line 70, change
   `<script src="gpt_weights.js"></script>` to
   `<script src="gpt_long_weights.js"></script>`.
2. In `demo/gpt.html` line 63, change `Weights:
   <code>gpt_weights.js</code> (exported from the trained Python ...`
   to name `gpt_long_weights.js` and the 3250-step run.
3. Do NOT touch `demo/gpt.js` — it reads `GPT_WEIGHTS.config` and
   loops over blocks, and the JS-vs-Python check above proves it runs
   the long weights exactly.
4. After wiring: live-browser test (draw/generate in the real browser,
   as the digit demo was tested) and a `python3
   tools/verify_gpt_demo.py`-style check against the live file if
   desired. Keep `demo/gpt_weights.js` (300-step) in place as the
   fallback until the long demo is verified live.

## Reproduce / resume

```bash
python3 benchmarks/run_gpt_long.py --overwrite-shipped   # resumes from data/gpt_long_checkpoint.json
python3 benchmarks/run_gpt_long.py --finalize-only --overwrite-shipped   # rewrite model + results from checkpoint
python3 benchmarks/gpt_size_compare.py --which both --steps 150
python3 tests/test_gpt_long.py
python3 tools/export_gpt_weights.py data/gpt_model_long.json demo/gpt_long_weights.js demo/gpt_weights.js --overwrite-shipped
```

Guard note (21 Dec 2026): `--overwrite-shipped` jaanboojh kar hai —
`run_gpt_long.py` shipped checkpoint/weights/results aur exporter
shipped `demo/gpt_long_weights.js` overwrite karte hain, isliye bina
flag dono WARNING ke saath exit 2 dete hain aur kuch nahi likhte.
`gpt_size_compare.py` me ye flag hai hi nahi (woh apni compare
files likhta hai) aur test file shipped kuch nahi likhti, isliye
un dono commands me flag NAHI hai.
