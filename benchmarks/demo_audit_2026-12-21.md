# Demo parity + assets audit — 21 Dec 2026 (hissa 4, ROUND 4)

Scope: `demo/*.html` + JS weights assets, page-stated numbers vs
benchmarks, headless JS-vs-Python parity spot checks (node
v24.22.1 available), README stale-reference fix. `demo/*` was
read/run only — **no demo file edited**. No push, no HF upload.
Live-URL/HTTP checking is the HEALTH hissa's job, not re-done here;
external links below were not fetched in this round.

## 1) README fix (applied)

`README.md` GAN v4 row referenced `data/gan_v4_checkpoint_mid.json`
as if it were a file a reader could find. Reality, verified:
that file does **not** exist locally. It is the *runtime* mid-epoch
checkpoint written by `benchmarks/run_gan_v4.py` (default
`--mid-checkpoint`, every 50 batches) and **deleted after each
completed epoch** (`after_epoch` removes it and its `.bak`), so it
is absent after a finished run and in a fresh clone. The local v4
files that do exist: `data/gan_v4_model.json` (3,697,586 B,
weights, not pushed) and `data/gan_v4_checkpoint.json`
(11,680,959 B, epoch checkpoint, gitignored/local-only via
`data/gan_*_checkpoint*.json`). README sentence now says exactly
that. Backup of pre-edit README kept outside the repo
(`/tmp/nn-backups-round4/README.md.pre-round4`).
Cross-check: of 83 backticked repo paths in README, this transient
mid-checkpoint is now the only one not present on disk, and it is
explicitly explained as transient.

## 2) Demo assets — every referenced asset exists locally

3 HTML pages. All local `src=`/`href=`/`loadScript()` references
resolve to existing files (query strings `?v=2`/`?v=3` stripped).
`node --check` passes on all 18 `demo/*.js` files.

### demo/index.html (9,533 B) — referenced JS total page weight 896,472 B incl. HTML
| asset | bytes | role |
|---|---:|---|
| nn.js | 4,146 | XOR 2-4-1 |
| script.js | 4,459 | XOR UI |
| digit_weights.js | 96,170 | old MLP digit weights (fallback path in digit.js; CNN is live path) |
| cnn_digit_weights.js | 185,299 | digit CNN weights |
| cnn_digit.js | 3,922 | digit CNN forward |
| letter_weights.js | 195,241 | letter CNN main weights |
| letter_specialist_li_weights.js | 179,620 | LI pair specialist |
| letter_specialist_gq_weights.js | 179,854 | GQ pair specialist |
| cnn_letter.js | 7,870 | letter forward + routed wrapper |
| word.js | 11,274 | word segmentation/recognition |
| digit.js?v=3 | 19,084 | canvas UI/preprocessing |
| gpt.html / gan.html | 6,442 / 9,151 | linked pages, exist |

### demo/gan.html (9,151 B) — page weight 1,769,291 B
| asset | bytes |
|---|---:|
| gan_v6_weights.js | 1,750,418 |
| gan.js?v=2 | 9,722 |
| index.html (back link) | 9,533 |

### demo/gpt.html (6,442 B) — first-load weight 2,315,336 B
| asset | bytes | load order |
|---|---:|---|
| gpt.js | 8,946 | static |
| gpt_longrun_weights.js | 2,299,948 | 1st (dynamic loadScript) |
| gpt_lrdecay_weights.js | 2,289,720 | fallback 2 |
| gpt_long_weights.js | 2,293,166 | fallback 3 |
| gpt_weights.js | 2,319,075 | fallback 4 |

### Unreferenced files in demo/ (flag, not touched)
- `gpt_lrdecay_weights.js.bak4750` (2,289,565 B) and
  `gpt_weights.js.bak30` (2,214,602 B): total 4,504,167 B,
  referenced by no page. `.gitignore` covers `*.bak`/`*.bak30`, so
  they should not ship; locally they bloat the folder and could
  confuse a future export. Proposal (coordinator/Boss decision,
  do-no-harm): move them outside the repo as backups; not deleted
  in this round.
- Total demo/ on disk: 16,387,227 B (incl. the two .bak files).

External links present (not fetched this round): Hugging Face
gan-mnist (gan.html ×2), GitHub repo + quickstart.py blob
(index/gan).

## 3) Page-stated numbers vs benchmarks

| page claim | benchmark source | verdict |
|---|---|---|
| Digits 96.87% raw / 97.02% canvas, full 10,000 MNIST (index, ×2) | `data/cnn_digit_model.json`: test 9,687/10,000, canvas 9,702/10,000; same in `CNN_DIGIT_MODEL_INFO` in demo weights | **MATCH**. Note: this is the demo/critic CNN, *not* `benchmarks/cnn_results.json` (98.17%, different plain-trained CNN) — pages correctly use the demo model's numbers |
| Digits 5/5 hand-drawn live browser test (index, ×2) | recorded in README.md:677 / docs/words_notes.md:206 (4/8/6/3/7 with confidences); no benchmark JSON | **RECORDED, not re-verified this round** (no live browser in this hissa; small sample) |
| Letters 88.41% raw / 88.39% canvas, full 20,800 EMNIST, pair-specialist wrapper GQ bias +0.75 (index, ×2) | `benchmarks/gq_ship_results.json`: raw 18,390/20,800 = 88.41%, canvas 18,386/20,800 = 88.39% | **MATCH** (rounding exact). Caveat gap: see §5.1 |
| Letters train size 124,800 (index) | `benchmarks/emnist_letter_results.json` full_dataset.train | **MATCH** |
| Words 51.5% fully right / 200 synthetic, 87.6% letters (index) | `gq_ship_results.json` words.normal: 103/200 = 51.5%, letters 833/951 = 87.59% | **MATCH**. (Main-model-only Python path is 50.0% in `word_results.json`; demo ships the routed wrapper, so 51.5% is the right number for the page) |
| Words: touching letters break it / real handwriting harder (index) | `demo/word.js` header + gq results: synthetic gaps, touching failure unmeasured | **MATCH, honest** |
| GAN v6 198/200 = 99.0% training critic (gan + index "99.0%") | `gan_v6_full_results.json` conditional_critic_eval 198/200; per-digit 95–100%, weakest 5 and 9 (0.95) | **MATCH** |
| GAN independent MLP 97.0% / CNN 96.2%, 1,000 fresh (gan; index "96–97%") | `gan_v6_independent_eval.json` results.B_fresh_1000: MLP 970/1000, CNN 962/1000 | **MATCH** |
| GAN thicker/noisier, not clean MNIST; D collapsed P(real)≈0.45 both (gan + index) | results: D(real) 0.4547, D(fake) 0.4312; independent-eval summary | **MATCH, caveats on page** |
| GAN 186,274 params; FM loss 0.973→0.444; D 0.669 / G 0.839; 60k/10ep/batch32/lr/beta1/LS/FM-wt (gan) | `gan_v6_full_results.json`: total_parameters 186274, fm first 0.9726 last 0.4440, final_d 0.6692, final_g 0.8391, config fields | **MATCH** |
| GAN "~23 h, 10 restarts, zero lost work" (gan) | `gan_v6_full_summary.md` run history (wall clock incl. restarts; results JSON training_time_seconds=2476 is final segment only, summary says so) | **MATCH per summary**; not derivable from results JSON alone |
| GPT val 1.62 @ step 14,250, 15,000 total, full corpus; prev 1.72 (gpt + index) | `gpt_longrun_results.json`: best 1.6178 @14250, final 1.6269, baseline best 1.7238 | **MATCH** (rounded) |
| GPT real-word 77.6% vs 83.5% before, small samples, still garbled, no coherent sentences (gpt + index) | longrun results: 59/76 = 77.63% at best-val, baseline 0.835; success=false in results | **MATCH, caveat on page**. Note: GPT hissa's big-sample eval today may supersede the small-sample figures — page should only be updated after that round's final numbers (see §5.3) |
| GPT fallbacks val 1.72 / 1.91 / 2.44 (gpt) | lrdecay final 1.7238; long final 1.9131 (best 1.8903 — page uses final); 300-step 2.4438 | **MATCH** |
| GPT 107k params (index); info line from weights (gpt) | results parameters 107453; `num_parameters` 107453 in all 4 weights files | **MATCH** |
| GPT "logits match ~1e-15, greedy identical" (gpt) | prior record; hissa-2 R3 today: JS weights vs raw JSON bit-exact, logits diff 0.0 | **MATCH per prior/today records**; not re-run in this hissa |
| quickstart "~40 seconds" (index) | round-2 fresh-clone measured 45.5 s incl. MNIST download | **APPROXIMATE** — minor; "~40" is optimistic vs the one measured fresh-clone run (warm local runs may differ). Proposal in §5.2 |
| XOR 2→4→1 (index) | demo/nn.js | **MATCH** |

No page number was found that contradicts its benchmark file.
Mismatches: none hard; two soft items (quickstart timing,
5/5 source is docs-only) and the caveat gaps in §5.

## 4) JS parity spot checks (fresh, headless, node)

Method: independent pure-Python forward pass written for this
audit from `data/cnn_digit_model.json` / `data/emnist_letter_model.json`
layers, same inputs fed to the shipped JS (`demo/cnn_digit.js`,
`demo/cnn_letter.js` + shipped weights) via node. Inputs per model:
20 stored check vectors (`tools/cnn_digit_check_vectors.json`,
`tools/emnist_letter_check_vectors.json`) + all-zero + all-ones +
20 seeded-random (seed 20261221) 196-vectors = 42 inputs.

| check | n | max prob diff | argmax mismatches |
|---|---:|---:|---:|
| digit CNN JS vs fresh Python | 42 | 5.86e-06 | 0 |
| letters main JS vs fresh Python | 42 | 3.90e-06 | 0 |
| letters routed (specialists+GQ+0.75) JS vs stored Python wrapper probs (`tools/emnist_letter_routed_check_vectors.json`) | 40 | 2.96e-06 | 0 |

Why not ~1e-15: shipped JS weights are rounded to 6 decimals at
export (e.g. `tools/export_cnn_digit_model.py` `f"{f:.6f}"`), so
probabilities agree to ~6e-06, predictions identical on every
input tried. That is the honest parity statement for digit/letter
demo models (unlike GPT weights, which are full precision).
Existing verify scripts re-run, all exit 0:
`tools/verify_letters_js.js` (max diff 3.68e-06 vs stored Python
probs, 0 mismatches), `tools/verify_letters_routed_js.js`
(routed 2.96e-06, words 20/20 segments), `tools/verify_cnn_digits.js`
(106/113 canvas-pipeline checks; every digit recognised at least
once; partials: stroke 1→3, 4→2; dilate 3→8, 5→8, 8→5, 9→4 —
recorded honestly by the tool, page does not claim otherwise).
Canvas preprocessing itself (drawImage bbox fit) cannot be
exercised headlessly here — that remains a live-browser check.

## 5) Gaps / proposed demo fixes (NOT applied — demo live, report-only)

1. **Letters caveat missing on index.html**: the +0.75 GQ bias was
   selected on the test set (stated in `demo/cnn_letter.js` header:
   "+0.28pp canvas gain is a pilot-selected number, not a held-out
   confirmation"), and the main model alone scores higher raw
   (88.45% vs wrapper 88.41%; wrapper wins canvas 88.39% vs
   88.11%). Page states neither. Proposed exact addition after
   "88.39% canvas on its 20,800-image test set":
   "(main model alone: 88.45% raw / 88.11% canvas; the +0.75 bias
   was picked on this test set, so the canvas gain is
   pilot-selected, not held-out-confirmed)".
2. **quickstart timing**: change "~40 seconds" to "~45 seconds
   (first run downloads MNIST)" or drop the number.
3. **GPT real-word**: after GPT hissa's big-sample eval finalises,
   replace/augment 77.6%-vs-83.5% small-sample line on gpt.html +
   index.html with the big-sample numbers, keeping the garbled
   caveat. Do not update from partial results.
4. **Local-file references on pages**: gpt.html names
   `data/gpt_model_longrun_best.json` and gan.html names
   `data/gan_v6_full_model.json`; both exist locally but are not in
   a fresh clone (raw JSON local-only). The shipped JS weights are
   what the pages actually load; consider adding "(local file; the
   page loads the JS weights above)" to avoid a fresh-clone reader
   hunting for them.
5. **demo/*.bak***: move the two unreferenced GPT weight backups
   (4.50 MB) outside the repo (see §2).

## 6) Changed paths (this round)

- `README.md` — one sentence, GAN v4 mid-checkpoint honesty fix.
- `benchmarks/demo_audit_2026-12-21.md` — this report.
- `benchmarks/use_ready_progress_2026-12-21.md` — appended lines.
- Nothing in `demo/`, `src/nn.py`, or `benchmarks/gpt*` touched.
  Parity scratch lived in `/tmp` only.
