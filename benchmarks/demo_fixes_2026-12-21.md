# Demo honesty fixes — 21 Dec 2026 (hissa 4, ROUND 5)

Applied the 4 fixes proposed in `benchmarks/demo_audit_2026-12-21.md`
§5.1/§5.2/§5.4/§5.5, **local push-ready only — no push, no HF upload**.
Demo is live; page structure and JS logic untouched (proof in §6).
GPT real-word line (77.6% vs 83.5%) deliberately NOT updated — the
big-sample eval is still running in the GPT hissa (audit §5.3).
Pre-edit backups outside the repo:
`~/workspace/backups-neural-network-2026-12-21/pre-round5/`
(demo/index.html, demo/gpt.html, demo/gan.html, README.md,
docs/easyuse_notes.md, tests/test_new_models.py,
tools/verify_new_models.py).

## 1) Letters caveat on demo/index.html (audit §5.1)

Main paragraph, exact audit wording added after "88.39% canvas on
its 20,800-image test set":

> (main model alone: 88.45% raw / 88.11% canvas; the +0.75 bias was
> picked on this test set, so the canvas gain is pilot-selected, not
> held-out-confirmed)

The second letters claim ("More demos" summary) got the same facts
in short form: "main model alone 88.45% / 88.11%, and the +0.75 bias
was picked on this test set — pilot-selected, not
held-out-confirmed". Numbers match the audit table (wrapper
88.41/88.39, main 88.45/88.11, full 20,800). README already carried
this caveat (line ~207, "selected on the test set … pilot-selected
number, not a held-out confirmation") — no README change needed here.

## 2) quickstart "~40 seconds" → "~45 seconds (first run downloads MNIST)"

Measured fresh-clone run was 45.5 s incl. the MNIST download
(round-2). Every user-facing occurrence fixed:

| file | was | now |
|---|---|---|
| demo/index.html | `~40&nbsp;seconds` | `~45&nbsp;seconds (first run downloads MNIST)` |
| README.md:81 | `~40 seconds, exit 0` | `~45 seconds — first run downloads MNIST — exit 0` |
| README.md:591 | `# sample, ~40 s, exit 0` | `# sample, ~45 s (first run downloads MNIST), exit 0` |
| docs/easyuse_notes.md:70 | `~40 seconds, exit 0` | `~45 seconds — first run downloads MNIST — exit 0` |

README lines 45/134 already said ~45 s — now consistent everywhere.
`quickstart.py` itself makes no total-time claim (unchanged).
Re-grep of README/quickstart/demo/docs/examples/hf-README for
`~40 s|40 seconds`: zero remaining. Historical benchmark reports
were not rewritten (they record what was claimed/measured then).

## 3) Local-only raw JSON notes on gpt/gan pages (audit §5.4)

- `demo/gpt.html`: `data/gpt_model_longrun_best.json` now followed
  by "— a local file, not in a fresh clone; this page loads the JS
  weights named above."
- `demo/gan.html`: `data/gan_v6_full_model.json` now followed by
  "— a local file, not in a fresh clone; this page loads the JS
  weights named here".

Both raw JSONs exist locally (2,298,877 B / 4,041,022 B) but are not
in a fresh clone; the pages load `gpt_longrun_weights.js` /
`gan_v6_weights.js`, which ship with the pages.

## 4) Unreferenced .bak weights moved out of demo/ (audit §5.5)

Moved (not deleted) to `~/workspace/backups-neural-network-2026-12-21/`:

| file | bytes | sha256 (same before/after move) |
|---|---:|---|
| gpt_lrdecay_weights.js.bak4750 | 2,289,565 | 2cb037d4…6540d4 |
| gpt_weights.js.bak30 | 2,214,602 | 1f2f439b…7a789a7dd4 |

demo/ total: 16,387,227 B → 11,883,528 B (= −4,504,167 bak
+ 468 text-edit bytes: index +306, gpt +80, gan +82). No `*bak*`
file remains in demo/; no page referenced either file.

**Reference check found a real catch the audit missed:** `.bak30`
was page-unreferenced but referenced by
`tests/test_new_models.py` (`test_bak30_export_format_and_old_weights`,
no skip — it would error in a fresh clone, since the file is
gitignored), `tools/verify_new_models.py` (section (b), would
crash), and the README file tree. Minimal guards added so nothing
breaks, locally or in a fresh clone:

- `tests/test_new_models.py`: `@unittest.skipUnless(exists, …)`
  with the honest reason. Verified: that one test now reports
  `skipped … OK (skipped=1)`.
- `tools/verify_new_models.py`: section (b) prints
  `SKIP (local backup not in repo / fresh clone)` when absent.
  Verified: `python3 tools/verify_new_models.py --only gpt-js`
  → live JS weights PASS (exact match), bak30 SKIP, ALL CHECKS
  PASSED, exit 0.
- `README.md` tree: bak30 note now points outside the repo
  (`backups-neural-network-2026-12-21/gpt_weights.js.bak30`).
- `.bak4750` had zero references anywhere checked
  (demo/README/src/tools/tests/examples/docs).

## 5) Changed paths (push-ready list for this round)

- `demo/index.html` (9,533 → 9,839 B) — letters caveat ×2, ~45 s.
- `demo/gpt.html` (6,442 → 6,522 B) — local-file note.
- `demo/gan.html` (9,151 → 9,233 B) — local-file note.
- `README.md` — ~45 s ×2, bak30 tree note.
- `docs/easyuse_notes.md` — ~45 s (same wording; flagging since it
  sits outside the demo/README ownership line).
- `tests/test_new_models.py` — bak30 skip guard (flagging: outside
  ownership, required so the move breaks nothing).
- `tools/verify_new_models.py` — bak30 SKIP guard (same reason).
- `benchmarks/demo_fixes_2026-12-21.md` — this report.
- `benchmarks/use_ready_progress_2026-12-21.md` — appended lines.
- Moved out of repo (gitignored, never pushed):
  `demo/gpt_lrdecay_weights.js.bak4750`,
  `demo/gpt_weights.js.bak30` →
  `~/workspace/backups-neural-network-2026-12-21/`.
- NOT touched: `src/*`, any `demo/*.js`, GPT real-word numbers.

## 6) Proof demo logic untouched + re-verification

- Diff vs pre-round5 backup for all 3 HTML files: text lines only
  (index 3 hunks, gpt 1, gan 1 — shown in round log).
- Inline `<script>` block contents byte-identical to backup on all
  3 pages; `<style>` identical; HTML tag sequence identical;
  HTMLParser parses clean.
- `node --check` passes on all 18 `demo/*.js`; no JS file modified
  (newest demo JS mtime is still 13 Dec, gpt_longrun_weights.js).
- Every local `src=`/`href=`/`loadScript()` reference on the 3
  pages resolves to an existing file after the .bak move.
- Numbers re-grepped on index: 88.41/88.39 ×2, 88.45/88.11 ×2,
  "pilot-selected, not held-out-confirmed" ×2, 96.87/97.02 ×2,
  51.5 ×3, GPT 77.6/83.5 unchanged ×1; gpt.html 77.6/83.5
  unchanged; gan.html 99.0/97.0/96.2 unchanged.
- py_compile OK on both guarded Python files; bak30 test skips
  clean; verify tool gpt-js section PASS + SKIP (above).

Caveat: pages verified locally only (headless). The live site still
serves the old text until Boss approves a push; canvas behaviour
was not re-tested in a browser this round (no JS/logic change to
test). Push-ready, awaiting Boss's haan with the rest of the run.
