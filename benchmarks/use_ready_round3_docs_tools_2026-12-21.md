# Use-ready ROUND 3 (hissa 4) — gan-v2 push candidates + stale docs/tools
# 21 Dec 2026, ~01:06–01:18 IST

Boss: "Puri tarah se isko use ke liye taiyar karo... Kal 10 baje tak
lagatar chalao". Local work only: **koi git push nahi, koi HF upload
nahi, live demo untouched.** Backups repo ke bahar:
`/tmp/nn-backup-hissa4-r3/` (docs/, tools/, gitignore.bak).

## 1) Push candidates — actually run karke verify kiye

| candidate | size (bytes) | verdict |
|---|---|---|
| `src/gan_v2.py` | 42,040 | PUSH-READY (gan-v2 + gan-v3/v4/v5/v6 imports ke liye zaroori) |
| `data/gan_v2_model.json` | 9,636,829 (9.2 MB) | PUSH-READY (bina iske `load("gan-v2")` fresh clone me fail) |
| `tools/verify_gan_v2.py` | 11,780 (fix ke baad) | PUSH-READY, chalaya PASS |
| `tools/verify_letter_model.py` | 4,609 | PUSH-READY, chalaya PASS (bina edit) |
| `docs/gan_v2_notes.md` | 12,909 (header update ke baad) | PUSH-READY |
| `docs/letters_notes.md` | 11,259 | PUSH-READY (header update) |
| `docs/words_notes.md` | 15,696 | PUSH-READY (header update) |
| `docs/easyuse_notes.md` | 22,654 | PUSH-READY as historical record (header update; fragments dobara apply NA karein) |
| `.gitignore` | 810 | edited (neeche), push-manifest item |

### tools/verify_gan_v2.py — PASS (do baar chalaya, fix se pehle aur baad)
Command: `python3 tools/verify_gan_v2.py --results
benchmarks/gan_v2_results.json --control` → exit 0, ~30–37 s
(parallel load ke saath).
- loaded 438,809 params, md_mode=md, fm_lambda=0.0
- D(real) 0.982174 — claimed se **exact match YES**
- D(fake) 0.976514 (claimed 0.975373, tolerance ke andar), fool 1.000
  (caveat: single-sample D-scoring me minibatch features degenerate,
  fool rate overstate hota hai — tool/README dono kehte hain)
- cosine generated 0.694 vs real 0.720 (collapse nahi)
- CNN recognizer 200 generated par: largest class 8 = 74/200 (37%),
  mean confidence 0.638; **control real digits 189/200 = 94.5%**
- Verdict sach: **negative result — recognizable digits nahi**,
  blobby noise (epoch 6/12 par roka gaya tha).

Fixes jo is tool me kiye (stdlib only):
1. Docstring/help/output me control "~97%" galat tha 200-image subset
   ke liye — measured **94.5% (189/200)** likha (full-10k canvas
   97.02% alag number hai, woh bhi saaf likha).
2. Fresh-clone kami: tool ko `data/mnist.npz` chahiye (gitignored)
   aur woh download nahi karta tha — pehle bare crash aata. Ab
   weights ya mnist.npz missing ho to saaf ERROR + fix
   (`python3 quickstart.py` pehle chalao) aur exit 1. Dono missing
   paths alag copy me test kiye: exit 1, saaf message.
3. Dependencies check: `benchmarks/run_gan.py`, `run_cnn.py`,
   `tools/export_digit_model_aug.py`, `data/cnn_digit_model.json`,
   `benchmarks/gan_v2_results.json` — sab pehle se pushed hain
   (sync record 248 paths se verify). Sirf `src/gan_v2.py` +
   `data/gan_v2_model.json` + ye tool khud push baaki hai.

### tools/verify_letter_model.py — PASS (bina edit)
`python3 tools/verify_letter_model.py` → exit 0, 10m38s wall
(parallel load; user time 3m26s).
- **raw 88.45% (18,398/20,800)** — recorded se exact match PASS
- **canvas 88.11% (18,327/20,800)** — exact match PASS
- Full official EMNIST Letters test set, canonical order.
- Fresh clone me pehli baar EMNIST .gz files download hongi
  (`data/emnist/`, gitignored; `download_emnist()` khud karta hai).
  Weights `data/emnist_letter_model.json` + results JSON pehle se
  pushed hain.

### Registry sanity — copy me sirf src/*.py + data/gan_v2_model.json
`/tmp/nn-ganv2-copy/` (fresh-clone jaisi minimal copy):
- `load("gan-v2")` OK 2.80 s, ImageGen, 438,809 params summary sahi
- `generate(n=8, seed=42)`: 8×784, range [-1.000, 1.000],
  mean -0.6985, mean pairwise cosine (8) 0.635
- `discriminate(sample0)` = 0.9838
- Matlab: `src/gan_v2.py` + `data/gan_v2_model.json` push hote hi
  fresh clone me gan-v2 (aur gan-v6 import) chalega; is round ke
  shuru ke hisaab se registry 12/15 → 13/15 hoga (parallel hisse
  gpt-longrun par bhi kaam kar rahe hain, final count coordinator
  ka fresh sweep hi batayega).

### Secret scan
Candidates (`src/gan_v2.py`, dono tools, 4 docs, `.gitignore`) par
api-key/secret/token/password/bearer/`hf_`/`ghp_`/private-key pattern
scan: **koi match nahi**. `data/gan_v2_model.json` ke saare string
values sirf do hain: `format="gan-weights-v1"`, `md_mode="md"` —
baaki sab numbers. (Scan me `docs/gpt_long_notes.md` ke "tokens"
GPT-token wale false positive the; woh file pushed hai, candidate
nahi.)

## 2) Stale docs — chaaro update kiye, push-ready (historical record ke saath)

Tareeka: har doc ke upar **"Status 2026-12-21 (current truth)"**
header joda; purana 2026-12-04 record neeche history ke roop me
rakha aur saaf likha ki purane numbers current na quote karein.
Koi number invent nahi — sab benchmark JSON / aaj ke runs se.

- **docs/gan_v2_notes.md**: integration DONE, demo ab gan-v6 hai,
  v2 documented negative; aaj ki re-verification numbers (upar);
  push candidates + **DO-NOT-PUSH: `data/gan_v2_checkpoint.json`
  (~29 MB) aur `benchmarks/gan_v2_experiments/` (~377 MB)**.
- **docs/letters_notes.md**: shipped 5-epoch **88.45% raw
  (18,398/20,800) / 88.11% canvas (18,327/20,800)**; demo wrapper
  88.41% (18,390) / 88.39% (18,386), G 71.4 / Q 74.0 canvas —
  **wrapper demo-only hai, Python `load("letters")` me nahi**
  (weak letters canvas G 67.2, L 67.4, Q 73.4, I 77.0); 87.79/87.40
  superseded 3-epoch; 10-epoch continuation 87.70 raw, ship nahi
  hua; URL abhiyadav.cv. Source: `benchmarks/emnist_letter_results.json`
  + `benchmarks/letters_verify_2026-12-21.md` + aaj ka
  verify_letter_model run.
- **docs/words_notes.md**: Python pipeline **normal 50.0%
  (100/200), letters 87.38% (831/951), seg errors 1; tight 50.0%
  (100/200), 86.91% (823/947), seg 2** (`benchmarks/word_results.json`,
  letters round me exact reproduce); demo wrapper 51.5% (103/200)
  demo-only, Python user 50.0% expect kare; verdict unchanged
  (experimental, touching letters segmentation todte hain).
- **docs/easyuse_notes.md**: integration DONE, README current
  source of truth (15-model registry, gan-v6, abhiyadav.cv,
  R²=0.999); §5 ka pending/still-training/347-tests/github.io
  superseded; fragments dobara apply na karein.

## 3) .gitignore vs candidates

Candidates me se **koi bhi ignored nahi tha** — exact check:
patterns `data/gan_model.json` (line 10), `data/gan_*_weights.json`
(11), `data/gan_final_checkpoint.json` (12) me se koi
`data/gan_v2_model.json` ya `src/gan_v2.py` ko match nahi karta.
**Push ke liye .gitignore change zaroori nahi tha.**

Lekin ek asli risk mila: `data/gan_v2_checkpoint.json` (~29 MB) aur
`benchmarks/gan_v2_experiments/*_ckpt.json` / `*_weights.json`
(~377 MB) ignored **nahi** the — galti se add ho sakte the. Clearly
correct protective lines jodi (backup `/tmp/nn-backup-hissa4-r3/
gitignore.bak`; verify kiya in patterns se koi pushed file match
nahi hoti):
```
data/gan_*_checkpoint*.json
benchmarks/gan_v2_experiments/*_ckpt.json
benchmarks/gan_v2_experiments/*_weights.json
```
`.gitignore` push-manifest item hai (coordinator note kare).

Side note (README owner/coordinator ke liye, maine README edit nahi
kiya): `data/gan_v4_checkpoint_mid.json` local me ab bhi nahi hai
(`data/` me gan_v4_checkpoint.json hai) — README ka woh reference
ya to purana naam hai ya file saaf ho chuki hai.

## 4) Changed paths (round 3, hissa 4)

- `tools/verify_gan_v2.py` (control number + missing-file errors)
- `docs/gan_v2_notes.md`, `docs/letters_notes.md`,
  `docs/words_notes.md`, `docs/easyuse_notes.md` (status headers)
- `.gitignore` (checkpoint protective lines)
- `benchmarks/use_ready_round3_docs_tools_2026-12-21.md` (ye report)
- `benchmarks/use_ready_progress_2026-12-21.md` (appended lines)
- `tools/verify_letter_model.py` — chalaya, **edit nahi** kiya.

Push manifest me jodne layak (Boss ki haan ke baad):
`src/gan_v2.py`, `data/gan_v2_model.json`, `tools/verify_gan_v2.py`,
`tools/verify_letter_model.py`, chaaro docs, `.gitignore`, ye report.
Push ke baad registry me gan-v2 ka `local_only`/`missing_help` aur
gan-v6 ka `needs_help` hatana hoga (nn.py owner; letters report me
bhi likha hai).

## Gaps / honest negatives

- gan-v2 khud negative result hai — push karne se woh "digits
  banata hai" nahi ho jayega; readable digits gan-v6 ka kaam hai.
- verify_letter_model full run ~10.5 min leta hai parallel load me
  (fresh clone me EMNIST download alag) — tool sahi hai, slow hai.
- Windows par kuch test nahi hua (Linux VM).
- "Perfect" claim nahi: jo chalaya wahi likha hai.
