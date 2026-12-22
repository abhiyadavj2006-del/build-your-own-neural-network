# Improvement round antim hissa — pilot-bar badlav local me lage (21 Dec 2026)

Boss, pilot me bar MET hue dono badlav + chhote bache fix local
`~/workspace/neural-network/` me lag gaye. **Push NAHI hua, Hugging
Face upload NAHI hua.** Backup pehle:
`benchmarks/backup_improvement_2026-12-21/` (24 files, `.bak`) —
push NAHI karna hai. Perfect daava NAHI; negatives ant me saaf hain.

## 1) GPT top-p 0.95 — LAGA

- `demo/gpt.js`: `nucleusProbs()` pilot script
  (`benchmarks/pilot_model_levers_2026_12_21.py`) ke exact tareeke
  se — probability descending sort, cumulative >= topP tak ke token
  keep (line cross karne wala token bhi keep), baaki zero,
  renormalise. Kram bhi pilot wala: top-k mask -> softmax -> top-p.
  `generate()` default `topP 0.95`, temperature 0.6 default waisa hi;
  `topP: null/0` = band.
- **Ek imaandaar farak:** pilot me top-p 0.95 **bina top-k** naapa
  gaya tha (configs me top_k=None), isliye page par Top-k ka default
  ab **0 (off)** hai aur naya Top-p input default **0.95** hai — taaki
  page ka default wahi ho jo naapa gaya tha. Top-k chaaho to haath se
  chalu kar sakte ho, par woh combo naapa nahi gaya.
- `demo/gpt.html` par naya number imaandaari se likha: top-p 0.95 par
  real-word **91.95% (2353/2559, do seed-set mila ke)** vs bina top-p
  **89.52% (2246/2509)**, **+2.43pp, SE ~1.2pp isliye pakka saboot
  nahi**, diversity thodi kam, **text abhi bhi garbled**.
- Pin bump: `gpt.js?v=4 -> ?v=5`, weights `?v=2 -> ?v=3`.
- Proof: `node --check demo/gpt.js` pass. Nucleus harness (known
  probabilities): [0.5,0.3,0.15,0.05] top-p 0.95 par pehle 3 keep +
  renormalise OK; unsorted [0.1,0.6,0.25,0.05] top-p 0.8 par sirf
  0.6/0.25 wale keep OK; dominant token [0.97,...] -> [1,0,0];
  null/0/1 = off OK. Node me asal rounded longrun weights load karke
  default generate chala: "First Citizen:\nWhich we belive heard, we
  not a be the s" (garbled, sach).

## 2) Weights rounding 5 decimal — LAGA

- `tools/export_gpt_weights.py`: export par `round_floats(..., 5)`,
  header me rounding note. Source `data/*.json` full precision par
  hi hai.
- Chaaro demo files dobara export (backup ke baad,
  `--overwrite-shipped` ke saath):

| File | Pehle (B) | Baad (B) | Kam |
|---|---:|---:|---:|
| `demo/gpt_weights.js` | 2,319,075 | 1,012,642 | -56.3% |
| `demo/gpt_long_weights.js` | 2,293,171 | 1,012,457 | -55.8% |
| `demo/gpt_lrdecay_weights.js` | 2,289,728 | 1,012,079 | -55.8% |
| `demo/gpt_longrun_weights.js` | 2,300,071 | 1,012,943 | -56.0% |

- Verify: chaaro `node --check` pass; source JSON se max per-weight
  diff chaaro par **~5.0e-6** (4.9999e-6 ke aas-paas).
  `node tools/verify_gpt_js.js` PASS (tolerance 0 -> 5e-6 kiya,
  warna exact-match check toot-ta).
- Spot check pilot number se: rounded JS weights par
  **val32 = 1.636053** — pilot ke 5-decimal number se exact mila
  (asal 1.636052). Real-word 64-sample dobara naap runtime restart
  me adhoora reh gaya (result confirm nahi hua), isliye uska daava
  nahi — pilot ka naapa 89.70% (1124/1253) hi record hai, aur val
  exact milna rounding ke sahi lagne ka proof hai.
- JS/Python parity: `tools/verify_gpt_demo.py` ab Python side ko bhi
  5-decimal round karke milata hai (warna diff rounding ka hota,
  port ka nahi): longrun par **max logit diff 2.7e-15, greedy
  20-token identical, PASS**. Raw (bina round) Python se logit diff
  6.6e-4 naapa gaya; same-seed generations check me identical rahi.
- Toote hue daave sach se milaye: `src/nn.py` ke "bit-exact"
  registry daave, `tests/test_new_models.py` aur
  `tests/test_gpt_longrun_registry.py` ke exact-equality checks
  (ab 5e-6 / logit 2e-3 tolerance), README aur gpt.html ke
  ~1e-15 wale daave.

## 3) letter/word example purana text — local pehle se sahi tha

- Local `examples/letter_example.py` / `word_example.py` me
  "pending until letters model lands" hai hi nahi — woh purana text
  sirf pushed/clone version me tha (GitHub se padh kar confirm:
  pushed word_example me pending line hai, local me nahi). Local
  number sach se mile hue hain: letters **88.45% raw
  (18,398/20,800)**, words demo wrapper **51.5% (103/200)**
  (load("words") main-model 50.0% bhi saaf likha hai).
- Dono asal me chalaye: letter 10/10 check vectors, word 3/3
  (SPEAK/CAUSE/HENCE), exit 0. Dono push-ready list me hain.

## 4) Pool timeout fix — pilot me laga + ek asal bug aur mila

- `benchmarks/pilot_model_levers_2026_12_21.py`: per-result
  `_it.next(600)` + `mp.TimeoutError` par saaf message, baaki
  scripts jaisa.
- **Asal bug jo pending round ke proof se choot gaya tha:**
  `Pool.imap(..., chunksize=2)` Python 3.12 me **generator** deta
  hai jisme `.next(timeout)` hota hi nahi — asal run me
  `AttributeError: 'generator' object has no attribute 'next'`
  aaya. Baaki 6 imap scripts (gpt_big_eval_lib, decoding-combo,
  decoding-sweep, longgen, temperature-confirm,
  temperature-sweep) me bhi `chunksize=2` + `_it.next(600)` tha,
  matlab woh sab agle asal run par toot-te. Sab me
  `chunksize=1` kiya (comment ke saath kyun).
- Proof: nakli hang (5s kaam) par TimeoutError **1.0s** me,
  fast tasks [2,4,6] poore; 7 script `py_compile` pass.
  Poore benchmark run nahi chalaye (har ek 15-29 min) — ye seema
  saaf hai. `speed_bench.py` ka `map_async().get(300)` pehle se
  sahi tha, chhua nahi.

## 5) Fresh-clone fix + src diff jaanch (har file ka faisla)

Tareeka: pushed version GitHub se sirf **padha** (connector
`get_file_contents`, HEAD b46ba81; clone ka code chalaya nahi —
coordinator ka overlay clone pehle se badla hua tha, isliye woh
baseline nahi bana), local se text diff kiya. `src/gan_v2.py`
pushed se **bilkul same** hai. Baaki 17 diff wali files:

| File | Diff (+/- line) | Kya hai | Faisla |
|---|---|---|---|
| `src/gpt.py` | +82/-7 | dropout (default 0.0=off), AdamW weight-decay (default 0.0=off), encoding, help, honest doc | **PUSH-READY (zaroori)** — bina iske clone me gpt-longrun fail |
| `src/sequence.py` | +71/-7 | dropout default-off, help | **PUSH-READY (zaroori)** |
| `src/neuralnet.py` | +98/-0 | `linear` activation, shape guards | **PUSH-READY (zaroori)** — bina iske regression example fail |
| `src/nn.py` | +138/-111 (pending ke baad aur) | CIFAR checksum pin, registry sach (neeche), rounding daave | **PUSH-READY** |
| `src/__init__.py` | +14/-0 | sirf __main__ help | PUSH-READY (sudhaar) |
| `src/autograd.py` | +26/-2 | Neuron input-length guard, doc caveat, help | PUSH-READY |
| `src/checkpoint.py` | +146/-27 | NaN/Inf/bool weight rejection, toote optional-import ki saaf warning, encoding, help | PUSH-READY |
| `src/fastmath.py` | +31/-5 | doc caveat (timing approximate), help — code nahi badla | PUSH-READY |
| `src/gan.py` | +45/-10 | relative/flat import fallback, FastDense guard, encoding, doc, help | PUSH-READY |
| `src/gan_v3.py` | +74/-30 | doc jhooth theek (defaults v2 balance NAHI, demo/gan_v3.js hai hi nahi), import fallback, encoding, help | PUSH-READY |
| `src/gan_v4.py` | +26/-5 | import fallback, encoding, help | PUSH-READY |
| `src/gan_v5.py` | +54/-11 | import fallback, label/noise guards, encoding, help | PUSH-READY |
| `src/gan_v6.py` | +51/-9 | shipped-config doc (MLP 97.0%/CNN 96.2%, D collapsed), import fallback, encoding, help | PUSH-READY |
| `src/layers.py` | +48/-4 | Conv/Pool/BatchNorm constructor guards, backward length guards, help | PUSH-READY |
| `src/optimizers.py` | +51/-18 | negative-lr guards (lr=0 freeze rakha), doc, help | PUSH-READY |
| `src/train.py` | +25/-5 | one_hot/confusion guards, round() count fix, encoding, help | PUSH-READY |
| `src/wordrec.py` | +79/-8 | benchmarks/tools na ho to import guard + saaf error, shape guards, doc, help | PUSH-READY |

**Koi aadha experiment nahi mila** — har diff guard/doc/encoding/
import-fallback/help hai, ya default-off feature (dropout/WD).
Isliye koi file list se bahar nahi rakhi. Imaandaar seema: ye
diff padh kar faisla hai; poori suite coordinator chalega, wahi
asal proof hoga.

Saath me registry ka purana jhooth bhi theek kiya: gan-v2
code+weights 21 Dec ko GitHub par land ho chuke (b46ba81), par
`src/nn.py` ab bhi use "local-only / push candidate" kehta tha
aur gan-v6 ko "src/gan_v2.py not pushed" — code me khud likha tha
"once they land, remove local_only". Woh hata diya: ab sirf
**gan v1 local/HF hai, 14/15 fresh clone** registry bhi wahi
kehta hai. Pin karne wale 3 test file saath update kiye.

## Chalaye gaye tests (asal result)

- `tests/test_nn_api.py` — Ran 40, **OK** (15/15 ready models
  local load-check).
- `tests/test_gpt_longrun_registry.py` — exit 0 (poora file).
- `tests/test_new_models.TestGptJsExporter` — Ran 4, OK (1 skip:
  bak30 absent, expected).
- Registry honesty wale 6 test (letters edge + longrun entry) — OK.
- `node tools/verify_gpt_js.js` — ALL PASS (1 skip bak30).
- `tools/verify_gpt_demo.py` longrun jodi — PASS, 2.7e-15.
- letter/word example asal run — exit 0, 10/10 aur 3/3.
- `node --check` — gpt.js + chaaro weights pass.
- Poori 590-test suite NAHI chalayi — woh coordinator chalega.

## Is round me badli files (push-ready, Boss ki haan ke baad)

| File | Size (B) |
|---|---:|
| `demo/gpt.js` | 13,880 |
| `demo/gpt.html` | 12,195 |
| `demo/gpt_weights.js` | 1,012,642 |
| `demo/gpt_long_weights.js` | 1,012,457 |
| `demo/gpt_lrdecay_weights.js` | 1,012,079 |
| `demo/gpt_longrun_weights.js` | 1,012,943 |
| `tools/export_gpt_weights.py` | 11,392 |
| `tools/verify_gpt_js.js` | 7,689 |
| `tools/verify_gpt_demo.py` | 4,612 |
| `tests/test_new_models.py` | 14,998 |
| `tests/test_gpt_longrun_registry.py` | 16,107 |
| `tests/test_letters_registry_edge.py` | 10,978 |
| `tests/test_nn_api.py` | 20,541 |
| `src/nn.py` | 126,316 |
| `README.md` | 103,057 |
| `benchmarks/pilot_model_levers_2026_12_21.py` | 6,536 |
| `benchmarks/gpt_big_eval_lib_2026_12_21.py` | 17,580 |
| `benchmarks/run_gpt_decoding_combo_2026_12_21.py` | 6,921 |
| `benchmarks/run_gpt_decoding_sweep_2026_12_21.py` | 6,796 |
| `benchmarks/run_gpt_longgen_2026_12_21.py` | 6,866 |
| `benchmarks/run_gpt_temperature_confirm_2026_12_21.py` | 7,352 |
| `benchmarks/run_gpt_temperature_sweep_2026_12_21.py` | 7,809 |
| `benchmarks/improvement_apply_2026-12-21.md` (ye report) | — |

Iske alawa push-ready list me pehle se hain (is round me nahi
badle, par push me jaane chahiye): pending-items report ki 22
files, upar table ki saari 16 src files (gpt/sequence/neuralnet
zaroori), aur `examples/letter_example.py` (3,156 B) +
`examples/word_example.py` (2,371 B).
Backup folder `benchmarks/backup_improvement_2026-12-21/` aur
`benchmarks/backup_pending_2026-12-21/` push NAHI karne hain.

## Bache negatives / imaandaar seema

1. Push Boss ki haan ke baad; top-p/rounding live tabhi honge.
   Live demo abhi purana hai (top-k 40 default, 2.3 MB weights).
2. Top-p ka fayda chhota aur SE ~1.2pp ke saath pakka saboot nahi;
   text har config par garbled hai.
3. Rounded weights par real-word 64-sample dobara-naap runtime
   restart me adhoora raha — val exact mila, real-word ka naya
   daava nahi kiya.
4. Pool scripts poore nahi chalaye; chunksize=1 se woh thode
   dheeme ho sakte hain (task bhejne ka overhead), naapa nahi.
5. Src diff faisla padh kar hai; poori suite + asal fresh clone
   overlay ke baad ka 14/15 coordinator ke run se hi pakka hoga.
6. Browser me asal page test nahi hua (node harness + node
   generate hi proof hai); Boss ke laptop par keyboard/browser
   test baaki hai, pehle wali seema jaisi.
