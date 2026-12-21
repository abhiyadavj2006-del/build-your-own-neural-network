# gpt-longrun registry: fresh-clone JS loader — 21 Dec 2026 (hissa 2, round 3)

Boss order (use-ready run, 21 Dec 2026 10:00 IST tak): `load('gpt-longrun')`
ko fresh clone me chalao, gan-v6 wala pattern copy karke — demo JS weights
stdlib se parse karo, JS-first, parity measure karo, jhootha claim nahi.
NO push, NO HF upload is round me. Checkpoints / `data/gpt*.json` touch
nahi hue (raw best JSON sirf parity ke liye READ hua).

## Pehle ki haalat (negative, sach)

- Registry me 15 entries; `load('gpt-longrun')` local-only tha: raw JSON
  `data/gpt_model_longrun_best.json` repo me nahi hai, aur Python loader
  demo JS weights padhta hi nahi tha. Fresh clone me clear
  FileNotFoundError aata tha ("Python loader does not read that JS file
  yet") — honest tha, lekin model fresh clone me use nahi ho sakta tha.
- Fresh-clone sweep: 11/15 OK GitHub paths par; `src/gan_v2.py` + weights
  push ke baad 13/15; `gan` + `gpt-longrun` documented local-only.

## Demo JS weights ka format (investigation)

- `demo/gpt.html` fallback chain: `gpt_longrun_weights.js` →
  `gpt_lrdecay_weights.js` → `gpt_long_weights.js` → `gpt_weights.js`.
  Longrun file = **`demo/gpt_longrun_weights.js`** (2.2 MB, repo me hai,
  live demo yahi load karta hai).
- Format: header comment (provenance: exported from
  `data/gpt_model_longrun_best.json`, step 14,250, val 1.6178, real-word
  77.6% vs 83.5% caveat header me bhi likha hai), phir
  `const GPT_WEIGHTS = {...};` — plain JSON, wahi dict jo
  `GPT.get_weights()` likhta hai, plus ek extra `"num_parameters": 107453`
  key — phir `const GPT_CHARS = [...];` (61-char vocab, tokenizer order
  me), phir chhota `window` shim.
- Matlab: stdlib se parseable hai, bilkul gan-v6 pattern par — marker
  dhoondo, `json.JSONDecoder().raw_decode` karo. Koi JavaScript execute
  nahi hota. `GPT_CHARS` hone se corpus file
  (`data/tiny_shakespeare.txt`) bhi nahi chahiye.

## Parity: JS-loaded vs local-raw-JSON-loaded (measured, 21 Dec 2026)

Sawaal tha: JS export rounded/quantized hai kya (gan-v6 JS 6-decimal
rounded tha, max pixel diff 4.13e-05)? **Jawab: nahi. Bit-exact hai.**

| Check | Result |
|---|---|
| Numeric leaves compared (recursive, poora weights dict: 107,453 weights + 8 config values) | 107,461 |
| Exact-equal leaves | 107,461 / 107,461 |
| Max abs weight diff | **0.0** |
| Extra/missing keys | sirf JS me `"num_parameters": 107453` extra; baaki keys identical |
| Config | identical: vocab 61, n_layer 2, n_embd 64, n_head 4, block_size 64, d_ff 256, seed 42, dropout 0.0 |
| `GPT_CHARS` vs corpus tokenizer chars | identical (61 chars, same order) |
| Logits, 3 prompts ("To be, or not to be", "ROMEO:", "The king") | max diff **0.0** har prompt par |
| Generation, temperature 0.8 seed 7, 40 naye chars, 3 prompts | character-identical |
| Generation, greedy (temperature 0), 40 naye chars, 3 prompts | character-identical |

Example (dono loaders se bilkul same):
`"To be, or not to be body and a hold!\n\nHUCHESCESBY:\nNay, he'"`
(temperature 0.8, seed 7, 40 naye chars).

Matlab fresh-clone model wahi model hai, rounded copy nahi. Ye parity
ab regression test me pinned hai
(`tests/test_gpt_longrun_registry.py::TestParityWithLocalRawJson`,
raw JSON na ho to skip — fresh clone me skip hona hi sahi hai).

## Kya implement hua (`src/nn.py`, stdlib only)

- `_parse_gpt_weights_js(text, path)` — `GPT_WEIGHTS` + `GPT_CHARS`
  dono markers parse + validate.
- `_validate_gpt_weights_data(...)` — config positive ints,
  `n_embd % n_head == 0`, vocab = `vocab_size` unique single chars
  **sorted order me** (unsorted vocab reject: CharTokenizer sort karta
  hai, warna har character galat embedding row par chala jata —
  silent corruption), `num_parameters` config se match, aur har matrix/
  vector ki exact shape + finite numbers (`GPT.set_weights()` shapes
  check nahi karta, isliye validation yahan zaroori hai — warna galat
  file `forward()` ke andar cryptic IndexError deti).
- `_load_gpt_longrun(js_path)` — **JS-first** (gan-v6 rule: ek naam,
  ek model, har jagah; local JSON jeet-ta to fresh-clone path kabhi
  local test se prove nahi hota), local raw JSON sirf JS missing ho
  tab fallback (tab tokenizer corpus se banta hai, corpus bhi missing
  ho to clear error), dono missing hon to FileNotFoundError dono files
  + retrain (`benchmarks/run_gpt_longrun.py`) + `load('gpt-lrdecay')`
  alternative ke saath. `.weights_source` har haal me record hota hai.
- Return type wahi `Text` hai, wahi API jo baaki GPT entries ki hai:
  `generate(prompt, n_new=..., temperature=..., top_k=..., seed=...)`,
  `summary()`, `save()`. Bad input par wahi ValueError jo baaki Text
  entries dete hain (unknown prompt character, temperature < 0,
  top_k < 1, empty prompt).
- `Text.load(path)` ab demo JS weights file bhi padhta hai (jaise
  `ImageGenV6.load` JS padhta hai); `.weights_source` set hota hai.
  Non-JSON non-JS file par ab clear ValueError (pehle raw
  JSONDecodeError aata tha).
- Registry entry `gpt-longrun`: `path` ab
  `demo/gpt_longrun_weights.js`, `local_only`/`missing_help` hata,
  corpus `needs` hata. `list_models()` fresh_clone ab:
  `repo files only: demo/gpt_longrun_weights.js`.
  `measured` me honest caveats barkarar: val 1.6178 @ step 14,250,
  real-word 77.6% vs 83.5% (±4–5pp noise), text garbled — plus
  bit-exact parity note.
- Module/Text/`load()`/`list_models()` docstrings update: local-only
  entries ab sirf `gan` + `gan-v2` hain; `gan-v6` ko ab bhi
  `src/gan_v2.py` push chahiye (unchanged).

### Push ke baad kya badlega (code comment me bhi likha hai)

`demo/gpt_longrun_weights.js` pehle se repo me hai (live demo load
karta hai). Fresh clone ko ye behaviour milne ke liye sirf
**`src/nn.py`** (+ naya test) GitHub par land hona chahiye. Raw JSON
local hi rahega, zaroorat nahi. Is entry me push ke baad aur kuch
nahi badlega. Fresh-clone count par asar: pehle 11/15 (GitHub paths),
`gan_v2` push ke baad 13/15, aur `nn.py` push ke baad gpt-longrun
bhi fresh-clone OK — yani gan-v2 wala push + ye nn.py dono land hon
to 14/15, sirf `gan` (HF-hosted weights) local-only bachega.
(Count coordinator ke sweep se confirm hona baaki hai; ye mera
registry-level hisaab hai.)

## Fresh-clone proof (test me, subprocess)

`tests/test_gpt_longrun_registry.py::TestFreshCloneProof`: sirf
minimal repo files copy — 8 src modules (`nn.py` ka import closure:
nn, neuralnet, layers, optimizers, checkpoint, gpt, gan, sequence) +
`demo/gpt_longrun_weights.js`. **`data/` directory hi nahi** — na raw
JSON, na corpus. Subprocess me `load('gpt-longrun')` + sampled
(temperature 0.8, seed 7) + greedy generation; `weights_source`
relative path `demo/gpt_longrun_weights.js`, vocab 61, params
107,453, aur dono outputs is machine ke outputs se exact match.

## Tests

- Naya: `tests/test_gpt_longrun_registry.py` — registry entry +
  list_models honesty, JS-first load, seed determinism (sampled +
  greedy), `Text.load` JS direct, bad-input ValueErrors, raw-JSON
  parity (weights/logits/generations exact), fallback-to-JSON,
  both-missing error, corrupt JS cases (missing GPT_CHARS marker,
  truncated JSON, wrong shape, unsorted vocab, non-JSON file),
  fresh-clone subprocess proof.
- Purane tests ki stale assertions minimal update (behavior badla hai,
  warna suite jhooth bolti): `tests/test_gan_v6_registry.py`
  (gpt-longrun local-only list se hata; fresh-clone simulation me uska
  JS file jaan-boojh kar copy nahi hota, to both-missing error assert
  hota hai) aur `tests/test_nn_api.py` (longrun val-loss test ka
  skipUnless ab demo JS file par hai, raw JSON par nahi). Backups
  repo ke bahar `/tmp/nn-backups-r3/` me hain.
- Results (21 Dec 2026, parallel CPU contention ke saath):
  `test_gpt_longrun_registry.py` **20/20 OK** (401.8s contention me),
  `test_nn_api.py` **40/40 OK**, `test_gan_v6_registry.py` **15/15 OK**.
  Teeno exit code 0.

## Caveats / negatives (honest)

- Model quality nahi badli: val 1.6178 sabse kam hai lekin text ab bhi
  garbled hai, coherent sentence nahi banta, aur small-sample
  real-word 77.6% baseline `gpt-lrdecay` ke 83.5% se kam tha
  (±4–5pp noise). Bada real-word eval GPT agent ke paas hai — uske
  numbers aane par `measured` line update karni pad sakti hai.
- Identity guard shape/config par hai, provenance par nahi: baaki
  shipped GPTs (gpt/gpt-long/gpt-lrdecay) ka config bhi yahi hai, to
  agar demo JS file galti se kisi aur GPT ke weights se swap ho jaye
  to loader use pakdega nahi (header comment check jaan-boojh kar
  nahi lagaya — brittle hota). Local raw JSON ke against parity test
  is swap ko pakad lega jahan raw JSON maujood hai.
- `Text.generate` ke purane semantics nahi badle (maslan negative
  `n_new` prompt hi wapas karta hai) — baaki entries se consistent
  rakha, scope se bahar tha.
- Push abhi nahi hua: GitHub par maujood `src/nn.py` purana hai, to
  asal fresh clone (GitHub se) me ye tabhi chalega jab Boss ki haan
  ke baad push hoga. Local proof repo-path files ki copy par hai.
