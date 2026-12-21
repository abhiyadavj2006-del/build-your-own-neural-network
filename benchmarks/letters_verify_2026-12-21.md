# Letters numbers verify — 21 Dec 2026 (hissa 2, round 2)

Sawaal: `src/nn.py` docstring letters **88.45%** kehta tha, registry
**87.79%**. Kaun sahi hai? Jawab: dono kabhi sahi the — alag models ke
numbers hain, registry stale tha.

## Teen numbers, teen cheezein

| Number | Kya hai | Source |
|---|---|---|
| 87.79% raw (18,260/20,800) / 87.40% canvas | Purana **3-epoch** letter model | `benchmarks/continuous_work_log.md`, `benchmarks/export_letters_cont5.py` |
| **88.45% raw (18,398/20,800) / 88.11% canvas (18,327/20,800)** | Shipped **5-epoch main model** — yahi `load("letters")` deta hai | `benchmarks/emnist_letter_results.json`, `data/emnist_letter_model.json` metadata (`epochs: 5`) |
| 88.41% raw (18,390/20,800) / 88.39% canvas (18,386/20,800), G 71.4%, Q 74.0% | Browser **demo** ka pair-specialist (LI/GQ) + GQ bias +0.75 wrapper | `benchmarks/gq_ship_results.json`, `benchmarks/verify_gq_ship.py`, `demo/cnn_letter.js` |

Caveat jo ab registry/docstring me saaf likha hai: Python
`load("letters")` me demo wrapper **nahi** hai — Python number
88.45/88.11 hai, demo number 88.41/88.39. Dono ko ek dusre ki jagah
quote karna galat hoga.

## Aaj ka re-eval (public path se, full dataset)

`benchmarks/letters_verify_2026_12_21.py` — `nn.load("letters")` →
`CNN.predict`, **full EMNIST Letters test set, 20,800 images**,
canonical order (`data/emnist/`, gitignored dataset; weights
`data/emnist_letter_model.json` repo me hai, md5
`745e72ef2398eadec001a7bb67bc70f7` — gq_ship ke before/after md5 se
same, matlab weights chhue nahi gaye).

- **RAW 88.45% (18,398/20,800)** — recorded number se exact match.
  Raw = upright 28×28 seedha `predict()` me (CNN ka 2×2 downscale).
- **CANVAS 88.11% (18,327/20,800)** — exact match. Canvas =
  deterministic `canvas_transform(jitter=False, seed 0)` pehle,
  wahi definition jo `tools/verify_letter_model.py` use karta hai.
- Weak letters (canvas, main model): G 67.2%, L 67.4%, Q 73.4%,
  I 77.0%, R 82.9% — baaki sab ≥85%. Demo wrapper G ko 71.4% aur
  Q ko 74.0% tak le jata hai, lekin raw overall thoda girta hai
  (88.45→88.41) — wrapper canvas/drawing ke liye hai, raw ke liye nahi.
- Machine-readable: `benchmarks/letters_verify_2026-12-21.json`
  (per-class raw+canvas dono).

Negative / limit: ye EMNIST test accuracy hai — asli haath ki drawing
canvas par isse alag (aam taur par kam) hogi; canvas transform uska
proxy hai, guarantee nahi. Fresh clone me ye eval dobara nahi chal
sakta jab tak EMNIST dataset download na ho (`data/emnist/`
gitignored hai) — lekin `load("letters")` khud repo weights se
fresh clone me chalta hai.

## Words (task 4) — same protocol re-eval

Python pipeline (`src/wordrec.py`, plain letter CNN, demo wrapper
nahi), `benchmarks/run_words.py` wala exact protocol (seed 2026,
200 synthetic words, EMNIST test letters se bane), `word_results.json`
overwrite kiye bina:

- Normal spacing (gap 2–6px): **100/200 = 50.0%** word accuracy,
  letters 831/951 = 87.38%, segmentation errors 1/200 — recorded
  numbers exact reproduce.
- Tight spacing (gap 0–1px): **100/200 = 50.0%**, letters
  823/947 = 86.91%, segmentation errors 2/200 — exact reproduce.
- Demo wrapper same 200 words par 51.5% (103/200) hai
  (`gq_ship_results.json`) — registry `words` measured me ab ye
  farak likha hai, taaki Python user 51.5% expect na kare.
- Fresh-clone honesty: `load("words")` ke saare files GitHub par
  hain (hissa-4 sweep copy me load + blank-strip predict verify);
  registry `needs` me transitive imports
  (`tools/export_digit_model.py`, `tools/synth_digits.py`,
  `src/wordrec.py`) bhi jod diye, taaki koi file gayab ho to clear
  registry error aaye, bare ImportError nahi.

## Registry edge cases — mile aur fix hue (`src/nn.py`)

1. **Letters registry stale** 87.79/87.40 → 88.45/88.11 + demo
   wrapper caveat + 3-epoch history note. Docstring aur Words
   summary bhi same caveat ke saath.
2. **`load()` bad names**: `load(["mnist"])` cryptic
   `TypeError: unhashable` deta tha; ab har non-string/unknown naam
   ek hi clear `ValueError` (ready names ki list ke saath).
   Case/whitespace variants (`" MNIST "`, `"LETTERS"`) ab load
   hote hain. Khali pending par dangling "Still training: ." hata.
3. **gan-v6 generate silent truncation**: `digit=7.9` chup-chaap 7
   ban jata tha; `digit="7"`, `digit=True`, `digits=[7.9]`,
   `digits="7"`, `n=True` sab accept hote the. Ab strict int
   validation (`ValueError`). `digit=10/-1`, `n=0/-1`,
   `digits=[]`, digit+digits dono — pehle bhi sahi error dete the,
   ab bhi. Seed-repeat determinism verify (digit wala aur
   random-digit wala dono paths).
4. **ImageGen.generate(n=0)** chup-chaap `[]` deta tha; ab wahi
   strict positive-int check.
5. **CNN.predict 26× slow bug**: argmax key har class ke liye
   `forward()` dobara chalata tha — letters par 26 forward/image
   (100 images = 20.3s parallel load me). Ab 1 forward/image,
   answers identical (full 20,800 eval exact match iska proof hai).
6. **gan-v2 / gan-v6 fresh-clone jhooth** (hissa-4 flag):
   `src/gan_v2.py` + `data/gan_v2_model.json` (9.2 MB) kabhi GitHub
   push nahi hue, phir bhi error kehta tha weights "ship in this
   repo". Ab gan-v2 `local_only` + honest `missing_help`
   (push candidate), aur gan-v6 `needs` me
   `src/gan_v2.py` (+v4/v5/v6) `needs_help` ke saath — fresh clone
   me `ImportError` ki jagah clear `FileNotFoundError` jo batata
   hai file push honi baaki hai. `list_models()` fresh_clone
   column bhi gan-v6 par ye caveat dikhata hai. **Push ke baad**
   gan-v2 ka `local_only`/`missing_help` aur gan-v6 ka
   `needs_help` hatana hoga — code comments me ye likha hai.
7. `list_models()` 15 rows: har row ke kind/status/what/measured/
   fresh_clone sane — test se pin kiya.

## Tests

- Naye: `tests/test_letters_registry_edge.py` — **17/17 pass**
  (letters numbers pin, stratified 520-image sanity floor,
  load edge cases, list_models rows, gan-v6/ImageGen generate
  edge + determinism, gan-v2/gan-v6 unpushed honesty,
  CNN single-forward).
- `tests/test_gan_v6_registry.py` — **15/15 pass** (list_models
  test nayi gan-v2/gan-v6 honesty ke hisaab se update).
- `tests/test_nn_api.py` — exit 0 (poora file).

## Flag (mere ownership ke bahar, edit nahi kiya)

- `docs/letters_notes.md` (5 jagah) aur `docs/words_notes.md`
  (2 jagah) me ab bhi purana 87.79%/87.40% hai — docs owner fix kare:
  shipped 88.45/88.11 main, demo wrapper 88.41/88.39.
- Push manifest candidates (coordinator): `src/gan_v2.py`,
  `data/gan_v2_model.json` — inke bina fresh clone me gan-v2 aur
  gan-v6 dono fail hain (gan-v6 ke weights repo me hain, code
  dependency atki hai). Push ke baad upar wala registry cleanup.

Koi perfect/final claim nahi: letters weak classes (G/L ~67% canvas)
asli limit hain, words 50% experimental hai, aur gan-v2/gan-v6
fresh-clone push par atka hai.
