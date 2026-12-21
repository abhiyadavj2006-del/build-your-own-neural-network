# Fresh-clone use-ready + README/docs audit — 21 Dec 2026 (hissa 4)

Boss: "Puri tarah se isko use ke liye taiyar karo". Local work only:
**koi git push nahi, koi HF upload nahi, live demo untouched.**
Ye push-ready record hai; push ka faisla Boss/coordinator ka.

## Method (fresh-clone simulation)

- Source of truth: `~/workspace/neural-network.muse-github-snapshot-sync.json`
  ke 35 entries ke **union = 248 pushed paths**. Sirf wahi files
  `/tmp/fresh-clone-nn/` me copy ki (29 MB). Local-only files
  (raw GAN/GPT-longrun weights, `data/mnist.npz`, checkpoints, logs,
  `src/gan_v2.py`, `docs/` ke 4 notes, `tools/verify_gan_v2.py` aadi)
  copy me **nahi** aaye.
- **Caveat:** copy me file *content* current local hai (sync record
  sirf paths deta hai, purana content nahi). Isliye `src/nn.py`
  (parallel agent ka aaj ka gan-v6 registry edit) aur `src/gpt.py`
  (dropout code, Dec 11 — last push entry 22 ke baad ka ho sakta hai)
  push-ready content ke saath test hue, GitHub par abhi wale purane
  content ke saath nahi. Path-set GitHub ka hai, content push-ready.
- Do variants test hue: (A) current-GitHub path-set jaisa hai;
  (B) push-ready variant = A + `src/gan_v2.py` + latest `src/nn.py`.
- Machine: Python 3.12.3, numpy 1.26.4 present (sirf CIFAR unpickle
  ke liye chahiye), internet on (downloads hue). Durations is
  shared machine ke hain, parallel agents ke load ke saath — order
  of magnitude samjho, guarantee nahi.

## Registry sweep — har load() actually load + 1 prediction/generation

Variant A (current GitHub paths): **11/15 OK**.
Variant B (+`src/gan_v2.py`): **12/15 OK** (gan-v6 jud gaya).

| model | load | prediction | note |
|---|---|---|---|
| mnist | OK 0.01s | blank→5 | |
| mnist-cnn | OK | blank→8 | |
| digit-cnn | OK | blank→1 | |
| fashion | OK | blank→Sandal | |
| fashion-cnn | OK | blank→Sandal | |
| cifar10 | OK | blank→frog | weights repo me; data download alag |
| gpt | OK | "To be thar thar…" | garbled, jaisa documented |
| **gan** | **FAIL** | — | `data/gan_model.json` gitignored/local; error HF download/retrain saaf kehta hai |
| letters | OK | blank→L | |
| words | OK | blank strip→"" | |
| gpt-long | OK | "To be the with the shall" | |
| gpt-lrdecay | OK | "To be the people, and the" | |
| **gpt-longrun** | **FAIL** | — | raw JSON local-only; error retrain/copy/`gpt-lrdecay` saaf kehta hai; demo JS Python loader nahi padhta |
| **gan-v2** | **FAIL** | — | `src/gan_v2.py` **aur** `data/gan_v2_model.json` (9.2 MB) dono kabhi push nahi hue. Error galat kehta hai "ships in this repo" — **flag: ya push list me dono jodo, ya error wording badlo (nn.py owner)** |
| gan-v6 | A: FAIL `ModuleNotFoundError: gan_v2` / B: OK 0.58s | digit 7 generate OK, disc 0.446 | weights `demo/gan_v6_weights.js` repo me hain, lekin `src/gan_v6.py:92` `gan_v2` import karta hai — **`src/gan_v2.py` push list me jodna zaroori, warna fresh clone me gan-v6 bhi toota hai** |

Import audit (pushed `src/*.py`): ekmatra missing module `gan_v2`
hai — `gan_v3/v4/v5/v6.py` aur `nn.py` use import karte hain.
`wordrec.py` ke benchmark/tool imports pushed files se resolve
hote hain (words load OK proof hai).

## Quickstart + examples (clean copy me actual run)

| command | exit | time | result |
|---|---|---|---|
| `python3 quickstart.py` | 0 | 45.5s | XOR 4/4, MNIST-quick ok (11,490,434 B download 5.8s), GPT sample garbled-as-stated |
| `examples/xor_example.py` | 0 | 1.2s | 100% (4/4), loss 0.000412 |
| `examples/iris_example.py` | 0 | 4.2s | train 98.3% (118/120), test 100% (30/30) |
| `examples/regression_example.py` | 0 | 2.2s | R²=**0.999** (README 1.00 kehta tha — fix kiya) |
| `examples/gpt_example.py` | 0 | 105.6s | garbled-as-stated; train-own val 3.37→4.40 (tiny data overfit); n_new 80→40 karke halka kiya, status text update |
| `examples/digit_example.py` | 0 | 52.0s | mnist-cnn 99.5%/200, mnist 98.5%/200, train-own 51.0% |
| `examples/fashion_example.py` | 0 | 43s | ~31 MB download, fashion-cnn 87.0%/200, fashion 87.0%/200 |
| `examples/cifar_example.py` | 0 | 519s | 170,498,071 B download 423.9s (toronto.edu slow), phir 63.0%/100 test images (full 10k: 52.18%); numpy sirf unpickle ke liye |
| `examples/gan_example.py` (purana) | **1** | 0.3s | `FileNotFoundError: data/gan_model.json` — rewrite kiya |
| `examples/letter_example.py` (purana) | 0 lekin **misleading** | 6.9s | letters model ko digit images khilaye, predictions [9,25,11,14,24] vs true [7,2,1,0,4], "pending" text — rewrite kiya |
| `examples/word_example.py` (purana) | 0 lekin stale | 5.1s | digits par demo, "pending" text — rewrite kiya |
| `examples/quickstart_example.py` | — | — | quickstart.py ka thin wrapper hai; alag se nahi chalaya (wahi code path quickstart run se proven) |

### Fixes ke baad dobara run (clean copy)

| command | exit | time | result |
|---|---|---|---|
| `examples/letter_example.py` (naya) | 0 | 2s | real EMNIST check vectors, **10/10**, koi download nahi |
| `examples/word_example.py` (naya) | 0 | 1s | SPEAK/CAUSE/HENCE teeno sahi (check vectors, benchmark nahi — example me saaf likha), koi download nahi |
| `examples/gan_example.py` (naya, variant A) | 1 | 0s | clear Hinglish gap message + demo link (crash nahi) |
| `examples/gan_example.py` (naya, variant B) | 0 | 3s | gan-v6 readable 7 aur 3 ASCII me, disc ~0.43-0.45 caveat ke saath |

Letter vectors ka bada check bhi kiya: routed check vectors 40
(raw+canvas) par main model 35/40 — I→L jaise honest misses ke saath.

## README/docs audit — kya galat tha, kya fix kiya

Headline numbers benchmark JSON files se match verify hue:
MNIST MLP 96.31% (9,631/10,000), CNN 98.17% (9,817/10,000),
Fashion 84.85/86.43, CIFAR 52.18% (5,218/10,000), letters
88.45% raw (18,398/20,800) / 88.11% canvas, GPT val 2.4438 /
1.9131 / 1.7238 / longrun best 1.6178 @14,250 real-word 77.6%
vs 83.5%, GAN v6 critic 99.0% (198/200) / independent MLP 97.0%
CNN 96.2%. Ye sab sahi the, chhue nahi.

Fix kiye gaye stale/galat items (`README.md`):
1. Test count: "445/445" aur "(372 tests)" dono stale the — exact
   count claim hataya, suite chalane ka command diya (count badhta
   rehta hai; 453 `def test` pushed tests me ginne par mile, lekin
   suite ka official count HEALTH hissa dega).
2. Load list adhoori thi: `digit-cnn`, `fashion-cnn`, `gan-v6`
   missing the; `gan`/`gan-v2`/`gpt-longrun` bina fresh-clone
   caveat ke ready dikh rahe the. Ab beginner path
   (clone → quickstart → `sys.path` ke saath load snippet) +
   15-model fresh-clone status imaandaari se likha hai.
3. `python3 -c "from nn import list_models"` repo root se fail
   hota tha (nn `src/` me hai) — `PYTHONPATH=src` wala sahi
   command diya, clean copy me verify kiya.
4. Demo URL purana github.io tha (abhiyadav.cv par redirect hota
   hai) — ab https://abhiyadav.cv/demo/ (+ /gpt.html, /gan.html).
   Curl check: abhiyadav.cv/ 200, /demo/ 200, HF gan-mnist 200,
   GitHub repo 200.
5. Regression R² 1.00 → 0.999 (measured).
6. GAN v1 table row "demo/gan.html HF se weights fetch karta hai"
   stale tha — ab v6 page + HF/local-only sach likha hai.
7. Structure tree: gan_v4 "in progress" → completed; registry
   "12 models" → 15; `demo/gan.html` vanilla → v6 +
   `gan_v6_weights.js` entry; `data/cnn_digit_model.json` entry
   joda; `gan_v2_model.json` par needs-file note.
8. README me mention lekin fresh clone me missing files:
   `src/gan_v2.py`, `data/gan_v2_model.json`, `data/gan_v4_model.json`
   (table me "not pushed" likha hai — sahi), `data/gan_v6_full_model.json`
   (local/HF — sahi context me), `data/gan_v4_checkpoint_mid.json`
   (local me bhi nahi mila — checkpoint naam shayad badla hai,
   GAN owner confirm kare), `docs/gan_v2_notes.md`,
   `tools/verify_gan_v2.py`, `tools/verify_letter_model.py`
   (teeno local me hain, push nahi hue — ya push karo ya README
   se reference hatao; maine references chhode hain kyunki ye
   push-ready list ke candidate hain, coordinator decide kare).

Docs: `docs/` me sirf `gpt_long_notes.md` pushed hai — usme
21 Dec status header joda (integration ho chuka, naye models).
Baaki 4 notes (`easyuse`, `gan_v2`, `letters`, `words`) local-only
aur stale hain (letters "still training" aadi) — bina update kiye
push mat karo.

Examples/quickstart fixes: `letter_example.py`, `word_example.py`,
`gan_example.py` rewrite (upar proof); `gpt_example.py` status +
halka generate; `regression_example.py` R² docstring;
`quickstart.py` next-steps me letter example + sahi
`PYTHONPATH=src` load command. Backups repo ke bahar:
`/tmp/nn-backup-hissa4/` (README, quickstart, examples/, docs/).

## Push-ready changed paths (hissa 4)

- `README.md`
- `quickstart.py`
- `examples/letter_example.py`, `examples/word_example.py`,
  `examples/gan_example.py`, `examples/gpt_example.py`,
  `examples/regression_example.py`
- `docs/gpt_long_notes.md`
- `benchmarks/use_ready_fresh_clone_2026-12-21.md` (ye report)
- `benchmarks/use_ready_progress_2026-12-21.md` (appended lines)

**Push list me jodne ki sifarish (dusre hisso ke files, coordinator
decide kare):** `src/gan_v2.py` (bina iske gan-v6/gan-v2/v3/v4/v5
fresh clone me import-fail), `data/gan_v2_model.json` (9.2 MB,
bina iske gan-v2 load-fail aur uska error jhooth bolta hai).

Round 2 (fixes ke baad, variant B clean copy, datasets cached):
quickstart exit 0 31s; xor/iris/regression/digit/fashion sab exit 0
(fashion cached 10s, digit 22s); gpt_example naya exit 0 80s.
Beginner snippet README se word-for-word follow kiya:
`sys.path.insert(0,"src")` + load('mnist-cnn') summary OK,
load('gan-v6').generate(n=8, digit=7) 8x784 OK,
`PYTHONPATH=src python3 -c list_models` OK.
`python3 -m py_compile quickstart.py examples/*.py` OK.

## Remaining gaps (honest)

- `load("gan")` aur `load("gpt-longrun")` fresh clone me ab bhi
  nahi chalte — by design documented hain, error saaf hai, lekin
  "har model one-line" wala vaada in do par pura nahi hota.
  gpt-longrun ka JS-weights Python loader banana agla natural kaam hai.
- CIFAR example ko 170 MB download + numpy (sirf unpickle) chahiye;
  fashion ko ~31 MB, MNIST examples ko 11.5 MB pehli baar.
- GPT example ~1-2 min leta hai (pure Python); quickstart ~45 s.
- Test-suite ka exact current count is report me claim nahi kiya
  (HEALTH hissa chala raha hai).
- Windows par kuch nahi test hua (ye Linux VM hai) — Boss ke
  laptop par quickstart ek baar chalana baki proof hai.
- "Perfect/ready" claim nahi: upar ke gaps ke saath, jo chalaya
  wahi likha hai.
