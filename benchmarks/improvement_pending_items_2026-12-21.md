# Improvement round Hissa 2 — pending items band (21 Dec 2026)

Boss, ye final report ke pending items ka kaam hai. **Push NAHI
hua, Hugging Face upload NAHI hua** — saare badlav sirf local
`~/workspace/neural-network/` me hain, push aapki haan ke baad
hoga. Perfect daava NAHI hai; jo proof nahi hai woh neeche saaf
likha hai. Badlav se pehle backup:
`benchmarks/backup_pending_2026-12-21/` (21 files, `.bak`).

## 1) README (S-3, S-4, S-8, 89.77%, NOT MET) — BAND

- **S-3 clone size:** dono jagah `~39 MB` hata kar `~41 MB`
  kiya, saath me asal naap likha: 21 Dec push-ready simulation
  me 317 files / 40,571,348 bytes (gan-v2 weights samet).
  Imaandaar seema: ye simulation ka naap hai; GitHub se asal
  fresh clone karke is round me dobara naapa NAHI gaya, isliye
  README me bhi wahi wording hai, pakka current-clone daava nahi.
- **S-4 fresh clone:** README ab kehta hai push ho chuka hai,
  trio (`src/nn.py` + `src/gan_v2.py` +
  `data/gan_v2_model.json`) repo me hai, aaj ka sach **14/15**
  hai (sirf `gan` v1 local/Hugging Face). Purane number
  imaandaari se history me likhe hain: push se pehle 11/15,
  beech wali simulation 12/15 — dono ab purane hain.
- **S-8 GAN range:** 6 jagah `96-97%` / `96–97%` hata kar har
  jagah exact ek samaan likha: **MLP 97.0% / CNN 96.2%**
  (independent classifiers, 1,000 fresh samples). Grep proof:
  purani range README me ab 0 baar.
- **89.77% temperature:** README ke demo GPT hisse me joda —
  default temperature 0.6, real-word 89.77% (1123/1251) vs
  0.8 par 83.19% (995/1196), +6.57pp, diversity kam, text
  0.6 par bhi garbled.
- **NOT MET:** GPT pilot wale hisse me literal likha —
  "literal verdict: **NOT MET** (dono pilot)".

## 2) favicon.ico 404 — BAND (local; live push ke baad)

- Candidate `benchmarks/favicon_candidate/favicon.ico`
  (1,218 bytes, sha256 `921cefa5...`) ko repo root
  `favicon.ico` aur `demo/favicon.ico` dono jagah rakha —
  teeno file ka sha256 ek samaan verify hua. Root wala
  `/favicon.ico` ka 404 band karega, demo wala `/demo/`
  ke liye hai.
- `.gitattributes` me `*.ico binary` rule joda.
- Imaandaar seema: live site par 404 tabhi band hoga jab ye
  push hoga; is round me live check/push NAHI hua.

## 3) Demo keyboard canvas gap — BAND (code + harness proof)

- XOR canvas (`demo/index.html` + `demo/script.js`): canvas
  ab Tab se focus hota hai (`tabindex=0`), arrow keys probe
  ghumati hain (Shift = bada step), Enter/Space wahi classify
  karta hai jo click karta tha, probe ka crosshair canvas par
  dikhta hai.
- Drawing canvas (`demo/digit.js`): Tab se focus, arrow keys
  pen ghumati hain, **Space dabaye rakh kar** arrow chalao to
  drawing banti hai, Enter guess sunata hai (aria-live).
  Pen ka orange ring HTML overlay hai, canvas par paint NAHI
  hota, isliye classifier ki ink kharab nahi hoti. Page par
  keyboard nirdesh bhi likhe hain. Script pins bump:
  `script.js?v=3`, `digit.js?v=10`.
- Proof: `node --check` saari demo JS par pass. Fake-DOM
  harness me asal handler chalaye: XOR ArrowRight (Shift) par
  "Probe at (0.60, 0.50)", Enter par "Point (0.60, 0.50) ->
  class 0"; digit pen Space+arrow se (140,140) se (164,148)
  gaya, ring ki position badli.
- Imaandaar seema: asal browser / screen-reader / Boss ke
  laptop par keyboard test NAHI hua. Harness me canvas ink
  record nahi hoti, isliye keyboard se bani drawing ka guess
  wahan verify NAHI hua — woh asal browser me hi proof hoga.
  GAN page ke button pehle se keyboard se chalte hain, GPT
  page par canvas hai hi nahi.

## 4) CIFAR/EMNIST checksum pin — BAND (local file se; fresh verify baaki)

Dono dataset local me maujood the, isliye download NAHI kiya;
usi file se checksum nikaal kar pin kiya:

- **CIFAR** (`src/nn.py`): `CIFAR_SHA256 =
  6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce`
  (tarball 170,498,071 bytes). `load_cifar10()` ab
  `_download(..., sha256=CIFAR_SHA256)` bhejta hai — cache ya
  download ka hash na mile to file accept nahi hogi. Proof:
  local tarball format validator pass + hash pin se exact
  match (chalakar verify kiya).
- **EMNIST** (`benchmarks/run_emnist_letters.py`):
  `EMNIST_SHA256` me 4 `.gz` files ke pin, `_verify_emnist_checksum()`
  function, cache par bhi aur nayi download par bhi
  (`.part` validate + pin, tabhi `os.replace`). Proof: 4/4
  local file format jaanch pass (raw size official count se
  exact) + pin match.
- **Saaf seema:** ye pin local files se liye gaye hain, fresh
  download se verify NAHI hue. Boss ke agle fresh download
  par hash milna chahiye; agar official file/mirror kabhi
  badle (EMNIST `.gz` dobara pack ho jaye) to saaf checksum
  mismatch error aayega aur pin taaza karna hoga — galat file
  chupke se accept nahi hogi, yehi pin ka kaam hai.
- Test: `tests/test_checksum_pin.py` update (CIFAR exact pin,
  loader wiring, EMNIST constants + mismatch error + local
  file match) — 6/6 pass.

## 5) Pool timeout wale 7 benchmark scripts — BAND

Jad ye thi: `pool.imap`/`pool.map` me seedha `timeout=`
hota hi nahi, isliye worker atak jaye to run bina seema
rukta tha. Fix har file me per-result timeout hai:

- 80-char GPT wale 5 (`gpt_big_eval_lib`, decoding-combo,
  decoding-sweep, temperature-confirm, temperature-sweep):
  agle result ke liye **600s** seema.
- `run_gpt_longgen` (200-char, sabse bhaari task): **900s**.
- `speed_bench.py`: poore parallel hisse par
  `map_async(...).get(300)` — 300s seema.
- Temperature-sweep me progress print bhi joda (pehle pool
  ke dauraan koi print nahi tha, hang dikhta hi nahi tha).
- Timeout par saaf Hinglish message ke saath run rukta hai
  aur kehta hai purani output par bharosa mat karo.
- **Proof me asal galti pakdi gayi:** pehle `next(it, 600)`
  likha tha, nakli-hang test ne dikhaya woh Python 3 me
  timeout hai hi nahi (woh default value hai) — 5s wala kaam
  poora chala. Sahi tareeka `_it.next(600)` hai; 6/6 file
  theek ki, phir proof: 5s wale nakli hang par TimeoutError
  **1.1s** me aaya, fast tasks [2,4,6] poore hue,
  `speed_bench` ka asal parallel function chhote size par
  sahi jawab [19,22,43,50] diya.
- Imaandaar seema: 7 script poore NAHI chalaye (har ek
  15-29 minute ka hai) — fix ka chhota proof upar hai, poora
  run proof nahi. Timeout number measured pace se bahut upar
  rakhe hain, phir bhi bahut dheemi machine par sahi run
  katne ka chhota jokhim kagaz par bacha hai.
- **Ek 8th file mili:** `benchmarks/pilot_model_levers_2026_12_21.py`
  me bhi bina timeout `pool.imap` hai. Ye parallel hisse ki
  nayi file lagti hai (aaj bani hai), isliye use chhua NAHI —
  us hisse ke kaam ke baad wahi 600s wala fix wahan bhi
  lagana hoga, warna ye gap wapas khula rahega.

## 6) Research/docs present-tense framing — BAND

- `research/RESEARCH.md`: historical note bada kiya — jo
  kaam present tense me "gap / in progress / not yet" likha
  hai woh 2 Dec 2026 ki haalat thi; full 60k MNIST, CIFAR,
  Fashion, EMNIST, GPT, GAN v6, autograd, C accelerator,
  live demo sab poora ho chuka hai, current number README
  me hain. Heading "Our current position" →
  "Our position then (historical)", "run is in progress" →
  "was in progress then (baad me poora ho gaya)".
- Docs ke status banner sach se milaye:
  `docs/easyuse_notes.md` (14/15 fresh clone, 11/15+12/15
  purani haalat), `docs/gpt_long_notes.md` (nn.py repo me
  hai, live demo temperature 0.6), `docs/gan_v2_notes.md`
  (gan_v2 trio repo me hai).
- `quickstart.py` ke print bhi sach se milaye (gan_example
  fresh clone me chalta hai, registry 14/15) — warna program
  khud purani baat bolta.
- Grep proof: `push-baaki / push pending / land hone par /
  not yet on GitHub` in files me ab 0.

## Chalaye gaye tests (asal result)

- `tests/test_checksum_pin.py` — Ran 6, OK.
- `tests/test_digit_demo.py` — Ran 4, OK (52.8s).
- `tests/test_demo_gan.py` — Ran 5, OK.
- `tests/test_cifar_tar_safety.py` — Ran 7, OK.
- `tests/test_download_recovery.py` — Ran 15, OK.
- `node --check` — saari `demo/*.js` pass.
- `py_compile` — quickstart + 7 pool scripts pass.
- Poori suite (590) is round me NAHI chalayi — sirf sambandhit
  tests chalaye hain, ye seema saaf hai.

## Badli hui files (push-ready list, Boss ki haan ke baad)

| File | Size (bytes) |
|---|---:|
| `README.md` | 102,742 |
| `.gitattributes` | 1,239 |
| `favicon.ico` (nayi) | 1,218 |
| `demo/favicon.ico` (nayi) | 1,218 |
| `demo/index.html` | 15,050 |
| `demo/script.js` | 6,756 |
| `demo/digit.js` | 31,446 |
| `src/nn.py` | 128,867 |
| `benchmarks/run_emnist_letters.py` | 56,089 |
| `tests/test_checksum_pin.py` | 7,090 |
| `benchmarks/gpt_big_eval_lib_2026_12_21.py` | 17,528 |
| `benchmarks/run_gpt_decoding_combo_2026_12_21.py` | 6,869 |
| `benchmarks/run_gpt_decoding_sweep_2026_12_21.py` | 6,744 |
| `benchmarks/run_gpt_longgen_2026_12_21.py` | 6,814 |
| `benchmarks/run_gpt_temperature_confirm_2026_12_21.py` | 7,300 |
| `benchmarks/run_gpt_temperature_sweep_2026_12_21.py` | 7,757 |
| `benchmarks/speed_bench.py` | 13,574 |
| `research/RESEARCH.md` | 37,835 |
| `docs/easyuse_notes.md` | 25,339 |
| `docs/gpt_long_notes.md` | 17,751 |
| `docs/gan_v2_notes.md` | 16,636 |
| `quickstart.py` | 9,605 |
| `benchmarks/improvement_pending_items_2026-12-21.md` (ye report) | — |

Backup folder `benchmarks/backup_pending_2026-12-21/`
push NAHI karna hai (local suraksha copy hai).

## Bacha hua / imaandaar negatives

1. Push Boss ki haan ke baad hoga; favicon 404 aur keyboard
   demo live tabhi honge.
2. Clone size simulation naap hai, asal GitHub fresh clone
   is round me naapa NAHI gaya.
3. CIFAR/EMNIST pin fresh download se verify baaki hai.
4. Keyboard asal browser/screen-reader/laptop par test baaki.
5. Pool scripts poore nahi chalaye; 8th file
   `pilot_model_levers_2026_12_21.py` me timeout fix baaki.
6. Poori 590-test suite is round me nahi chalayi.
