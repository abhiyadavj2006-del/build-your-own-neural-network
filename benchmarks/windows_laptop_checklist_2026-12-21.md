# Windows laptop test checklist — Boss ke liye (21 Dec 2026)

Easy Hinglish, kadam-dar-kadam. (21 Dec subah refresh: saare
number/expected output asal code se dobara milaye gaye hain;
Windows asal test abhi bhi **nahi** hua hai.) Kul samay-andaaza
**11–17 minute**
(clone/pull ka samay alag; optional xor example aur screenshot
bhejna iske upar hai). Ye asal Windows proof hoga — abhi tak
Windows par end-to-end test **nahi** hua hai, sirf Linux par verify
aur code ki static audit hui hai
(`benchmarks/windows_path_audit_2026-12-21.md`).

## ⚠️ Pehli shart — push ke baad hi chalegi

**Ye checklist tabhi kaam karegi jab push ho jaye.** Khaas taur par
ye trio GitHub par land hona chahiye:

- `src/nn.py`
- `src/gan_v2.py`
- `data/gan_v2_model.json` (9.64 MB)

Push se pehle chalaya to `load('gan-v6')` aur gan example fresh
clone me fail honge — wo Windows ki galti nahi, push baaki hone ka
natija hoga. Push ki khabar milne ke **baad** hi shuru karo.
21 Dec subah ke refresh tak push **nahi** hua hai — Boss ki haan
aur faislon ki list (29 groups tak) baaki hai, isliye tab tak ye
checklist chalane ki koshish mat karo.

Shart ke do hisse hain:

- **(a) Main kadam ke liye:** upar wala trio land hona lazmi hai.
  Isi par neeche ke `PYTHONPATH=src` wale kadam chalenge.
- **(b) Package-roop try aur saaf list ke liye:** coordinator
  confirm kare ki usi push me **package-load fix** aur
  **registry-cleanup patch** bhi gaye hain. Ye dono alag patch
  hain — sirf trio file-naam se inka land hona pakka nahi hota.
  Agar ye na gaye hon, to aakhir me package-roop try
  (`import src.nn` se seedha load) ka fail hona, ya kadam 4 ki
  list me `gan-v2`/`gan-v6` ke neeche safai-baaki wali line
  aana, Windows ki galti **nahi** mana jayega — screenshot bhej
  do, bas.

## Taiyaari (2 minute)

1. Pehle terminal kholo — **Command Prompt (cmd)** ya
   **PowerShell**, jo aasan lage. `.py` file par double-click mat
   karo (window band ho jayegi, output dikhega nahi).

2. Repo ko **chhote path** par rakho, OneDrive wale folder ke bahar
   (maslan `C:\nn\`). Naya clone ho to pehle wo folder banao, usme
   jao, **phir** clone karo — is kram se repo wahi banega jahan
   neeche `cd` karega:

   - cmd:

     ```
     mkdir C:\nn
     cd /d C:\nn
     git clone https://github.com/abhiyadavj2006-del/build-your-own-neural-network.git
     ```

   - PowerShell:

     ```
     mkdir C:\nn
     cd C:\nn
     git clone https://github.com/abhiyadavj2006-del/build-your-own-neural-network.git
     ```

   (`mkdir` par "already exists" aaye to ghabrana nahi — folder
   pehle se hai, bas `cd` wala kadam kar lo.)

   Clone ~39 MB purana andaaza hai (working tree) — ye number
   abhi taaza-naapa nahi hai, final push ke baad badal sakta hai
   aur coordinator push ke saath naya number dega; clone ka size
   isse alag aaye to use fail mat samjho. Clone/pull ka samay
   internet par nirbhar hai. Push me `.gitattributes` gaya ho to
   text file Windows par bhi LF line-ending me aayengi (CRLF me
   nahi badlengi) — ye normal hai, kuch karna nahi hai.

   Pehle se clone hai to pehle usi repo folder me `cd` karo
   (kadam 3 wala command), **phir** `git pull` chalao, taaki push
   wala naya code aa jaye. Bina `cd` kiye `git pull` chalaya to wo
   galat folder me chalega ya fail hoga.

3. Repo folder ke andar jao (path apna wala likho; naya clone
   upar wale kram se kiya hai to yehi path hoga):

   - cmd: `cd /d C:\nn\build-your-own-neural-network`
   - PowerShell: `cd C:\nn\build-your-own-neural-network`

4. Trio sach me aaya hai, ye dekh lo — teeno file:

   - cmd: `dir src\nn.py src\gan_v2.py data\gan_v2_model.json`
   - PowerShell: `ls src\nn.py, src\gan_v2.py, data\gan_v2_model.json`

   **Expected:** teeno file dikhein, `gan_v2_model.json` ka size
   9,636,829 bytes ke aas-paas ho. "File Not Found" aaye to push/pull
   adhoora hai — wahin ruk jao aur screenshot bhej do, aage ke kadam
   mat chalao.

   Ek baat aur: purane clone me `src\nn.py` pehle se hota hai, isliye
   sirf file dikhne se ye pakka nahi hota ki naya version (package-
   load fix samet) aa gaya hai. Isliye ye bhi chalao:

   ```
   git log -1 --oneline
   ```

   Push ki khabar ke saath coordinator jo commit line dega, usse
   is output ko milao. Dono mil jayein to sahi commit par ho.
   Coordinator ne commit line na di ho, ya output na mile, to
   `git log` wali line ka screenshot bhej do — khud andaaza mat
   lagao.

> **Har kadam ka niyam:** fail ho to screenshot me **command wali
> line + poora error/traceback (khaaskar aakhri 3–4 lines)** dono
> dikhne chahiye. Sirf aakhri line ka screenshot kaafi nahi hota.

---

## Kadam 1 — Python hai ya nahi (1 minute)

```
python --version
```

**Expected:** `Python 3.x` chhape (3.8 ya usse upar chahiye).

**Fail ho to:** Microsoft Store khul jaye ya "not recognized" aaye,
to ye chalao:

```
py --version
```

`py` chal jaye to **aage ke har command me `python` ki jagah `py`**
likho. Dono fail hon to dono ka screenshot bhej do.

## Kadam 2 — `import src.nn` package roop (1 minute)

Ye `PYTHONPATH` set karne se **pehle**, nayi terminal window me
chalao (repo folder se; dobara chalana ho to bhi nayi window lo,
taaki purani window me set `PYTHONPATH` asar na kare):

```
python -c "import src.nn as nn; print(len(nn.MODEL_REGISTRY))"
```

**Expected:** sirf ek number chhape —

```
15
```

**Fail ho to:** poora traceback screenshot me bhej do.

> Note: ye kadam sirf import ki jaanch hai, par iska matlab ye
> nahi ki package roop se load chalega hi nahi. Push ke baad
> (trio ke saath package-load fix land hone par) bina
> `PYTHONPATH` ke `import src.nn` se `load('gan-v6')`,
> `load('gan-v2')` aur `load('words')` bhi chalna chahiye —
> Linux par ye jaancha gaya hai. Is checklist ke load wale
> kadam phir bhi neeche `PYTHONPATH=src` wale roop se hain —
> wahi asal istemal ka roop hai, aur Windows par package-roop
> load is checklist se prove nahi hoga.

## Kadam 3 — Quickstart (1–3 minute, pehli baar internet chahiye)

```
python quickstart.py
```

Pehli baar MNIST 11.49 MB download hoga, isliye internet chahiye.
Samay-andaaza: pehli baar ~45 second, baad me ~20–26 second; dheere
laptop ya slow internet par zyada lage to normal hai.

**Expected — ye lines dikhni chahiye:**

- `XOR accuracy: 100% (4/4)`
- `loaded MNIST: 200 train / 100 test images`
- Aakhir me: `QUICKSTART DONE in ...s -- XOR 4/4, MNIST-quick ok, GPT sample ok`

MNIST ka % exact milane ki koshish mat karo — ye chhota smoke test
hai, % kam aana normal hai. GPT wala text garbled aayega, wo bhi
normal hai (sirf 30 steps ki training hai).

**Fail ho to:**

- `RUKA / STOPPED: MNIST download nahi ho paya` aaye to ye internet
  ki baat hai — internet jod kar wahi command dobara chalao. Kuch
  delete mat karo, adhoori file khud saaf ho jati hai.
- Traceback (laal/`Traceback` wali lines) aaye to poora screenshot
  bhej do.
- Aakhri `QUICKSTART DONE` line me `FAILED` shabd dikhe (maslan
  `XOR FAILED` / `MNIST-quick FAILED` / `GPT sample FAILED`) to
  bhi poora output screenshot me bhej do, pass mat samjho.

## Kadam 4 — `list_models` — kul 15 models (1 minute)

Pehle `PYTHONPATH` set karo (cmd aur PowerShell me farq hai):

- cmd: `set PYTHONPATH=src`
- PowerShell: `$env:PYTHONPATH = "src"`

Phir dono me yehi command:

```
python -c "from nn import list_models; print(len(list_models()))"
```

**Expected:**

- Pehli line: `Pre-trained models (load(name) -- zero training needed):`
- 15 model ke naam: mnist, mnist-cnn, digit-cnn, fashion,
  fashion-cnn, cifar10, gpt, gan, letters, words, gpt-long,
  gpt-lrdecay, gpt-longrun, gan-v2, gan-v6
- Aakhir me `Use one:  m = load('mnist') ...` wali line, aur uske
  baad akela number `15`

`gan` ke neeche "fresh clone: needs a local-only file" wali line
aana **expected** hai (gan v1 ke weights repo me nahi hain). Lekin
ye do linein expected **nahi** hain — inme se koi dikhe to
screenshot bhej do:

- `gan-v2` ke neeche: "fresh clone: needs a local-only file: ..."
  wali line (`gan` wali se milti-julti hai, par `gan-v2` ke neeche
  ye expected nahi hai)
- `gan-v6` ke neeche: "...not on GitHub as of 2026-12-21..."
  wali line

Inka matlab hai push ke baad wali safai baaki hai (load phir bhi
chal sakta hai, agla kadam bata dega).

> Dhyaan: `PYTHONPATH` sirf isi terminal window ke liye hai. Window
> band karke nayi kholi to kadam 4 ki pehli line dobara chalani
> hogi, warna `ModuleNotFoundError: No module named 'nn'` aayega.

## Kadam 5 — `load('gan-v6')` — 784 pixel (1–2 minute)

Usi terminal me (jahan `PYTHONPATH` set hai):

```
python -c "from nn import load; g = load('gan-v6'); img = g.generate(n=1, digit=7, seed=1)[0]; print(len(img), round(min(img), 3), round(max(img), 3))"
```

**Expected:** teen number chhapein, pehla **exact 784** ho
(28×28 image), baaki do −1 se 1 ke beech hon. Maslan is roop me:

```
784 -0.xxx 0.xxx
```

Yahi sabse bada Windows saboot hai: registry path + demo JS weights
+ gan code + frozen critic weights (`data/cnn_digit_model.json`),
chaaro Windows par chale.

**Fail ho to:** poora traceback screenshot me bhej do. Khaaskar
`FileNotFoundError` ya `ModuleNotFoundError` wali aakhri line
saaf dikhni chahiye.

## Kadam 6 — `load('gpt-longrun')` — garbled text (1–2 minute)

```
python -c "from nn import load; t = load('gpt-longrun'); print(repr(t.generate('To be, or not to be', n_new=30, seed=7)))"
```

**Expected:** ek line chhape jo `'To be, or not to be` se shuru ho
aur uske aage Shakespeare-jaisa **garbled** text ho (kul 49
character). Sahi sentence **nahi** aayega — garbled aana hi pass
hai, model chhota hai. Samay-andaaza: kuch second se 1–2 minute
(pure Python hai, laptop par nirbhar).

**Fail ho to:** poora traceback screenshot me bhej do.

## Kadam 7 — Ek example: gan (1 minute)

```
python examples\gan_example.py
```

**Expected:**

- `Digit 7, sample 1` aur `Digit 7, sample 2`, phir `Digit 3` ke
  do sample — har ek ke saath ASCII me bani digit ki tasveer
  (7 aur 3 padhne layak dikhne chahiye, mote/noisier honge)
- Har sample ke saath `P(real) = 0.xx` jaisa number — ye
  collapsed number hai, realism score nahi hai, ispar pass/fail
  mat taulo (example khud bhi yehi batata hai)
- Aakhri line: `Readable digits, real MNIST se mote/noisier ...`

**Fail ho to:** agar "Ye fresh-clone gap hai" wala message aaye to
matlab koi zaroori file repo me nahi aayi, aam taur par trio/push
adhoora — screenshot bhej do. Koi aur traceback aaye to wo bhi
poora bhej do.

Samay bache to ye bhi chala sakte ho (zaroori nahi):
`python examples\xor_example.py` — aakhir me
`Final accuracy: 100%` aana chahiye.

## Kadam 8 — Chaar halke tests (2–4 minute)

Ek-ek karke chalao. Har ek ke aakhir me `Ran N tests` aur `OK`
aana chahiye:

```
python tests\test_encoding_utf8.py
python tests\test_checkpoint.py
python tests\test_accel.py
python tests\test_edge_cases.py
```

| Test | Expected |
|---|---|
| `test_encoding_utf8.py` | `Ran 1 test` … `OK` |
| `test_checkpoint.py` | `Ran 28 tests` … `OK` |
| `test_accel.py` | `Ran 14 tests` … `OK (skipped=4)` hona chahiye — C wale 4 test **skip hona Windows par expected hai**, fail nahi |
| `test_edge_cases.py` | `Ran 42 tests` … `OK` |

Samay-andaaza: har test kuch second se ~1 minute. Poori suite
(`tests\run_tests.py`, kul 589 tests / 45 files) is checklist me
**mat** chalao — wo bhaari hai (~21–26 minute is machine par,
slow laptop par zyada; node ya dataset na ho to kuch test skip
honge, fail nahi), aur uska taaza poora run abhi baaki bhi hai.

**Fail ho to:** jis test me `FAILED` ya `ERROR` aaye, uska poora
output screenshot me bhej do (command wali line samet). Baaki test
phir bhi chala lo, taaki ek saath poori tasveer mile.

---

## Result kaise bhejna hai

Har kadam ke liye bas itna bata do: **pass / fail**. Saath me:

- Kadam 1 ka Python version (`Python 3.x` wali line)
- cmd use kiya ya PowerShell
- Fail wale kadam ka screenshot (command + poora error)
- Sab pass ho to bhi 3 screenshot: quickstart ki aakhri
  `QUICKSTART DONE` line, kadam 5 ki `784 ...` wali line, aur
  kadam 4 ka `15` — yahi Windows proof banega

## Jo is checklist se prove NAHI hoga (saaf sach)

- **C accelerator:** fresh clone me `src/accel/_matmul.so` (Linux
  file) hoga hi nahi; pure-Python fallback hi chalega. Matlab sahi jawab
  milega, par speed kam hogi. C ki speed Windows par prove nahi
  hogi, aur `build.sh` Windows par chalane ki koshish mat karo.
- **Browser demo:** https://abhiyadav.cv/demo/ alag cheez hai
  (browser me JavaScript). Ye checklist use prove nahi karti;
  phone/mobile par demo kaisa dikhta hai, wo bhi isse prove nahi
  hoga.
- **Baaki models:** sirf gan-v6 aur gpt-longrun load karke dekhe
  jayenge. Baaki 13 registry naam sirf list me dikhenge, unka load
  Windows par is checklist se prove nahi hoga. `load('gan')` fresh
  clone me fail hona expected hai (weights Hugging Face/local par
  hain) — use chalane ki zaroorat nahi.
- **Badi training / bade download:** Fashion (30.88 MB) aur CIFAR
  (170.50 MB) wale example is checklist me nahi hain.
- **Poori test suite:** sirf 4 halke test hain; poori suite ka
  Windows result isse prove nahi hoga.
- **`import src.nn` se seedha load (Windows par):** push ke baad
  package roop se `load('gan-v6')`, `load('gan-v2')` aur
  `load('words')` chalna chahiye — push commit wala
  package-load fix yahi theek karta hai, aur Linux par ye
  jaancha gaya hai. Par is checklist me package roop se sirf
  import jaancha gaya hai (kadam 2); load wale kadam
  `PYTHONPATH=src` roop se hain. Isliye Windows par
  package-roop load is checklist se prove nahi hoga — seema
  sirf itni hai, ye nahi ki woh chalega hi nahi. Khud try karo
  aur fail ho, to poora traceback screenshot me bhej do.

Ek aur aam Windows rukawat: kisi save/download par
`PermissionError` aaye to wo file kisi editor me khuli hogi ya repo
OneDrive folder me hoga — file band karo / repo OneDrive se bahar
rakho, phir wahi command dobara chalao.
