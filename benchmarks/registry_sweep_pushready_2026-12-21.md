# Push-ready fresh-clone registry sweep + gan v1 check — 21 Dec 2026 (hissa 2, round 4)

Boss order: neural-network ko poori tarah use-ready, 21 Dec 10:00 IST tak.
**Koi git push nahi, koi HF upload nahi.** Ye sirf local proof hai ki
push ke baad fresh clone me registry kaisa chalega.

## Verdict: 14/15 CONFIRMED (push-ready copy me)

Push-ready copy = GitHub par pushed 248 paths (sync record
`~/workspace/neural-network.muse-github-snapshot-sync.json` ke 35 entries
ka union) current local push-ready content ke saath, **plus**
`src/gan_v2.py` + `data/gan_v2_model.json` (dono verified push
candidates). Kul 250 files, 38,690,540 bytes, clean copy
`/tmp/registry-sweep-pushready-2026-12-21/`.

Har model alag subprocess me, cwd = clean copy, `PYTHONPATH=<copy>/src`,
`load(name)` + 1 prediction/generation. Sirf **`gan` (v1) FAIL** hua —
baaki 14/14 load + predict/generate OK. Yani "push ke baad 14/15
fresh-clone" wala claim **sach hai**, shart ye hai ki push me
`src/nn.py` (current) + `src/gan_v2.py` + `data/gan_v2_model.json`
teeno jayein.

### Caveats (100% real)

- Sync record sirf **paths** deta hai, purana GitHub content nahi —
  copy ka content current local push-ready hai. Ye "push ke baad"
  ki simulation hai, "GitHub par abhi" ki nahi. Aaj ke GitHub
  path-set par gan-v2 + gan-v6 dono fail hote hain (pichla sweep:
  11/15; gpt-longrun ab JS-first hai isliye aaj ke paths + naye
  `nn.py` par 12/15, + gan_v2 files par 14/15).
- Classifier predictions blank (all-zero) image par hain — ye
  load+forward smoke proof hai, accuracy ka saboot **nahi**.
  Accuracy numbers registry/benchmarks me pehle se measured hain.
- Text generations garbled hain, jaisa documented hai — sweep sirf
  ye prove karta hai ki load+generate chalta hai.
- `gan-v2` discriminate 0.970 single-sample par degenerate hai
  (minibatch features) — fool-rate mat samjho. `gan-v6`
  discriminate 0.446 collapsed discriminator hai — realism score
  nahi. Dono caveats registry me pehle se likhe hain.
- Times is shared machine ke hain (parallel agents chal rahe the),
  order-of-magnitude samjho.

## Sweep table (15/15 verdicts)

| model | verdict | load | 1 prediction/generation (exact output) |
|---|---|---|---|
| mnist | OK | 0.30s | blank 784 → `5` (max proba 0.308) |
| mnist-cnn | OK | 0.28s | blank 784 → `8` (0.151) |
| digit-cnn | OK | 0.33s | blank 784 → `1` (0.179) |
| fashion | OK | 0.31s | blank 784 → `Sandal` (0.725) |
| fashion-cnn | OK | 0.31s | blank 784 → `Sandal` (0.346) |
| cifar10 | OK | 0.39s | blank 3072 → `frog` (0.356) |
| gpt | OK | 0.59s | `generate("To be", n_new=10, seed=1234)` → `'To beun\nWpir sa'` (garbled, documented) |
| **gan** | **FAIL** | — | `FileNotFoundError` — exact error neeche |
| letters | OK | 0.33s | blank 784 → `L` (0.154, 26 classes) |
| words | OK | 0.50s | blank strip → `""`; supplementary real check-vector strip → `'SPEAK'` (expected SPEAK, segmentation path bhi proven) |
| gpt-long | OK | 0.68s | → `'To betiRUpan th'` (garbled, documented) |
| gpt-lrdecay | OK | 0.59s | → `'To betiRUtan:\nH'` (garbled, documented) |
| gpt-longrun | OK | 0.60s | → `'To betibst; I d'`; weights_source = copy ki `demo/gpt_longrun_weights.js` (JS-first, raw JSON copy me tha hi nahi) |
| gan-v2 | OK | 1.12s | `generate(n=1, seed=1)` → 1×784 image, range [-1.000, 1.000], mean -0.545 (no digits — negative result, documented) |
| gan-v6 | OK | 0.88s | `generate(n=1, digit=7, seed=1)` → 1×784 image, range [-1.000, 0.999], mean -0.786; weights_source = copy ki `demo/gan_v6_weights.js` |

Copy me absent confirm kiya: `data/gan_model.json`,
`data/gpt_model_longrun_best.json`, `data/gan_v6_full_model.json`
(teeno local-only raw weights) — isliye gpt-longrun/gan-v6 ka OK
hona sach me JS-first path ka proof hai, local JSON ka nahi.

Key file hashes (copy me, sweep ke time):
`src/nn.py` sha256 `6a561023…fa76ca` (111,393 B),
`src/gan_v2.py` `d00170e0…b716247` (42,040 B),
`data/gan_v2_model.json` `59efd583…c1939e2` (9,636,829 B),
`demo/gan_v6_weights.js` `3afe460a…a5fc6a5e6d` (1,750,418 B),
`demo/gpt_longrun_weights.js` `9401a384…7ccd130b2` (2,299,948 B).

### gan (v1) exact error in push-ready copy

```
FileNotFoundError: load('gan'): missing weights file 'data/gan_model.json'
(looked at '/tmp/registry-sweep-pushready-2026-12-21/data/gan_model.json').
data/gan_model.json is gitignored (large local-only weights) and is not in
a fresh clone. Download gan_model.json from
https://huggingface.co/Abhi-yadav1/gan-mnist and put it at
data/gan_model.json, or retrain with benchmarks/run_gan.py. For readable
digits from repo files only, use load('gan-v6') instead. (load('gan-v2')
is a negative result whose code+weights had not been pushed to GitHub as
of 2026-12-21 -- see its registry entry.)
```

Error clear + actionable hai: kya missing hai, kahan se milega (HF),
kahan rakhna hai, retrain ka rasta, aur repo-only alternative
(gan-v6) — sab likha hai. Ek stale hone wali line hai: gan-v2 wala
parenthetical push ke baad galat ho jayega (neeche post-push edit).

## gan v1: in-repo JS weights? NAHI — document kiya, invent nahi kiya

Sawaal tha: kya repo me v1 ke JS weights hain jinhe stdlib loader
gan-v6/gpt-longrun ki tarah padh sake? **Jawab: nahi, aisi koi file
repo me hai hi nahi.**

Proof:
- `demo/` me kul 18 JS files hain; GAN weights sirf
  `demo/gan_v6_weights.js` (1,750,418 B, v6 DCGAN) hai. Baaki
  weights files digit/letter/GPT ki hain, sab < 200 KB ya GPT ki
  ~2.3 MB. v1 G+D = 428,561 params hain — itni badi koi aur
  weights file demo me hai hi nahi.
- GitHub sync record ke 248 paths me GAN JS sirf teen hain:
  `demo/gan.js` (v6 ka forward-pass code), `demo/gan_v6_weights.js`,
  `tools/gan_demo_check.js`. `gan_model` wala koi path kabhi push
  nahi hua.
- Purani gan page ki history files me milti hai: `demo/gan.html`
  ka History paragraph kehta hai page pehle v1 vanilla GAN chalata
  tha; purana README (round-4 audit se pehle) kehta tha demo HF se
  weights fetch karta hai; `hf-README.md` me ab bhi stale line hai
  "The live demo still uses the v1 weights". Yani v1 demo hamesha
  **HF se JSON fetch** karta tha — in-repo JS weights kabhi bane
  hi nahi. 12 Dec ko `demo/gan.js` v6 port ban gaya aur v1/v2
  format jaan-boojh kar reject karta hai (format guard test hai).

Exactly kya missing hai:
- `data/gan_model.json` — 9,418,990 B, format `gan-weights-v1`,
  latent 100 → hidden 256 → 784, G+D 428,561 params. `.gitignore`
  line 10 par ignored hai. Local copy aur `hf-upload/gan_model.json`
  byte-identical hain (md5 `ac17ee3d…`), aur yahi file HF
  `Abhi-yadav1/gan-mnist` par hai (registry + hf-README dono kehte
  hain; is round me HF live-check nahi kiya — NO push/HF rule).
- Code missing **nahi** hai: `src/gan.py` GitHub par hai, loader
  (`ImageGen.load`) ready hai. Sirf weights file repo me nahi hai.

Isliye JS-first loader implement **nahi** kiya — padhne ke liye koi
JS file hai hi nahi, aur nayi weights file banana/invent karna
is task ke scope se bahar tha. Boss ke options, jab woh chahe:
1. **Aaj ka rasta (koi push nahi):** HF se `gan_model.json`
   download karke `data/` me rakho — error message yahi kehta hai.
2. **GitHub push:** `data/gan_model.json` (9.4 MB) push karo +
   `.gitignore` line hatao + registry `local_only` hatao →
   15/15 fresh-clone. Repo ~9.4 MB bada hoga; model mode-collapsed
   bright noise hai, digits nahi — value sirf history/negative
   result ki hai.
3. **JS export (gan-v6 pattern):** local JSON se 6-decimal rounded
   JS weights export karo (compact estimate ~4.02 MB, in-memory
   ginna, koi file nahi banayi) + JS-first loader + parity test.
   Push size option 2 se aadha, lekin naya format/code maintain
   karna padega ek collapsed model ke liye.
Recommendation: option 1 hi rakho — gan-v6 readable digits deta
hai, v1 sirf honest negative result hai; 9.4 MB ya naya loader
uska bojh nahi uthata. Faisla Boss ka.

## Post-push registry edit (push ke saath/same commit me zaroori)

Sweep copy me files hone ke bawajood `list_models()` ab bhi kehta
hai gan-v2 "needs a local-only file" aur gan-v6 "needs
src/gan_v2.py -- not on GitHub" — kyunki registry flags aaj ki
sachai likhte hain. Push land hote hi ye edit **usi push me**
karna hoga, warna fresh clone me list_models jhooth bolega
(load() chalega, text galat hoga):

1. `gan-v2` entry: `local_only` + `missing_help` + `needs_help`
   hatao (code comment me pehle se likha hai).
2. `gan-v6` entry: `needs_help` (src/gan_v2.py wala) hatao.
3. `gan` entry ke `missing_help` se gan-v2 parenthetical hatao/
   update karo.
4. Tests update: `tests/test_gan_v6_registry.py`,
   `tests/test_gpt_longrun_registry.py`,
   `tests/test_letters_registry_edge.py` me gan-v2 local_only
   assertions hain — push ke baad woh fail hongi, pehle update
   karna hoga.

Ye edit abhi **nahi** kiya gaya: aaj GitHub par files nahi hain,
isliye aaj ke fresh clone ke liye current text hi sach hai.
`src/nn.py` is round me untouched raha.

## Changed paths (is round me)

- `benchmarks/registry_sweep_pushready_2026-12-21.md` (ye report, naya)
- `benchmarks/use_ready_progress_2026-12-21.md` (IST progress lines)
- `src/nn.py`: **koi change nahi** (gan v1 JS hai hi nahi; registry
  text aaj ke GitHub ke liye sahi hai)
- Sweep copy + runner sirf `/tmp` me; repo me koi aur file nahi chhui.
  NO push, NO HF.
