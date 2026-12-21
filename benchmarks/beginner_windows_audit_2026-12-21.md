# Beginner / Windows-path + repo hygiene audit — 21 Dec 2026 (hissa 4, ROUND 6)

Static audit on Linux. **Windows proof ka daawa NAHI hai** — Boss ke
Windows laptop par end-to-end test abhi bhi baaki hai. Jo verify hua:
shipped code (`src/`, `quickstart.py`, `examples/`, kul 31 .py files)
grep/AST se, repo hygiene, aur beginner path clean copy me dobara
chalakar (Linux). NO push, NO HF upload is round me.

## 1) Windows / POSIX static audit (shipped code)

| Check | Result |
|---|---|
| `/tmp`, `/home/`, `/usr/` hard-coded paths | 0 (sirf `src/wordrec.py:1` shebang `#!/usr/bin/env python3`, Windows par harmless comment) |
| Shell calls (`os.system`, `subprocess`, `shell=True`) | 0 |
| Symlinks (code + poora repo, 612 paths) | 0 |
| `os.sep`/`os.pathsep` assumptions | 0; path jodne ke liye `os.path.join` 45 jagah |
| Hard-coded `/` se path jodna | 0 mila |
| Reserved Windows names (CON/PRN/AUX/NUL/COM1-9/LPT1-9) repo paths me | 0 |
| Case-sensitive filename collisions (Windows/macOS par takraav) | 0 |
| Trailing dot/space wale naam, illegal chars `<>:"|?*` | 0 |
| Sabse lamba repo path | 60 chars (Windows 260 limit se bahut neeche) |
| CRLF line endings shipped files + README me | 0 (sab LF); `.gitattributes` nahi tha — naya joda: `*.sh text eol=lf` taaki Windows clone `build.sh` ko CRLF me na badle |
| Non-ASCII shipped code me | sirf `src/autograd.py:6` docstring me em-dash (print nahi hota) |
| `open()` bina `encoding=` | 38 jagah — lekin padhi jaane wali files (JSON weights, demo JS weights, Tiny Shakespeare) sab pure ASCII verify kiye (0 non-ASCII bytes), isliye Windows cp1252 default par bhi chalega. Corpus padhne wali jagah (`src/gpt.py`, `src/wordrec.py`) `encoding="utf-8"` pehle se hai. **Report-only sudhaar (src owner):** bhavishya ke liye `encoding="utf-8"` har text `open()` me lagana achha hoga |
| Optional C accelerator | `src/accel/build.sh` + `_matmul.so` POSIX-only hai, lekin optional hai: `src/accel/__init__.py` load fail par chup-chaap pure-Python fallback leta hai (kabhi raise nahi), `src/gan_v2.py` bhi wahi karta hai. Windows par accelerator skip, kaam chalega, speed kam. README me ab ye saaf likha hai |

### Asli Windows beginner rukawatein jo mili (wording fix ki gayi)

1. **`python3` Windows par nahi chalta** (aksar Microsoft Store khulta
   hai) — README ke saare commands `python3` the. Fix: quickstart ke
   turant baad Windows note (har jagah `python3` = `python`/`py`,
   `python examples\digit_example.py`), Requirements line par bhi note,
   `quickstart.py` ke final "Next steps" print me bhi.
2. **`PYTHONPATH=src python3 -c ...`** POSIX shell syntax hai; cmd/
   PowerShell me fail hoga. Fix: README Windows note me cmd
   (`set PYTHONPATH=src`) aur PowerShell (`$env:PYTHONPATH="src"`)
   dono diye; `quickstart.py` ka final print ab OS-independent
   `sys.path.insert(0, 'src')` snippet deta hai.
3. README me imaandaari se likha: Linux par verify, Windows par
   end-to-end test nahi hua, proof ka daawa nahi.

### Python version floor — README ka "3.8+" sahi hai

- Syntax: `match`, walrus `:=`, `X | Y` type unions — **koi nahi**.
  AST parse `feature_version=(3,6)` par bhi 31/31 files pass.
- Runtime floor asal me **3.8** hai: `math.isqrt` (`src/nn.py:1087`,
  Python 3.8+ API). Isliye README/quickstart ka "Python 3.8+" daawa
  sahi aur imaandaar hai; 3.6/3.7 ka daawa galat hota.
- Caveat: ye static check hai; asal me sirf Python 3.12.3 (is machine)
  par chalakar verify hua hai. 3.8 par live test nahi hua.

## 2) Repo hygiene

- **LICENSE:** hai, MIT, `Copyright (c) 2026 Abhi Yadav` — records se
  match. Poora standard MIT text.
- **.gitignore:** sane hai (pycache, `.so`, datasets, GAN checkpoints,
  logs, hf-upload staging). Round 6 me protective lines jodi
  (push-manifest item): `data/gpt_model_longrun.json`,
  `data/gpt_model_longrun_best.json`, `data/gpt_longrun_checkpoint.json`
  (raw long-run JSON local-only rehne ka Boss rule — pehle ye ignored
  NAHI the, galti se push ho sakte the),
  `benchmarks/gan_v3_experiments/*_ckpt.json` + `*_weights.json`
  (gan_v2 experiments ignored the, v3 nahi the), `hf-upload-v6/`.
  Push candidates (`src/gan_v2.py`, `data/gan_v2_model.json`,
  README, demo HTML, ye report) ignored nahi hain — verify kiya.
- **Secrets scan:** push-candidate files (README, quickstart, LICENSE,
  .gitignore, `src/nn.py`, `src/gan_v2.py`, `data/gan_v2_model.json`,
  5 examples, 5 docs, 3 demo HTML, 3 tools, 5 benchmark reports) +
  saare docs/examples/demo-HTML broader scan — AWS/GitHub/HF/OpenAI
  token, private key, password/api-key assignment, Bearer patterns:
  **sab clean, 0 hits**. (Pattern scan hai, guarantee nahi.)
- **Badi files (>5 MB): kul 89 files, 1,863.7 MB; poora repo ~1,981 MB,
  595 files.** Push verdict samooh me:
  - `data/cifar-10-python.tar.gz` 170.5 MB + batches 6×31 MB,
    `data/emnist/` (~133 MB), `data/fashion/` 26.4 MB,
    `data/mnist.npz` 11.5 MB — datasets, gitignored, **DO NOT PUSH**
    (scripts khud download karte hain).
  - GAN v2/v3 experiment checkpoints+weights (~40 files, 9.4–64.4 MB
    har ek), `data/gan_*_checkpoint*.json`, `data/gan_*_weights.json`,
    GPT checkpoints 7.3–10.7 MB — failed/resume state, **DO NOT PUSH**
    (ab gitignore me bhi surakshit).
  - `data/gan_model.json` 9.4 MB + `hf-upload/` copy — gitignored,
    HF par hai, **DO NOT PUSH** (registry ise local-only kehta hai).
  - **`data/gan_v2_model.json` 9.64 MB — PUSH-READY** (ekmatra badi
    file jo push honi chahiye; bina iske fresh clone me
    `load("gan-v2")` fail, aur `src/gan_v2.py` bina `load("gan-v6")`
    bhi fail). GitHub ki 100 MB/file limit se neeche hai.
  - Baaki shipped weights/JS sab <5 MB hain.

## 3) Beginner path re-walk (clean copy, post-all-fixes)

GitHub sync record ke 248 pushed paths ki clean copy banayi
(content current local — caveat: aaj GitHub par purana content hai,
path-set aaj ka hai). Do variant:

**A) Aaj ke path-set (gan_v2 push se pehle), push-ready code ke saath:**
`load("gan-v6")` par beginner ko ye exact error milta hai:

```
FileNotFoundError: load('gan-v6'): missing file 'src/gan_v2.py' ...,
which this model needs in addition to 'demo/gan_v6_weights.js'.
src/gan_v2.py had not been pushed to GitHub as of the 2026-12-21
audit, but src/gan_v6.py imports it (BatchedAdam), so
load('gan-v6') cannot run in a fresh clone until that file is
pushed (it is a push candidate) or copied from a machine that has
it. The gan-v6 weights themselves ARE in the repo
(demo/gan_v6_weights.js).
```

(Aaj GitHub par jo purana `nn.py` hai, uske saath error isse bhi
kharab tha: bare `ModuleNotFoundError: gan_v2` — Round 1 me record.)
`load("gan-v2")` bhi saaf FileNotFoundError deta hai (weights+code
dono local-only, push candidate). `load("gpt-longrun")` A me bhi
**OK** hai (naya JS loader `demo/gpt_longrun_weights.js` padhta hai;
generate karke verify kiya). `load("gan")` saaf local-only error.

**B) Push ke baad ka variant (A + `src/gan_v2.py` +
`data/gan_v2_model.json`):** `load("gan-v6")` OK (2×784 generate),
`load("gan-v2")` OK, `load("gpt-longrun")` OK, `load("mnist-cnn")`
OK; sirf `load("gan")` local-only rehta hai. Matlab registry
fresh-clone: aaj ke paths par 12/15 (gan, gan-v2, gan-v6 fail —
gpt-longrun JS loader ke baad), gan_v2 push ke baad **14/15**
(sirf gan). Coordinator ke "11/15 → 13/15" hisaab se ek zyada hai
kyunki gpt-longrun JS loader beech me land ho gaya — push manifest
me `src/nn.py` (JS loader) shamil hona zaroori hai, warna README ka
naya paragraph galat ho jayega.

**Quickstart B me:** exit 0, 20.0–25.9 s (do run; README ka ~45 s
conservative sahi hai), XOR 4/4, MNIST-quick ok, GPT sample ok.

**Asli bug jo re-walk me pakda gaya (report-only, src owner):**
pehli baar MNIST download beech me ruk jaye (Ctrl-C / disk full —
is audit me /tmp full hone se asal me hua) to adhoori
`data/mnist.npz` reh jati hai; `_download` "file hai to skip" karta
hai, isliye har agli baar cryptic
`zipfile.BadZipFile: File is not a zip file` aata hai, khud theek
nahi hota. Beginner ke liye README me troubleshooting line jod di
(adhoori file delete karke dobara chalao). Sahi code fix
(`src/nn.py` owner): `.part` file me likho + `os.replace`, aur
BadZipFile par file delete karke ek baar re-download + saaf message.
Fashion/CIFAR download par bhi yahi pattern hai.

**README wording ab reality se match karti hai** (push-ready state):
fresh-clone paragraph dobara likha (gpt-longrun JS loader, gan-v6
repo files se, sirf gan exception), load snippet me `gpt-longrun` +
`gan-v2` lines jodi (14 models), "15 = 14 + gan" hisaab theek kiya,
Windows note, BadZipFile troubleshooting. **Shart:** ye wording tabhi
sach hai jab push me `src/nn.py` + `src/gan_v2.py` +
`data/gan_v2_model.json` teeno jayein; inme se kuch chhoota to
paragraph wapas badalna hoga.

## 4) Changed paths (round 6, hissa 4)

- `README.md` — Windows note, fresh-clone paragraph, load snippet
  +2 lines, 14+1 hisaab, PYTHONPATH Windows ishara, Requirements
  Windows line, BadZipFile troubleshooting.
- `quickstart.py` — final print OS-independent snippet + Windows note.
- `.gitignore` — protective local-only lines (upar §2).
- `.gitattributes` — naya, `*.sh text eol=lf`.
- `benchmarks/beginner_windows_audit_2026-12-21.md` — ye report.
- `benchmarks/use_ready_progress_2026-12-21.md` — progress lines.
- Backup (repo ke bahar):
  `~/workspace/backups-neural-network-2026-12-21/pre-round6/`
  (README/quickstart/examples/.gitignore) aur clone-sim copy
  `~/workspace/backups-neural-network-2026-12-21/clone-sim-r6/`.
- `src/*`, `demo/*`, `tests/*`, `benchmarks/gpt*` — **nahi chhue**.

## 5) Gaps / imaandaar negatives

- **Windows par kuch bhi chalakar verify nahi hua** — static audit
  sirf. Asli proof Boss ke laptop par `python quickstart.py` +
  `load("gan-v6")` chalane se milega.
- Python 3.8 par live test nahi; floor static (math.isqrt) se hai.
- Clean copy ka content current local hai, GitHub ka purana content
  nahi; path-set hi aaj ka hai.
- `open()` encoding aur download-corruption fix src owner ke paas
  report-only hain, is round me code me nahi lage.
- /tmp (512 MB) audit ke beech full mila (purani fresh-clone copy
  410 MB) — apni copy workspace me move karke verify kiya, dusro ki
  copy nahi chhedi. Coordinator chahe to purani /tmp copy saaf kare.
