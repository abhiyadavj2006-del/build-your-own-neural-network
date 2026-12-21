# Download-corruption fix (hissa 4, ROUND 7) — 21 Dec 2026, ~01:32 IST

**Status: patch taiyaar + proof ke saath verified hai, lekin `src/nn.py`
me LAGA NAHI hai** — woh file registry hissa own karta hai, isliye
coordination rule ke hisaab se maine use edit nahi kiya. Coordinator /
registry owner ko neeche wala exact patch lagana hai, phir regression
test dobara chalana hai (PASS aana chahiye, SKIP nahi). NO push/HF.

## Bug (reproduce kiya, /tmp copy me)

`data/mnist.npz` ki truncated copy (100,000 of 11,490,434 bytes —
interrupted download ki haalat) par current code:

```
attempt 1: BadZipFile: File is not a zip file
attempt 2: BadZipFile: File is not a zip file
_download on existing corrupt file returns: .../mnist.npz (skipped, no self-heal)
```

Wajah: `_download` (src/nn.py ~line 349) existing file ko bina check
skip karta tha, aur download seedha `dest` par likhta tha — beech me
ruka download = kharab file hamesha ke liye. Fashion-MNIST (4 IDX.gz)
aur CIFAR-10 (tar.gz) par bhi yahi pattern tha. Beginner path
(quickstart.py, examples/digit_example.py) `nn.load_mnist` use karta
hai, isliye fix yahin chahiye. (benchmarks/run_*.py me apni purani
_download copies hain — beginner path nahi, is patch ke scope se
bahar, flag only.)

## Fix design (patch me)

1. **`_download(url, dest, what, validate=None)`**
   - Valid existing file rakhta hai (`validate(dest)` faisla karta
     hai; bina validator purana behaviour).
   - Kharab/adhoori existing file par saaf Hinglish+English print
     karke **dobara download** karta hai — khud theek ho jata hai.
   - Bytes pehle `dest + ".part"` me (chunked, 256 KB — CIFAR 170 MB
     ab RAM me poora nahi aata), `fsync`, Content-Length se size
     check, validator se content check, phir `os.replace` (atomic,
     Windows par bhi existing file overwrite karta hai; .part same
     folder me hai isliye same filesystem).
   - Kisi bhi failure par `.part` delete; purani kharab file sirf
     validated nayi file se replace hoti hai (download fail ho to
     purani file waisi ki waisi, agli baar phir try hoga).
   - Ctrl-C: `.part` saaf, saaf message, KeyboardInterrupt re-raise.
   - Baaki failures: `RuntimeError` saaf Hinglish+English me —
     "download nahi ho paya ... Internet check karke dobara chalao
     ... haath se kuch delete karne ki zaroorat nahi" — raw
     urllib/zipfile traceback nahi.
2. **Validators** (kabhi raise nahi karte, sirf True/False):
   - `_is_valid_mnist_npz`: 4 members + `zipfile.testzip()` CRC.
   - `_is_valid_idx_gz`: poora gzip padhkar IDX magic/shape check
     (truncation/CRC damage pakda jata hai).
   - `_is_valid_cifar_tar`: poora gzip stream (CRC) + 7 batch
     members ki maujoodgi.
3. **Loaders**:
   - `load_mnist` / `load_fashion`: `download=True` par validator
     ke saath `_download` (valid cache = no network, kharab =
     re-download). `download=False` + kharab file = saaf
     `ValueError` ("kharab/adhoori hai ... delete karke dobara
     chalao, ya download=True rakho"); missing file par purana
     `FileNotFoundError` waisa hi.
   - `load_cifar10`: sirf `test_batch` nahi, saato batch files check
     (interrupted extract bhi pakda jata hai); tar validator ke
     saath download; extract fail / kharab batch par saaf
     Hinglish+English `RuntimeError` (folder delete karke dobara
     chalao). Numpy-missing wala purana saaf message waisa hi
     passthrough hota hai.

## Proof (sab /tmp copy me, repo ki nn.py untouched)

- Patch base: src/nn.py snapshot 01:26 IST,
  sha256 `6a5610234582f48d4623ca6c4ba755efa3b00d6abe8e0c7699a8612547fa76ca`
  (backup repo ke bahar:
  `~/workspace/backups-neural-network-2026-12-21/pre-download-fix-r7/`).
  Report likhte time (01:32 IST) repo ki nn.py ka hash wahi tha aur
  `patch -p1 --dry-run` current file par saaf apply hua. Agar
  registry hissa beech me nn.py badal de to hunks download section
  (~line 346-560) me hi hain; conflict aaye to wahi section haath
  se lagana hoga.
- **Regression test** `tests/test_download_recovery.py` (15 tests,
  network nahi — urlopen mock, tiny asli-format payloads):
  - Repo me abhi: **15 skipped** (patch nahi laga; skip-guard suite
    ko red nahi karta, lekin ye PASS nahi hai — jhooth nahi).
  - /tmp copy me patch lagakar: **15/15 PASS, 0 skip** (0.022s).
    Cases: kharab mnist re-download, valid cache par network nahi,
    download=False saaf error + file untouched, interrupted
    download/Ctrl-C/truncated transfer/corrupt download par dest
    aur .part dono saaf (purani file corrupt-download se replace
    nahi hoti), stale .part cleanup, fashion gz validator +
    re-download, CIFAR tar validator (truncated/wrong-members
    reject), kharab CIFAR batch saaf error, missing batch FNF.
- **Asli data par** (patched copy, network mock/band):
  - Real `data/mnist.npz` valid=True (0.71s, CPU contention ke
    saath — parallel training chal raha tha); fashion
    train-images valid=True (1.49s contended); CIFAR tar 170 MB
    valid=True (8.50s contended; ye sirf download/extract path par
    chalta hai, har load par nahi).
  - Real cache se `load_mnist` network-band karke OK
    (ytr=[5,0,4,1,9] — sahi pehle labels).
  - Upar wali truncated asli copy (100,000 bytes) khud theek hui:
    re-download (mock urlopen, asli bytes disk se) ke baad
    11,490,434 bytes, ytr=[5,0,4], `.part` nahi bacha.
- **Existing tests patched copy me**: test_download_recovery +
  test_nn_api = 55 tests, 52 pass, 3 error — teeno error /tmp copy
  ke adhoore layout ke hain (words model ko benchmarks/tools path
  chahiye), patch se sambandh nahi: wahi 3 test unpatched nn.py
  par bhi /tmp copy me error dete hain (verify kiya). Repo me
  test_nn_api health hissa pehle hi 40/40 de chuka hai.

## Caveats (honest)

- **Patch abhi laga nahi hai.** Jab tak coordinator/registry owner
  nahi lagata, bug repo me zinda hai; README troubleshooting line
  hi beginner ka sahara hai. Lagane ke baad:
  `python3 -m unittest tests.test_download_recovery -v` →
  15 PASS (skip aaya to patch nahi laga), phir full suite.
- Happy-path cost: har `load_mnist` ab zip CRC check karta hai
  (~0.7s contended, idle par kam), har `load_fashion` 4 gz dobara
  decompress karke validate karta hai (load se pehle ek extra
  pass). Sahi-cache par network bilkul nahi hota. Ye cost jaan-boojh
  kar hai — kharab cache pakadne ka yahi tareeka hai.
- Do parallel downloads ek hi dest par `.part` takra sakte hain
  (purane code me bhi race thi; scope se bahar).
- CIFAR batches extracted-but-kharab hon to ab saaf error milta hai
  lekin auto-repair nahi (folder delete karke dobara chalana hoga,
  message yahi kehta hai). Tar kharab ho to auto re-download hai.
- Windows par asli test nahi hua (Linux par proof hai);
  `os.replace` + same-folder `.part` Windows-safe design hai,
  lekin Boss ke laptop par pehla asli download hi final proof hoga.
- benchmarks/run_mnist.py, run_cnn.py, run_fashion.py,
  run_cifar10.py, run_gan.py, run_emnist_letters.py aur
  tools/export_digit_model.py me purana download pattern ab bhi
  hai — beginner path nahi, alag round me wahi fix lag sakta hai.

## Changed paths (is round me)

- `tests/test_download_recovery.py` — naya, 15 regression tests
  (skip-guard ke saath jab tak patch na lage).
- `benchmarks/download_fix_2026-12-21.md` — ye report.
- `benchmarks/download_fix_2026-12-21.patch` — exact patch file
  (`patch -p1 < benchmarks/download_fix_2026-12-21.patch` repo root
  se; neeche report me bhi poora diff hai).
- `benchmarks/use_ready_progress_2026-12-21.md` — progress lines.
- `src/nn.py` — **edit NAHI kiya** (registry hissa owner hai).
- README/demo/benchmarks/gpt* — touch nahi.

## Exact patch (src/nn.py)

```diff
--- a/src/nn.py
+++ b/src/nn.py
@@ -346,22 +346,140 @@
 CIFAR_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
 
 
-def _download(url, dest, what):
-    """Fetch ``url`` to ``dest`` (skipped when already present)."""
+def _remove_quietly(path):
+    """Best-effort delete (cleanup of a partial download)."""
+    try:
+        os.remove(path)
+    except OSError:
+        pass
+
+
+def _download(url, dest, what, validate=None):
+    """Fetch ``url`` to ``dest``, self-healing a corrupt cache file.
+
+    - A valid existing file is kept (``validate(dest)`` decides; with
+      no validator any existing file is kept, as before).
+    - A corrupt/incomplete existing file (e.g. the first download was
+      interrupted by Ctrl-C, a dropped connection or a full disk) is
+      re-downloaded instead of crashing every later run with a
+      cryptic zipfile/gzip error.
+    - Bytes land in ``dest + ".part"`` first and move into place with
+      ``os.replace`` only after the transfer finishes AND the
+      validator accepts them, so an interruption can never leave a
+      half-written ``dest`` behind. The ``.part`` file is removed on
+      any failure; a corrupt old ``dest`` is replaced only by a
+      fully validated new file.
+    - Transfer failures raise RuntimeError with a clear
+      Hinglish+English message (what to do next), not a raw
+      urllib/zipfile traceback.
+    """
     if os.path.exists(dest):
-        return dest
+        if validate is None or validate(dest):
+            return dest
+        print(f"  {what}: maujooda file kharab/adhoori hai ({dest})"
+              f" -- dobara download kar raha hu ...")
+        print(f"  {what}: existing file is corrupt/incomplete;"
+              f" re-downloading ...")
     print(f"  downloading {what} ...")
     t0 = time.time()
+    part = dest + ".part"
+    parent = os.path.dirname(dest)
+    if parent:
+        os.makedirs(parent, exist_ok=True)
     req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
-    with urllib.request.urlopen(req, timeout=120) as resp:
-        data = resp.read()
-    os.makedirs(os.path.dirname(dest), exist_ok=True)
-    with open(dest, "wb") as f:
-        f.write(data)
-    print(f"  downloaded {len(data):,} bytes in {time.time() - t0:.1f}s")
+    written = 0
+    try:
+        with urllib.request.urlopen(req, timeout=120) as resp:
+            headers = getattr(resp, "headers", None)
+            expected = headers.get("Content-Length") if headers else None
+            expected = int(expected) if expected else None
+            with open(part, "wb") as f:
+                while True:
+                    chunk = resp.read(1024 * 256)
+                    if not chunk:
+                        break
+                    f.write(chunk)
+                    written += len(chunk)
+                f.flush()
+                os.fsync(f.fileno())
+        if expected is not None and written != expected:
+            raise IOError(f"incomplete transfer: {written:,} of "
+                          f"{expected:,} bytes aaye")
+        if validate is not None and not validate(part):
+            raise IOError("downloaded file corrupt/incomplete hai "
+                          "(validation fail)")
+        os.replace(part, dest)
+    except KeyboardInterrupt:
+        _remove_quietly(part)
+        print(f"  {what} download roka gaya (Ctrl-C); adhoori file "
+              f"saaf kar di -- dobara chalane par download phir se "
+              f"hoga.")
+        raise
+    except Exception as exc:
+        _remove_quietly(part)
+        raise RuntimeError(
+            f"{what} download nahi ho paya ({url} -> {dest}): {exc}\n"
+            f"  Internet check karke dobara chalao; adhoori (.part) "
+            f"file saaf kar di gayi hai, isliye agli baar download "
+            f"saaf-suthra phir se hoga. Agar purani file kharab thi "
+            f"to woh bhi agli baar khud dobara download hogi -- "
+            f"haath se kuch delete karne ki zaroorat nahi.\n"
+            f"  ({what} download failed; check your internet and run "
+            f"again -- the partial file was cleaned up and any "
+            f"corrupt cached file will be re-downloaded "
+            f"automatically.)") from exc
+    print(f"  downloaded {written:,} bytes in {time.time() - t0:.1f}s")
     return dest
 
 
+def _is_valid_mnist_npz(path):
+    """True iff ``path`` is a readable MNIST .npz (members + zip CRC)."""
+    try:
+        with zipfile.ZipFile(path) as zf:
+            names = set(zf.namelist())
+            needed = {"x_train.npy", "y_train.npy",
+                      "x_test.npy", "y_test.npy"}
+            if not needed <= names:
+                return False
+            return zf.testzip() is None
+    except Exception:
+        return False
+
+
+def _is_valid_idx_gz(path, magic_expected):
+    """True iff ``path`` is a complete Fashion-MNIST IDX.gz file."""
+    try:
+        # _read_idx_gz is defined below; resolved at call time. It
+        # reads the whole gzip stream, so truncation/CRC damage and
+        # a wrong magic/shape all fail here.
+        _read_idx_gz(path, magic_expected)
+        return True
+    except Exception:
+        return False
+
+
+def _is_valid_cifar_tar(path):
+    """True iff ``path`` is the complete CIFAR-10 tar.gz.
+
+    Reads the whole gzip stream (its CRC catches truncation/bit
+    damage anywhere in the 170 MB file) and checks the expected
+    batch members are present.
+    """
+    try:
+        with gzip.open(path, "rb") as f:
+            while f.read(1024 * 1024):
+                pass
+        with tarfile.open(path, "r:gz") as tf:
+            names = set(tf.getnames())
+        needed = {"cifar-10-batches-py/batches.meta",
+                  "cifar-10-batches-py/test_batch"}
+        needed |= {f"cifar-10-batches-py/data_batch_{i}"
+                   for i in range(1, 6)}
+        return needed <= names
+    except Exception:
+        return False
+
+
 def _read_npy(zf, name):
     """Read one array from an open ZipFile of .npy members.
 
@@ -410,11 +528,20 @@
     on first use unless ``download=False``.
     """
     path = path or os.path.join(DATA_DIR, "mnist.npz")
-    if not os.path.exists(path):
-        if not download:
-            raise FileNotFoundError(
-                f"MNIST not found at {path} (download=False)")
-        _download(MNIST_URL, path, "MNIST")
+    if download:
+        # Keeps a valid cached file; re-downloads a corrupt one.
+        _download(MNIST_URL, path, "MNIST", validate=_is_valid_mnist_npz)
+    elif not os.path.exists(path):
+        raise FileNotFoundError(
+            f"MNIST not found at {path} (download=False)")
+    elif not _is_valid_mnist_npz(path):
+        raise ValueError(
+            f"MNIST file kharab/adhoori hai: {path} "
+            f"(download=False, isliye dobara download nahi kiya). "
+            f"File delete karke dobara chalao, ya download=True "
+            f"rakho -- tab kharab file khud dobara download ho "
+            f"jayegi. (Corrupt/incomplete MNIST file; delete it, or "
+            f"allow download=True to self-heal.)")
     with zipfile.ZipFile(path) as zf:
         for needed in ("x_train.npy", "y_train.npy",
                        "x_test.npy", "y_test.npy"):
@@ -471,12 +598,25 @@
     data_dir = data_dir or os.path.join(DATA_DIR, "fashion")
     for key, name in FASHION_FILES.items():
         dest = os.path.join(data_dir, name)
-        if not os.path.exists(dest):
-            if not download:
-                raise FileNotFoundError(
-                    f"Fashion-MNIST file not found: {dest} "
-                    f"(download=False)")
-            _download(FASHION_BASE + name, dest, f"Fashion-MNIST {name}")
+        magic = 0x803 if "images" in key else 0x801
+        validate = lambda p, m=magic: _is_valid_idx_gz(p, m)  # noqa: E731
+        if download:
+            # Keeps a valid cached file; re-downloads a corrupt one.
+            _download(FASHION_BASE + name, dest,
+                      f"Fashion-MNIST {name}", validate=validate)
+        elif not os.path.exists(dest):
+            raise FileNotFoundError(
+                f"Fashion-MNIST file not found: {dest} "
+                f"(download=False)")
+        elif not validate(dest):
+            raise ValueError(
+                f"Fashion-MNIST file kharab/adhoori hai: {dest} "
+                f"(download=False, isliye dobara download nahi "
+                f"kiya). File delete karke dobara chalao, ya "
+                f"download=True rakho -- tab kharab file khud "
+                f"dobara download ho jayegi. (Corrupt/incomplete "
+                f"Fashion-MNIST file; delete it, or allow "
+                f"download=True to self-heal.)")
     (n_tr, h, w), x_tr = _read_idx_gz(
         os.path.join(data_dir, FASHION_FILES["train_images"]), 0x803)
     (n_te, h2, w2), x_te = _read_idx_gz(
@@ -537,29 +677,56 @@
     ``download=False``.
     """
     data_dir = data_dir or os.path.join(DATA_DIR, "cifar-10-batches-py")
-    if not os.path.exists(os.path.join(data_dir, "test_batch")):
+    batch_names = (["batches.meta", "test_batch"]
+                   + [f"data_batch_{i}" for i in range(1, 6)])
+    if not all(os.path.exists(os.path.join(data_dir, n))
+               for n in batch_names):
+        # Missing batch file(s): never extracted, or extraction was
+        # interrupted. (Re-)download a validated tarball and extract.
         if not download:
             raise FileNotFoundError(
                 f"CIFAR-10 batches not found in {data_dir} "
                 f"(download=False)")
         tar_path = os.path.join(DATA_DIR, "cifar-10-python.tar.gz")
-        _download(CIFAR_URL, tar_path, "CIFAR-10")
+        _download(CIFAR_URL, tar_path, "CIFAR-10",
+                  validate=_is_valid_cifar_tar)
         print("  extracting CIFAR-10 ...")
-        with tarfile.open(tar_path, "r:gz") as tf:
-            tf.extractall(DATA_DIR)
-    with open(os.path.join(data_dir, "batches.meta"), "rb") as f:
-        meta = pickle.load(f, encoding="bytes")
-    names = [n.decode("utf-8") if isinstance(n, bytes) else str(n)
-             for n in meta[b"label_names"]]
-    assert names == CIFAR10_CLASSES, f"unexpected class names: {names}"
-    x_train, y_train = [], []
-    for i in range(1, 6):
-        data, labels = _load_cifar_batch(
-            os.path.join(data_dir, f"data_batch_{i}"))
-        x_train.extend(data)
-        y_train.extend(labels)
-    x_test, y_test = _load_cifar_batch(
-        os.path.join(data_dir, "test_batch"))
+        try:
+            with tarfile.open(tar_path, "r:gz") as tf:
+                tf.extractall(DATA_DIR)
+        except Exception as exc:
+            raise RuntimeError(
+                f"CIFAR-10 extract nahi ho paya ({tar_path}): {exc}\n"
+                f"  {tar_path} aur {data_dir} delete karke dobara "
+                f"chalao -- tarball phir se download+extract hoga. "
+                f"(CIFAR-10 extraction failed; delete the tarball "
+                f"and the batches folder and run again.)") from exc
+    try:
+        with open(os.path.join(data_dir, "batches.meta"), "rb") as f:
+            meta = pickle.load(f, encoding="bytes")
+        names = [n.decode("utf-8") if isinstance(n, bytes) else str(n)
+                 for n in meta[b"label_names"]]
+        assert names == CIFAR10_CLASSES, \
+            f"unexpected class names: {names}"
+        x_train, y_train = [], []
+        for i in range(1, 6):
+            data, labels = _load_cifar_batch(
+                os.path.join(data_dir, f"data_batch_{i}"))
+            x_train.extend(data)
+            y_train.extend(labels)
+        x_test, y_test = _load_cifar_batch(
+            os.path.join(data_dir, "test_batch"))
+    except RuntimeError:
+        raise  # e.g. the clear "numpy needed" message: keep it as-is
+    except Exception as exc:
+        raise RuntimeError(
+            f"CIFAR-10 batch file kharab/adhoori lagti hai "
+            f"({data_dir}): {type(exc).__name__}: {exc}\n"
+            f"  {data_dir} folder delete karke dobara chalao -- "
+            f"tarball validate hokar phir se extract hoga (kharab "
+            f"tarball khud dobara download hoga). "
+            f"(Corrupt/incomplete CIFAR-10 batch; delete the "
+            f"batches folder and run again.)") from exc
     assert len(x_train) == 50000 and len(x_test) == 10000, \
         f"unexpected CIFAR-10 sizes: {len(x_train)} / {len(x_test)}"
     if n_train is not None:
```
