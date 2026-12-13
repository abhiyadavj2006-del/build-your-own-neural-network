"""run_gpt_adamcarry_pilot.py -- GPT readability pilot, round 2: carry Adam.

DIFFERENCE VS THE FIRST FULL-CORPUS PILOT (2026-12-09, 150 steps,
fresh Adam, LR restart 0.002 -> 0.0001): that pilot made val WORSE
(1.7238 -> 1.7614, real-word fraction 83.5% -> 69.4%). Diagnosis:
the 5,250-step model had memorised the 160 KB excerpt (train ~1.44
vs val 1.7238), and the fresh-Adam + LR restart spent the 150 steps
recovering from the restart transient instead of benefiting from the
new data. The val curve (1.81 -> 1.79 -> 1.78 -> 1.77 -> 1.77 ->
1.76) was still decelerating above baseline when LR hit its floor.

This pilot isolates the fix: SAME data (full Tiny Shakespeare,
1,115,394 chars, same cleaned train text with the old 16k val span
removed), SAME batch sequence (same RNG seed 42, same build_texts),
SAME fixed val set, SAME real-word method, SAME prompts/seeds --
the ONLY changes are (1) Adam state CARRIED from
data/gpt_lrdecay_checkpoint.json (m/v moments + step counter t=4950,
restored via run_gpt_long._adam_restore; never reset), and (2) a
SMALL restart LR: cosine 0.0005 -> 0.0001 over 150 steps. If the
transient was the problem, val should stay near/below 1.7238 from
the first chunk instead of spiking to ~1.81.

Honesty guards (same as pilot 1):
- Comparison val set FIXED to the old excerpt's val split (last 10%
  of the 160 KB file, 16,000 chars, same 8 batches, seed 43), so val
  loss is directly comparable to the 1.7238 baseline. That 16k span
  is REMOVED from the new training text, so the val set stays unseen.
- The 4 chars the 61-char model never saw ('$', '3', 'X', 'Z')
  are DELETED from the training text (documented). Tokenizer char
  order is asserted identical to the excerpt tokenizer.
- Checkpoint every chunk (default 25 steps) to
  data/gpt_adamcarry_checkpoint.json (own format
  gpt-adamcarry-pilot-v1, atomic tmp + rename). A VM restart loses
  at most one chunk; relaunch the same command to resume.
- NEVER overwrites data/gpt_lrdecay_checkpoint.json or
  data/gpt_model_lrdecay.json (both read-only here). Final pilot
  model goes to a NEW file data/gpt_model_adamcarry_pilot.json;
  results to benchmarks/gpt_adamcarry_pilot_results.json.

Usage (low priority -- runs alongside the GAN and Words pilots):
    setsid nohup nice -n 10 python3 -u benchmarks/run_gpt_adamcarry_pilot.py \
        --max-steps 150 >> benchmarks/gpt_adamcarry_pilot.log 2>&1 < /dev/null &
"""
import argparse
import json
import math
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))
sys.path.insert(0, HERE)

from gpt import Adam, CharTokenizer, GPT, evaluate, load_corpus, random_batch  # noqa: E402
import run_gpt_long as _long  # noqa: E402  (Adam snapshot helpers + PROMPTS)

CONFIG = dict(_long.CONFIG)  # same model + training hyperparams
LR0 = 0.0005       # small restart LR (carried Adam; avoids the transient)
LR_MIN = 0.0001
BASE_MODEL = os.path.join(REPO_ROOT, "data", "gpt_model_lrdecay.json")
LRDECAY_CHECKPOINT = os.path.join(REPO_ROOT, "data",
                                  "gpt_lrdecay_checkpoint.json")
FULL_CORPUS = os.path.join(REPO_ROOT, "data", "tiny_shakespeare_full.txt")
EXCERPT = os.path.join(REPO_ROOT, "data", "tiny_shakespeare.txt")
CHECKPOINT_FORMAT = "gpt-adamcarry-pilot-v1"
RARE_CHARS = set("$3XZ")  # chars in full corpus but not in the 61-char vocab
PROMPTS = _long.PROMPTS  # same prompts/seeds: samples directly comparable


def lr_at(steps_done, t_decay):
    s = min(max(steps_done, 0), t_decay)
    return LR_MIN + 0.5 * (LR0 - LR_MIN) * (1.0 + math.cos(math.pi * s / t_decay))


def build_texts():
    """Return (train_ids, fixed_val_ids, corpus_info) for the pilot.

    Identical to the first full-corpus pilot: tokenizer built from
    the cleaned full corpus; char order asserted identical to the
    excerpt tokenizer so the 61-char weights load exactly.
    """
    full = load_corpus(FULL_CORPUS)
    ex = load_corpus(EXCERPT)
    removed = sum(1 for c in full if c in RARE_CHARS)
    cleaned = "".join(c for c in full if c not in RARE_CHARS)
    tok = CharTokenizer.from_text(cleaned)
    tok_ex = CharTokenizer.from_text(ex)
    assert tok.vocab_size == 61, f"cleaned vocab {tok.vocab_size} != 61"
    assert tok.chars == tok_ex.chars, "tokenizer char order differs"
    split = int(0.9 * len(ex))
    old_val_text = ex[split:]
    pos = cleaned.find(old_val_text)
    assert pos >= 0, "old val span not found in cleaned corpus"
    assert cleaned[pos:pos + len(old_val_text)] == old_val_text
    train_text = cleaned[:pos] + cleaned[pos + len(old_val_text):]
    info = {
        "full_corpus_chars": len(full),
        "cleaned_chars": len(cleaned),
        "rare_chars_removed": removed,
        "rare_chars": sorted(RARE_CHARS),
        "excerpt_chars": len(ex),
        "old_val_chars": len(old_val_text),
        "train_chars": len(train_text),
        "train_vs_old_train_ratio": round(len(train_text) / split, 2),
        "vocab_size": tok.vocab_size,
    }
    return tok.encode(train_text), tok.encode(old_val_text), tok, info


def real_word_fraction(text, word_set):
    """Fraction of alphabetic words in `text` that appear in `word_set`.

    Same method as pilot 1: split on non-letters, lowercase, count
    tokens present in the word set (built from the full corpus).
    """
    import re
    words = re.findall(r"[A-Za-z]+", text)
    if not words:
        return 0.0, 0, 0
    ok = sum(1 for w in words if w.lower() in word_set)
    return ok / len(words), ok, len(words)


def build_word_set(text, min_count=5):
    """Set of lowercase alphabetic words occurring >= min_count times."""
    import re
    from collections import Counter
    words = re.findall(r"[A-Za-z]+", text.lower())
    counts = Counter(words)
    return {w for w, c in counts.items() if c >= min_count}


def save_checkpoint(path, model, opt, rng, steps_done, train_seconds,
                    val_curve, train_curve):
    rng_state = rng.getstate()
    data = {
        "format": CHECKPOINT_FORMAT,
        "config": dict(CONFIG),
        "schedule": {"lr0": LR0, "lr_min": LR_MIN, "kind": "cosine"},
        "base_model": BASE_MODEL,
        "adam_source": LRDECAY_CHECKPOINT,
        "adam_t_restored": opt.t,
        "steps_done": steps_done,
        "train_seconds": train_seconds,
        "val_curve": val_curve,
        "train_curve": train_curve,
        "weights": model.get_weights(),
        "adam": _long._adam_snapshot(opt, model.parameters()),
        "rng_state": [rng_state[0], list(rng_state[1]), rng_state[2]],
    }
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f)
    os.replace(tmp, path)


def load_checkpoint(path):
    with open(path) as f:
        data = json.load(f)
    if data.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{path}: unknown checkpoint format "
                         f"{data.get('format')!r}")
    assert data["config"] == CONFIG, "checkpoint config mismatch"
    model = GPT(**data["weights"]["config"])
    model.set_weights(data["weights"])
    opt = Adam(lr=CONFIG["lr"])
    _long._adam_restore(opt, model.parameters(), data["adam"])
    rng_state = data["rng_state"]
    rng = random.Random()
    rng.setstate((rng_state[0], tuple(rng_state[1]), rng_state[2]))
    return (model, opt, rng, data["steps_done"], data["train_seconds"],
            data["val_curve"], data["train_curve"])


def gen_samples(model, tok):
    samples = []
    for prompt in PROMPTS:
        ids = model.generate(tok.encode(prompt), 80, temperature=0.8,
                             top_k=40, seed=1234, context=32)
        samples.append({"prompt": prompt, "text": tok.decode(ids),
                        "temperature": 0.8, "top_k": 40})
    return samples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-steps", type=int, default=150)
    ap.add_argument("--chunk", type=int, default=25)
    ap.add_argument("--checkpoint", default=os.path.join(
        REPO_ROOT, "data", "gpt_adamcarry_checkpoint.json"))
    args = ap.parse_args()

    train_ids, val_ids, tok, info = build_texts()
    print(f"corpus: {info}", flush=True)
    word_set = build_word_set(load_corpus(FULL_CORPUS))
    print(f"real-word set: {len(word_set)} words (>=5 occurrences in "
          f"full corpus)", flush=True)

    if os.path.exists(args.checkpoint):
        (model, opt, rng, steps_done, train_seconds,
         val_curve, train_curve) = load_checkpoint(args.checkpoint)
        print(f"RESUMED from {args.checkpoint}: {steps_done} steps done, "
              f"{train_seconds:.0f}s banked, last val "
              f"{val_curve[-1]['val_loss']:.4f}, adam t={opt.t}",
              flush=True)
        baseline_samples = None
    else:
        model = GPT.load(BASE_MODEL)
        print(f"loaded base model {BASE_MODEL}: "
              f"{model.num_parameters()} params", flush=True)
        # Carry Adam state from the LR-decay checkpoint (read-only).
        # The checkpoint weights were verified identical to BASE_MODEL,
        # so weights + Adam are a consistent pair.
        with open(LRDECAY_CHECKPOINT) as f:
            lrdecay = json.load(f)
        assert lrdecay.get("format") == "gpt-lrdecay-checkpoint-v1", \
            f"unexpected lrdecay format {lrdecay.get('format')!r}"
        opt = Adam(lr=CONFIG["lr"])
        _long._adam_restore(opt, model.parameters(), lrdecay["adam"])
        print(f"carried Adam state from {LRDECAY_CHECKPOINT}: "
              f"t={opt.t} (total steps at save: "
              f"{lrdecay.get('total_steps')}), "
              f"{len(lrdecay['adam']['layers'])} layers", flush=True)
        rng = random.Random(CONFIG["seed"])
        steps_done = 0
        train_seconds = 0.0
        val_curve = []
        train_curve = []
        t0 = time.time()
        v0 = evaluate(model, val_ids, CONFIG["val_batches"],
                      CONFIG["block_size"], seed=CONFIG["seed"] + 1)
        print(f"  baseline val on FIXED old val set (must reproduce "
              f"~1.7238): {v0:.4f} ({time.time()-t0:.0f}s)", flush=True)
        val_curve.append({"step": 0, "val_loss": v0})
        baseline_samples = gen_samples(model, tok)
        frac, ok, n = real_word_fraction(
            " ".join(s["text"] for s in baseline_samples), word_set)
        print(f"  baseline real-word fraction: {frac:.3f} ({ok}/{n})",
              flush=True)
        for s in baseline_samples:
            print(f"--- baseline prompt {s['prompt']!r} ---", flush=True)
            print(s["text"], flush=True)
        save_checkpoint(args.checkpoint, model, opt, rng, steps_done,
                        train_seconds, val_curve, train_curve)

    best_val = min(v["val_loss"] for v in val_curve)
    print(f"=== GPT Adam-carry pilot: full corpus, carried Adam "
          f"(t={opt.t}), cosine {LR0} -> {LR_MIN} over "
          f"{args.max_steps} steps, chunk={args.chunk}, batch "
          f"{CONFIG['batch_size']}, block {CONFIG['block_size']} ===",
          flush=True)
    print(f"  starting at step {steps_done}, best fixed-val so far "
          f"{best_val:.4f}", flush=True)

    while steps_done < args.max_steps:
        chunk_steps = min(args.chunk, args.max_steps - steps_done)
        t0 = time.time()
        for _ in range(chunk_steps):
            lr = lr_at(steps_done, args.max_steps)
            batch = random_batch(train_ids, CONFIG["batch_size"],
                                 CONFIG["block_size"], rng)
            loss = model.train_step(batch, opt, clip=CONFIG["clip"], lr=lr)
            steps_done += 1
        dt = time.time() - t0
        train_seconds += dt
        train_curve.append({"step": steps_done, "train_loss": loss,
                            "lr": lr_at(steps_done - 1, args.max_steps)})
        t0 = time.time()
        v = evaluate(model, val_ids, CONFIG["val_batches"],
                     CONFIG["block_size"], seed=CONFIG["seed"] + 1)
        val_curve.append({"step": steps_done, "val_loss": v})
        if v < best_val:
            best_val = v
        print(f"  step {steps_done:4d}/{args.max_steps}: train {loss:.4f} "
              f"val {v:.4f} (best {best_val:.4f})  "
              f"lr {lr_at(steps_done, args.max_steps):.6f}  "
              f"chunk {dt:.0f}s + val {time.time()-t0:.0f}s, "
              f"{train_seconds:.0f}s banked", flush=True)
        save_checkpoint(args.checkpoint, model, opt, rng, steps_done,
                        train_seconds, val_curve, train_curve)
        print(f"  checkpoint saved -> {args.checkpoint}", flush=True)

    print(f"STOP: cap reached: {args.max_steps} pilot steps", flush=True)

    # finalise: NEW model file only; base model + lrdecay checkpoint untouched
    weights_path = os.path.join(REPO_ROOT, "data",
                                "gpt_model_adamcarry_pilot.json")
    model.save(weights_path)
    print(f"saved pilot weights to {weights_path}", flush=True)
    samples = gen_samples(model, tok)
    frac, ok, n = real_word_fraction(
        " ".join(s["text"] for s in samples), word_set)
    print(f"final real-word fraction: {frac:.3f} ({ok}/{n})", flush=True)
    for s in samples:
        print(f"--- final prompt {s['prompt']!r} ---", flush=True)
        print(s["text"], flush=True)

    results = {
        "model": "char GPT (2-layer transformer, from scratch, pure Python)",
        "approach": "Adam-carry continuation of the 5,250-step LR-decay "
                    "model on the full 1.1MB Tiny Shakespeare: same data, "
                    "same batches, same fixed val set as the first "
                    "full-corpus pilot -- the ONLY changes are (1) Adam "
                    "state carried from data/gpt_lrdecay_checkpoint.json "
                    "(t=4950, never reset) and (2) small restart LR "
                    "0.0005 -> 0.0001 cosine",
        "continued_from": {
            "weights_file": "data/gpt_model_lrdecay.json",
            "adam_source": "data/gpt_lrdecay_checkpoint.json",
            "adam_t_restored": 4950,
            "steps": 5250,
            "val_loss_best": 1.7238084851179665,
            "results_file": "benchmarks/gpt_results_lrdecay.json",
        },
        "comparison_pilot": {
            "results_file": "benchmarks/gpt_fullcorpus_pilot_results.json",
            "approach": "fresh Adam, LR 0.002 -> 0.0001, same 150 steps",
            "val_loss_final": 1.7613533193916155,
            "real_word_fraction_final": 0.6944444444444444,
        },
        "corpus": dict(info, source="https://raw.githubusercontent.com/"
                       "karpathy/char-rnn/master/data/tinyshakespeare/"
                       "input.txt (public domain Shakespeare)"),
        "lr_schedule": {"lr0": LR0, "lr_min": LR_MIN,
                        "kind": "cosine over pilot steps"},
        "config": dict(CONFIG, steps_additional=steps_done),
        "seed": CONFIG["seed"],
        "parameters": model.num_parameters(),
        "val_curve": val_curve,
        "train_curve": train_curve,
        "val_loss_baseline": val_curve[0]["val_loss"],
        "val_loss_final": val_curve[-1]["val_loss"],
        "val_loss_best": min(v["val_loss"] for v in val_curve),
        "val_batches": CONFIG["val_batches"],
        "val_set": "FIXED old excerpt val split (last 10% of 160KB file), "
                   "excluded from training text",
        "train_wall_seconds": round(train_seconds, 1),
        "real_word_method": "fraction of alphabetic tokens in the 4 "
                            "generated samples present in the set of "
                            "lowercase words occurring >=5 times in the "
                            "full corpus",
        "real_word_fraction_final": frac,
        "real_word_counts_final": [ok, n],
        "samples": samples,
        "weights_file": "data/gpt_model_adamcarry_pilot.json",
        "checkpoint_file": "data/gpt_adamcarry_checkpoint.json",
        "note": ("Pilot only (150 steps). The 5,250-step model and its "
                 "checkpoint were never overwritten."),
    }
    if baseline_samples is not None:
        bfrac, bok, bn = real_word_fraction(
            " ".join(s["text"] for s in baseline_samples), word_set)
        results["baseline_samples"] = baseline_samples
        results["real_word_fraction_baseline"] = bfrac
        results["real_word_counts_baseline"] = [bok, bn]
    results_path = os.path.join(HERE, "gpt_adamcarry_pilot_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"saved results to {results_path}", flush=True)
    print(f"RESULT Adam-carry pilot: fixed-val "
          f"{val_curve[0]['val_loss']:.4f} -> {val_curve[-1]['val_loss']:.4f} "
          f"(best {results['val_loss_best']:.4f}) over {steps_done} steps "
          f"({train_seconds:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
