"""run_gpt_fresh_fullcorpus.py -- GPT readability, round 3: FRESH model.

WHY THIS RUN EXISTS: the 5,250-step model sits in a sharp minimum tuned
to the 160 KB excerpt (train loss ~1.44 vs val 1.7238 -- a 0.29-nat
memorisation gap). Both full-corpus continuations made it WORSE:
pilot 1 (fresh Adam, LR 0.002) val 1.7614, real-word 69.4%; pilot 2
(Adam carried, LR 0.0005) val 1.7438, real-word 74.3%. Pilot 2 proved
the restart transient is avoidable, but the outcome still stayed worse
than baseline 1.7238 / 83.5% -- so LR was not the main issue, the
distribution shift to fresh text was. The remaining untested candidate
is a FRESH model trained from scratch on the full Tiny Shakespeare
corpus (1,115,394 chars, ~7x the excerpt).

DESIGN (single variable isolated):
- SAME architecture as the shipped small model: 2 layers, n_embd 64,
  4 heads, block 64, d_ff 256, 107,453 params, seed 42.
- SAME data build as the two pilots (build_texts / rare-char removal /
  old val span excluded), SAME batch sequence (RNG seed 42), SAME fixed
  val set (last 10% of the 160 KB excerpt, 8 batches, seed 43), SAME
  real-word method -- so val loss and real-word fraction are directly
  comparable to baseline 1.7238 / 83.5%.
- FRESH random init (GPT(seed=42)) and FRESH Adam (t=0). The ONLY
  difference from the original model's recipe is the training text
  (full corpus instead of the 160 KB excerpt).
- LR: cosine 0.004 -> 0.0001 over max_steps. Grounded: the original
  model's 1.7238 came ONLY after an LR-decay phase (cosine 0.004 ->
  0.0001 over 2,000 steps, gpt_results_lrdecay.json); a constant-LR
  fresh run would end mid-plateau and understate what fresh training
  can do within the step budget.
- NO dropout, NO weight decay in this run -- deliberate. The 0.29-nat
  gap was measured on the small excerpt; on ~7x more unique text the
  per-example repetition drops sharply, so the memorisation pressure
  is already much lower. Adding regularisation would change a second
  variable and blur the comparison. If the train/val gap reappears on
  the full corpus, dropout/weight decay is the next isolated step.
  (It would also need changes to src/gpt.py, i.e. shipped code.)

STOP RULES (pre-registered before the run):
- At step 1,000: STOP if val(1000) > 2.5 AND val(1000) >=
  val(500) - 0.02 (no meaningful improvement over the last 500
  steps). Grounding: the original excerpt-trained model was at val
  ~2.2 at step ~1,000 (2.2184 at step 850, gpt_results_long.json);
  2.5 is 0.3 worse than the original trajectory at the same step
  count -- clearly tracking far above the baseline trajectory.
- Plateau: after step 1,000, stop if no >=0.02 val improvement for
  1,000 steps (same eps/window logic as run_gpt_long.py).
- Hard cap: --max-steps (default 3000).

CHECKPOINTING (mandatory -- VM restarts have killed long runs):
- Full checkpoint every chunk (default 25 steps) to
  data/gpt_fresh_fullcorpus_checkpoint.json (format
  gpt-fresh-fullcorpus-v1, atomic tmp + rename): weights + Adam +
  batch rng + step counters + curves. A restart loses at most one
  chunk; relaunch the same command to resume.
- Val evaluated every --val-every steps (default 250) on the fixed
  set, plus once at step 0 (fresh random init, expect ~ln(61)=4.11).
- NEVER overwrites data/gpt_lrdecay_checkpoint.json or
  data/gpt_model_lrdecay.json. Final weights go to a NEW file
  data/gpt_model_fresh_fullcorpus.json; results to
  benchmarks/gpt_fresh_fullcorpus_results.json.

Usage (low priority -- runs alongside the Words and GAN tracks):
    setsid nohup nice -n 10 python3 -u benchmarks/run_gpt_fresh_fullcorpus.py \
        --max-steps 3000 >> benchmarks/gpt_fresh_fullcorpus.log 2>&1 < /dev/null &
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
from run_gpt_adamcarry_pilot import (  # noqa: E402
    build_texts, build_word_set, real_word_fraction)

CONFIG = dict(_long.CONFIG)  # same model + training hyperparams
LR0 = 0.004        # matches the original training's LR and the LR-decay start
LR_MIN = 0.0001
CHECKPOINT_FORMAT = "gpt-fresh-fullcorpus-v1"
FULL_CORPUS = os.path.join(REPO_ROOT, "data", "tiny_shakespeare_full.txt")
PROMPTS = _long.PROMPTS  # same prompts/seeds: samples directly comparable

# Pre-registered stop thresholds (see module docstring for grounding).
STOP_STEP = 1000
STOP_VAL = 2.5
STOP_EPS = 0.02
PLATEAU_WINDOW = 1000
PLATEAU_EPS = 0.02


def lr_at(steps_done, t_decay):
    s = min(max(steps_done, 0), t_decay)
    return LR_MIN + 0.5 * (LR0 - LR_MIN) * (1.0 + math.cos(math.pi * s / t_decay))


def model_kwargs():
    return {
        "n_layer": CONFIG["n_layer"],
        "n_embd": CONFIG["n_embd"],
        "n_head": CONFIG["n_head"],
        "block_size": CONFIG["block_size"],
        "d_ff": CONFIG["d_ff"],
        "seed": CONFIG["seed"],
    }


def save_checkpoint(path, model, opt, rng, steps_done, train_seconds,
                    val_curve, train_curve):
    rng_state = rng.getstate()
    data = {
        "format": CHECKPOINT_FORMAT,
        "config": dict(CONFIG),
        "schedule": {"lr0": LR0, "lr_min": LR_MIN, "kind": "cosine"},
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


def val_at(val_curve, step):
    for entry in val_curve:
        if entry["step"] == step:
            return entry["val_loss"]
    return None


def finalize(model, tok, val_curve, train_curve, train_seconds,
             steps_done, stop_reason, word_set, weights_path, results_path,
             checkpoint_path, baseline_samples=None):
    model.save(weights_path)
    print(f"saved weights to {weights_path}", flush=True)
    samples = gen_samples(model, tok)
    frac, ok, n = real_word_fraction(
        " ".join(s["text"] for s in samples), word_set)
    print(f"final real-word fraction: {frac:.3f} ({ok}/{n})", flush=True)
    for s in samples:
        print(f"--- final prompt {s['prompt']!r} ---", flush=True)
        print(s["text"], flush=True)

    results = {
        "model": "char GPT (2-layer transformer, from scratch, pure Python)",
        "approach": "FRESH model trained from scratch on the full 1.1MB "
                    "Tiny Shakespeare (same architecture, same LR-decay "
                    "recipe, same fixed val set as the continuation "
                    "pilots). Single variable vs the shipped model: "
                    "training text (full corpus instead of the 160KB "
                    "excerpt). No dropout, no weight decay (deliberate "
                    "-- see driver docstring).",
        "baseline_to_beat": {
            "model": "5,250-step LR-decay model (excerpt-trained)",
            "val_loss_best": 1.7238084851179665,
            "real_word_fraction": 0.835,
            "results_file": "benchmarks/gpt_results_lrdecay.json",
        },
        "comparison_pilots": {
            "pilot1_fresh_adam": {
                "results_file": "benchmarks/gpt_fullcorpus_pilot_results.json",
                "val_loss_final": 1.7613533193916155,
                "real_word_fraction_final": 0.6944444444444444,
            },
            "pilot2_adam_carry": {
                "results_file": "benchmarks/gpt_adamcarry_pilot_results.json",
                "val_loss_final": 1.7438,
                "real_word_fraction_final": 0.743,
            },
        },
        "corpus": "data/tiny_shakespeare_full.txt (1,115,394 chars; "
                  "old 16k val span removed, 4 rare chars removed -- "
                  "see build_texts in run_gpt_adamcarry_pilot.py)",
        "lr_schedule": {"lr0": LR0, "lr_min": LR_MIN,
                        "kind": "cosine over max_steps"},
        "stop_rules": {
            "stop_step": STOP_STEP, "stop_val": STOP_VAL,
            "stop_eps": STOP_EPS,
            "plateau_window": PLATEAU_WINDOW, "plateau_eps": PLATEAU_EPS,
            "note": "stop at step 1000 if val > 2.5 with no >=0.02 "
                    "improvement over the previous 500 steps "
                    "(original model was ~2.2 at step ~1000); "
                    "plateau stop after 1000 steps without >=0.02 "
                    "improvement",
        },
        "config": dict(CONFIG, steps_total=steps_done),
        "seed": CONFIG["seed"],
        "parameters": model.num_parameters(),
        "val_curve": val_curve,
        "train_curve": train_curve,
        "val_loss_start": val_curve[0]["val_loss"],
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
        "stop_reason": stop_reason,
        "weights_file": weights_path,
        "checkpoint_file": checkpoint_path,
        "note": ("Fresh-from-scratch run on the full corpus. The "
                 "5,250-step model and its checkpoint were never "
                 "overwritten."),
    }
    if baseline_samples is not None:
        bfrac, bok, bn = real_word_fraction(
            " ".join(s["text"] for s in baseline_samples), word_set)
        results["baseline_samples"] = baseline_samples
        results["real_word_fraction_baseline"] = bfrac
        results["real_word_counts_baseline"] = [bok, bn]
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"saved results to {results_path}", flush=True)
    print(f"RESULT fresh full-corpus run: fixed-val "
          f"{val_curve[0]['val_loss']:.4f} -> {val_curve[-1]['val_loss']:.4f} "
          f"(best {results['val_loss_best']:.4f}) over {steps_done} steps "
          f"({train_seconds:.0f}s); real-word {frac:.3f}", flush=True)
    print(f"stop reason: {stop_reason}", flush=True)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-steps", type=int, default=3000)
    ap.add_argument("--chunk", type=int, default=25)
    ap.add_argument("--val-every", type=int, default=250)
    ap.add_argument("--checkpoint", default=os.path.join(
        REPO_ROOT, "data", "gpt_fresh_fullcorpus_checkpoint.json"))
    ap.add_argument("--weights", default=os.path.join(
        REPO_ROOT, "data", "gpt_model_fresh_fullcorpus.json"))
    ap.add_argument("--results", default=os.path.join(
        HERE, "gpt_fresh_fullcorpus_results.json"))
    ap.add_argument("--finalize-only", action="store_true",
                    help="write final model + results from the checkpoint "
                         "without training")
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
        model = GPT(vocab_size=tok.vocab_size, **model_kwargs())
        print(f"fresh model: {model.num_parameters()} params "
              f"(vocab {tok.vocab_size}, seed {CONFIG['seed']})", flush=True)
        opt = Adam(lr=CONFIG["lr"])
        rng = random.Random(CONFIG["seed"])
        steps_done = 0
        train_seconds = 0.0
        val_curve = []
        train_curve = []
        t0 = time.time()
        v0 = evaluate(model, val_ids, CONFIG["val_batches"],
                      CONFIG["block_size"], seed=CONFIG["seed"] + 1)
        print(f"  val at step 0 (fresh random init, expect ~ln(61)=4.11): "
              f"{v0:.4f} ({time.time()-t0:.0f}s)", flush=True)
        val_curve.append({"step": 0, "val_loss": v0})
        baseline_samples = gen_samples(model, tok)
        frac, ok, n = real_word_fraction(
            " ".join(s["text"] for s in baseline_samples), word_set)
        print(f"  step-0 real-word fraction: {frac:.3f} ({ok}/{n})",
              flush=True)
        for s in baseline_samples:
            print(f"--- step-0 prompt {s['prompt']!r} ---", flush=True)
            print(s["text"], flush=True)
        save_checkpoint(args.checkpoint, model, opt, rng, steps_done,
                        train_seconds, val_curve, train_curve)

    if args.finalize_only:
        print("finalize-only: writing model + results from checkpoint",
              flush=True)
        finalize(model, tok, val_curve, train_curve, train_seconds,
                 steps_done, "finalize-only from checkpoint", word_set,
                 args.weights, args.results, args.checkpoint)
        return

    best_val = min(v["val_loss"] for v in val_curve)
    best_step = max(v["step"] for v in val_curve
                    if v["val_loss"] <= best_val + 1e-12)
    print(f"=== GPT fresh full-corpus run: cosine {LR0} -> {LR_MIN} over "
          f"{args.max_steps} steps, chunk={args.chunk}, val every "
          f"{args.val_every} steps, batch {CONFIG['batch_size']}, "
          f"block {CONFIG['block_size']} ===", flush=True)
    print(f"  starting at step {steps_done}, best fixed-val so far "
          f"{best_val:.4f} at step {best_step}", flush=True)
    print(f"  stop rules: at step {STOP_STEP} stop if val > {STOP_VAL} "
          f"with no >={STOP_EPS} improvement over previous 500 steps; "
          f"plateau: no >={PLATEAU_EPS} improvement for "
          f"{PLATEAU_WINDOW} steps after step {STOP_STEP}", flush=True)

    stop_reason = None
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
        did_val = False
        if steps_done % args.val_every == 0 or steps_done == args.max_steps:
            t0 = time.time()
            v = evaluate(model, val_ids, CONFIG["val_batches"],
                         CONFIG["block_size"], seed=CONFIG["seed"] + 1)
            val_curve.append({"step": steps_done, "val_loss": v})
            did_val = True
            if v < best_val - PLATEAU_EPS:
                best_val = v
                best_step = steps_done
            print(f"  step {steps_done:4d}/{args.max_steps}: train "
                  f"{loss:.4f} val {v:.4f} (best {best_val:.4f} @ "
                  f"{best_step})  lr {lr_at(steps_done, args.max_steps):.6f}  "
                  f"chunk {dt:.0f}s + val {time.time()-t0:.0f}s, "
                  f"{train_seconds:.0f}s banked", flush=True)
        else:
            print(f"  step {steps_done:4d}/{args.max_steps}: train "
                  f"{loss:.4f} lr {lr_at(steps_done, args.max_steps):.6f}  "
                  f"chunk {dt:.0f}s, {train_seconds:.0f}s banked",
                  flush=True)
        save_checkpoint(args.checkpoint, model, opt, rng, steps_done,
                        train_seconds, val_curve, train_curve)

        # Pre-registered stop rule at step 1,000.
        if did_val and steps_done == STOP_STEP:
            v1000 = val_at(val_curve, STOP_STEP)
            v500 = val_at(val_curve, STOP_STEP - 500)
            if (v1000 is not None and v500 is not None
                    and v1000 > STOP_VAL and v1000 >= v500 - STOP_EPS):
                stop_reason = (f"stop rule at step {STOP_STEP}: val "
                               f"{v1000:.4f} > {STOP_VAL} with no "
                               f">={STOP_EPS} improvement over the "
                               f"previous 500 steps (val at 500: "
                               f"{v500:.4f}) -- tracking far above the "
                               f"original trajectory (~2.2 at step ~1000)")
                print(f"STOP: {stop_reason}", flush=True)
                break
        # Plateau rule after step 1,000.
        if did_val and steps_done > STOP_STEP and best_step is not None:
            if steps_done - best_step >= PLATEAU_WINDOW:
                stop_reason = (f"plateau: no >={PLATEAU_EPS} val "
                               f"improvement for {PLATEAU_WINDOW} steps "
                               f"(best {best_val:.4f} at step {best_step})")
                print(f"STOP: {stop_reason}", flush=True)
                break
    if stop_reason is None:
        stop_reason = f"cap reached: {args.max_steps} steps"
        print(f"STOP: {stop_reason}", flush=True)

    finalize(model, tok, val_curve, train_curve, train_seconds,
             steps_done, stop_reason, word_set, args.weights, args.results,
             args.checkpoint, baseline_samples=baseline_samples)


if __name__ == "__main__":
    main()
