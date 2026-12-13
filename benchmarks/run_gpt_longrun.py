"""run_gpt_longrun.py -- GPT readability: MUCH LONGER TRAINING, the last
untested lever. Boss approved 2026-12-13 ~00:35 IST.

WHY THIS RUN EXISTS: every other lever is falsified at 2 layers /
107,453 params -- full-corpus continuation of the shipped model
(1.7614), Adam-carry (1.7438), fresh model on full corpus at 5,000
steps (1.8000 final / 1.7945 best, real-word 77.9%), dropout+weight
decay pilot (2.3744 vs control 2.3716). The shipped excerpt-trained
model (5,250 steps, val 1.7238, real-word 83.5%) remains unbeaten.
The only untested candidate is much longer training of the fresh
full-corpus model. This run tests it decisively: +10,000 steps
(total 15,000, ~3.84M char-positions seen vs the shipped model's
~1.34M). If it still cannot beat 1.7238, capacity at this size is
the ceiling, not data or steps.

DESIGN (pre-registered):
- Continue from data/gpt_fresh_continuation_checkpoint.json (5,000
  total steps, val 1.8000 final / 1.7945 best). Adam CARRIED
  (t=5000, never reset), RNG CARRIED (batch sequence continues).
  NEVER touch data/gpt_lrdecay_checkpoint.json,
  data/gpt_model_lrdecay.json, or the fresh/continuation files --
  all outputs go to NEW longrun files.
- LR: single cosine 0.0015 -> 0.00005 sized for the full 10,000
  steps. Justification from previous curves: fresh run cosine
  0.004->0.0001/3,000 reached 1.8482; continuation 0.002->0.0001/
  2,000 reached best 1.7945 but bumped to 1.9104 at +250 from the
  restart. Peak 0.0015 is gentler (smaller transient); sizing the
  cosine to 10,000 steps keeps LR >0.001 for ~3,700 steps and
  >0.0005 for ~7,300 steps -- a long productive phase plus a long
  final decay, where both previous phases gained most. Floor
  0.00005 (half the previous 0.0001) for a deeper final settle.
- NO dropout, NO weight decay (falsified in the pilot). Single
  variable vs the 5,000-step point: training length + schedule.
- SAME architecture, SAME data build (build_texts), SAME fixed val
  set (last 10% of 160KB excerpt, 8 batches, seed 43), SAME
  real-word method, SAME prompts/seeds. Every number comparable.
- Val every 250 steps. At each new best val: save best weights to
  data/gpt_model_longrun_best.json and record samples + real-word
  fraction at that point.
- Smoke test on first launch: restored weights must reproduce the
  continuation final val 1.8000 exactly before training starts.

SUCCESS (pre-registered): val < 1.7238 AND real-word > 83.5% at the
same eval point. Report best-val point and final point either way.
Do not claim readability from val loss alone.

STOP RULES (pre-registered):
- Cap: 10,000 long-run steps (total 15,000).
- Plateau early-stop, only before long-run step 8,000: if >=6,000
  long-run steps are done AND the best val in the last 2,500 steps
  does not beat the best val before that window by >=0.01 AND the
  overall best val is > 1.77, stop and report the plateau. (The
  final 2,000 steps are the deep-decay phase where previous gains
  concentrated; reaching them means finishing. A best val <=1.77
  is close enough that decay could still cross 1.7238, so it never
  triggers an early stop.)
- Divergence guard: stop if val > 2.5 at any val check.

CHECKPOINTING (mandatory -- VM restarts kill long runs):
- Full checkpoint every chunk (25 steps) to
  data/gpt_longrun_checkpoint.json (format gpt-longrun-v1, atomic
  tmp + rename): weights + Adam + RNG + curves + best record.
  Relaunching the same command resumes bit-identically; a monitor
  script (benchmarks/gpt_longrun_monitor.sh) relaunches after
  restarts until the results file exists.

Usage (low priority, via monitor):
    setsid nohup nice -n 10 bash benchmarks/gpt_longrun_monitor.sh \
        >> benchmarks/gpt_longrun_monitor.log 2>&1 < /dev/null &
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

from gpt import Adam, GPT, evaluate, load_corpus, random_batch  # noqa: E402
import run_gpt_long as _long  # noqa: E402
from run_gpt_adamcarry_pilot import (  # noqa: E402
    build_texts, build_word_set, real_word_fraction)
from run_gpt_fresh_continuation import (  # noqa: E402
    load_continuation_checkpoint)

CONFIG = dict(_long.CONFIG)
LR0 = 0.0015
LR_MIN = 0.00005
CHECKPOINT_FORMAT = "gpt-longrun-v1"
BASE_CHECKPOINT = os.path.join(REPO_ROOT, "data",
                               "gpt_fresh_continuation_checkpoint.json")
BASE_RESULTS = os.path.join(HERE, "gpt_fresh_continuation_results.json")
FULL_CORPUS = os.path.join(REPO_ROOT, "data", "tiny_shakespeare_full.txt")
PROMPTS = _long.PROMPTS
BASE_STEPS = 5000
BASE_VAL_FINAL = 1.7999870116004988
BASELINE_VAL = 1.7238084851179665
BASELINE_REAL_WORD = 0.835
DIVERGE_VAL = 2.5
# Plateau early-stop (pre-registered, see docstring)
PLATEAU_MIN_STEPS = 6000
PLATEAU_WINDOW = 2500
PLATEAU_MIN_GAIN = 0.01
PLATEAU_VAL_FLOOR = 1.77
PLATEAU_LAST_STEP = 8000


def lr_at(long_steps_done, t_decay):
    s = min(max(long_steps_done, 0), t_decay)
    return LR_MIN + 0.5 * (LR0 - LR_MIN) * (1.0 + math.cos(math.pi * s / t_decay))


def gen_samples(model, tok):
    samples = []
    for prompt in PROMPTS:
        ids = model.generate(tok.encode(prompt), 80, temperature=0.8,
                             top_k=40, seed=1234, context=32)
        samples.append({"prompt": prompt, "text": tok.decode(ids),
                        "temperature": 0.8, "top_k": 40})
    return samples


def save_checkpoint(path, model, opt, rng, long_steps_done,
                    train_seconds_long, val_curve, train_curve, best):
    rng_state = rng.getstate()
    data = {
        "format": CHECKPOINT_FORMAT,
        "config": dict(CONFIG),
        "schedule": {"lr0": LR0, "lr_min": LR_MIN,
                     "kind": "cosine over 10000 long-run steps"},
        "base": {"checkpoint": BASE_CHECKPOINT,
                 "base_steps": BASE_STEPS},
        "long_steps_done": long_steps_done,
        "total_steps_done": BASE_STEPS + long_steps_done,
        "train_seconds_longrun": train_seconds_long,
        "val_curve": val_curve,
        "train_curve": train_curve,
        "best": best,
        "weights": model.get_weights(),
        "adam": _long._adam_snapshot(opt, model.parameters()),
        "rng_state": [rng_state[0], list(rng_state[1]), rng_state[2]],
    }
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f)
    os.replace(tmp, path)


def load_longrun_checkpoint(path):
    with open(path) as f:
        data = json.load(f)
    if data.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{path}: unknown checkpoint format "
                         f"{data.get('format')!r}")
    assert data["config"] == CONFIG, "checkpoint config mismatch"
    assert data["base"]["base_steps"] == BASE_STEPS, "base steps mismatch"
    model = GPT(**data["weights"]["config"])
    model.set_weights(data["weights"])
    opt = Adam(lr=CONFIG["lr"])
    _long._adam_restore(opt, model.parameters(), data["adam"])
    rng_state = data["rng_state"]
    rng = random.Random()
    rng.setstate((rng_state[0], tuple(rng_state[1]), rng_state[2]))
    return (model, opt, rng, data["long_steps_done"],
            data["train_seconds_longrun"], data["val_curve"],
            data["train_curve"], data["best"])


def plateau_triggered(val_curve, long_steps_done):
    """Pre-registered plateau rule; returns evidence string or None."""
    if long_steps_done < PLATEAU_MIN_STEPS:
        return None
    if long_steps_done >= PLATEAU_LAST_STEP:
        return None
    evals = [(v["long_step"], v["val_loss"]) for v in val_curve
             if v["long_step"] > 0]
    if not evals:
        return None
    overall_best = min(v for _, v in evals)
    if overall_best <= PLATEAU_VAL_FLOOR:
        return None
    window_start = long_steps_done - PLATEAU_WINDOW
    before = [v for s, v in evals if s <= window_start]
    window = [v for s, v in evals if s > window_start]
    if not before or not window:
        return None
    best_before = min(before)
    best_window = min(window)
    if best_window > best_before - PLATEAU_MIN_GAIN:
        return (f"plateau: {long_steps_done} long-run steps done; best "
                f"val in last {PLATEAU_WINDOW} steps {best_window:.4f} "
                f"did not beat prior best {best_before:.4f} by "
                f">={PLATEAU_MIN_GAIN}; overall best {overall_best:.4f} "
                f"> {PLATEAU_VAL_FLOOR}")
    return None


def finalize(model, tok, val_curve, train_curve, train_seconds_long,
             long_steps_done, stop_reason, word_set, best,
             weights_path, best_weights_path, results_path,
             checkpoint_path, start_samples, start_frac, start_counts):
    model.save(weights_path)
    print(f"saved final weights to {weights_path}", flush=True)
    samples = gen_samples(model, tok)
    frac, ok, n = real_word_fraction(
        " ".join(s["text"] for s in samples), word_set)
    print(f"final real-word fraction: {frac:.3f} ({ok}/{n})", flush=True)
    for s in samples:
        print(f"--- final prompt {s['prompt']!r} ---", flush=True)
        print(s["text"], flush=True)
    if best is not None:
        print(f"best val {best['val_loss']:.4f} at total step "
              f"{best['total_step']} (long-run {best['long_step']}), "
              f"real-word {best['real_word_fraction']:.3f} "
              f"({best['real_word_counts'][0]}/"
              f"{best['real_word_counts'][1]})", flush=True)
        for s in best["samples"]:
            print(f"--- best prompt {s['prompt']!r} ---", flush=True)
            print(s["text"], flush=True)

    with open(BASE_RESULTS) as f:
        base = json.load(f)
    final_val = val_curve[-1]["val_loss"]
    success = bool(best is not None
                   and best["val_loss"] < BASELINE_VAL
                   and best["real_word_fraction"] > BASELINE_REAL_WORD)
    results = {
        "model": "char GPT (2-layer transformer, from scratch, pure Python)",
        "approach": "MUCH LONGER TRAINING of the fresh full-corpus model: "
                    "continue from 5,000 steps (val 1.8000) for +10,000 "
                    "steps (total 15,000), single cosine LR 0.0015 -> "
                    "0.00005, Adam carried (t=5000), RNG carried. Last "
                    "untested lever; dropout/WD falsified and not used. "
                    "Same data, same fixed val set, same real-word "
                    "method, same prompts/seeds.",
        "continued_from": {
            "weights_file": "data/gpt_model_fresh_continuation.json",
            "checkpoint": "data/gpt_fresh_continuation_checkpoint.json",
            "steps": BASE_STEPS,
            "val_loss_final": base["val_loss_final"],
            "val_loss_best": base["val_loss_best"],
            "real_word_fraction": base["real_word_fraction_final"],
            "results_file": "benchmarks/gpt_fresh_continuation_results.json",
        },
        "baseline_to_beat": {
            "model": "5,250-step LR-decay model (excerpt-trained, shipped)",
            "val_loss_best": BASELINE_VAL,
            "real_word_fraction": BASELINE_REAL_WORD,
            "results_file": "benchmarks/gpt_results_lrdecay.json",
        },
        "success_criterion_preregistered": "val < 1.7238 AND real-word "
                                           "> 83.5% at the same eval point",
        "success": success,
        "corpus": "data/tiny_shakespeare_full.txt (1,115,394 chars; "
                  "old 16k val span removed -- see build_texts)",
        "lr_schedule": {"lr0": LR0, "lr_min": LR_MIN,
                        "kind": "cosine over 10000 long-run steps"},
        "config": dict(CONFIG, steps_additional=long_steps_done,
                       steps_total=BASE_STEPS + long_steps_done),
        "seed": CONFIG["seed"],
        "parameters": model.num_parameters(),
        "val_curve": val_curve,
        "train_curve": train_curve,
        "val_loss_start": val_curve[0]["val_loss"],
        "val_loss_final": final_val,
        "val_loss_best": best["val_loss"] if best else None,
        "val_loss_best_total_step": best["total_step"] if best else None,
        "val_batches": CONFIG["val_batches"],
        "val_set": "FIXED old excerpt val split (last 10% of 160KB file), "
                   "excluded from training text",
        "train_wall_seconds_longrun": round(train_seconds_long, 1),
        "real_word_method": "fraction of alphabetic tokens in the 4 "
                            "generated samples present in the set of "
                            "lowercase words occurring >=5 times in the "
                            "full corpus",
        "real_word_fraction_start": start_frac,
        "real_word_counts_start": start_counts,
        "real_word_fraction_final": frac,
        "real_word_counts_final": [ok, n],
        "real_word_fraction_best": (best["real_word_fraction"]
                                    if best else None),
        "real_word_counts_best": (best["real_word_counts"]
                                  if best else None),
        "samples_start": start_samples,
        "samples": samples,
        "samples_best": best["samples"] if best else None,
        "stop_reason": stop_reason,
        "weights_file": weights_path,
        "best_weights_file": best_weights_path,
        "checkpoint_file": checkpoint_path,
        "note": ("Long-run continuation. Shipped GPT files and "
                 "fresh/continuation files were never overwritten."),
    }
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"saved results to {results_path}", flush=True)
    print(f"RESULT GPT long run: fixed-val {val_curve[0]['val_loss']:.4f} "
          f"-> final {final_val:.4f}, best "
          f"{best['val_loss']:.4f} @ total {best['total_step']} "
          f"(baseline {BASELINE_VAL:.4f}); real-word start "
          f"{start_frac:.3f} -> final {frac:.3f}, best-point "
          f"{best['real_word_fraction']:.3f} (baseline "
          f"{BASELINE_REAL_WORD}); success={success}; "
          f"{train_seconds_long:.0f}s long-run wall", flush=True)
    print(f"stop reason: {stop_reason}", flush=True)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-steps", type=int, default=10000,
                    help="long-run steps (default 10000)")
    ap.add_argument("--chunk", type=int, default=25)
    ap.add_argument("--val-every", type=int, default=250)
    ap.add_argument("--checkpoint", default=os.path.join(
        REPO_ROOT, "data", "gpt_longrun_checkpoint.json"))
    ap.add_argument("--weights", default=os.path.join(
        REPO_ROOT, "data", "gpt_model_longrun.json"))
    ap.add_argument("--best-weights", default=os.path.join(
        REPO_ROOT, "data", "gpt_model_longrun_best.json"))
    ap.add_argument("--results", default=os.path.join(
        HERE, "gpt_longrun_results.json"))
    ap.add_argument("--smoke-test", action="store_true",
                    help="load base checkpoint, reproduce val 1.8000, "
                         "run 2 steps, exit without saving")
    args = ap.parse_args()

    train_ids, val_ids, tok, info = build_texts()
    print(f"corpus: {info}", flush=True)
    word_set = build_word_set(load_corpus(FULL_CORPUS))
    print(f"real-word set: {len(word_set)} words", flush=True)

    if os.path.exists(args.checkpoint):
        (model, opt, rng, long_steps_done, train_seconds_long,
         val_curve, train_curve, best) = \
            load_longrun_checkpoint(args.checkpoint)
        print(f"RESUMED long run from {args.checkpoint}: "
              f"{long_steps_done} long-run steps done "
              f"(total {BASE_STEPS + long_steps_done}), "
              f"{train_seconds_long:.0f}s banked, last val "
              f"{val_curve[-1]['val_loss']:.4f}, best "
              f"{best['val_loss']:.4f} @ total {best['total_step']}, "
              f"adam t={opt.t}", flush=True)
        start_samples = None
        start_frac = None
        start_counts = None
    else:
        (model, opt, rng, cont_steps, _tsec_cont, _tsec_total,
         _vc, _tc) = load_continuation_checkpoint(BASE_CHECKPOINT)
        assert BASE_STEPS == 3000 + cont_steps, \
            f"base steps mismatch: cont {cont_steps}"
        print(f"loaded base checkpoint {BASE_CHECKPOINT}: "
              f"{BASE_STEPS} total steps, adam t={opt.t}", flush=True)
        t0 = time.time()
        v0 = evaluate(model, val_ids, CONFIG["val_batches"],
                      CONFIG["block_size"], seed=CONFIG["seed"] + 1)
        print(f"  val at long-run step 0 (must reproduce "
              f"{BASE_VAL_FINAL:.4f}): {v0:.4f} "
              f"({time.time()-t0:.0f}s)", flush=True)
        assert abs(v0 - BASE_VAL_FINAL) < 1e-6, \
            f"resume val mismatch: {v0} vs {BASE_VAL_FINAL}"
        start_samples = gen_samples(model, tok)
        start_frac, sok, sn = real_word_fraction(
            " ".join(s["text"] for s in start_samples), word_set)
        start_counts = [sok, sn]
        print(f"  start real-word fraction: {start_frac:.3f} "
              f"({sok}/{sn})", flush=True)
        for s in start_samples:
            print(f"--- start prompt {s['prompt']!r} ---", flush=True)
            print(s["text"], flush=True)
        long_steps_done = 0
        train_seconds_long = 0.0
        val_curve = [{"step": BASE_STEPS, "long_step": 0,
                      "val_loss": v0}]
        train_curve = []
        best = {"val_loss": v0, "total_step": BASE_STEPS,
                "long_step": 0, "real_word_fraction": start_frac,
                "real_word_counts": start_counts,
                "samples": start_samples}
        if not args.smoke_test:
            model.save(args.best_weights)
            print(f"saved start-point best weights to "
                  f"{args.best_weights}", flush=True)

    if args.smoke_test:
        for _ in range(2):
            lr = lr_at(long_steps_done, args.max_steps)
            batch = random_batch(train_ids, CONFIG["batch_size"],
                                 CONFIG["block_size"], rng)
            loss = model.train_step(batch, opt, clip=CONFIG["clip"], lr=lr)
            long_steps_done += 1
            print(f"  smoke step {long_steps_done}: train {loss:.4f} "
                  f"lr {lr:.6f} adam t={opt.t}", flush=True)
        print("SMOKE TEST PASSED: checkpoint loads, val reproduces "
              "1.8000, training steps run, Adam t advances. "
              "Nothing saved.", flush=True)
        return

    print(f"=== GPT LONG RUN: +{args.max_steps} steps (total "
          f"{BASE_STEPS + args.max_steps}), cosine {LR0} -> {LR_MIN}, "
          f"Adam carried (t={opt.t}), chunk={args.chunk}, val every "
          f"{args.val_every}, batch {CONFIG['batch_size']}, block "
          f"{CONFIG['block_size']} ===", flush=True)
    print(f"  starting at long-run step {long_steps_done} "
          f"(total {BASE_STEPS + long_steps_done}), best val "
          f"{best['val_loss']:.4f} @ total {best['total_step']}; "
          f"baseline to beat {BASELINE_VAL:.4f} / real-word "
          f"{BASELINE_REAL_WORD}", flush=True)
    print(f"  plateau rule: stop before step {PLATEAU_LAST_STEP} if "
          f">={PLATEAU_MIN_STEPS} steps done, best-in-last-"
          f"{PLATEAU_WINDOW} gain <{PLATEAU_MIN_GAIN}, best val "
          f">{PLATEAU_VAL_FLOOR}; divergence guard val > {DIVERGE_VAL}",
          flush=True)

    stop_reason = None
    while long_steps_done < args.max_steps:
        chunk_steps = min(args.chunk, args.max_steps - long_steps_done)
        t0 = time.time()
        for _ in range(chunk_steps):
            lr = lr_at(long_steps_done, args.max_steps)
            batch = random_batch(train_ids, CONFIG["batch_size"],
                                 CONFIG["block_size"], rng)
            loss = model.train_step(batch, opt, clip=CONFIG["clip"], lr=lr)
            long_steps_done += 1
        dt = time.time() - t0
        train_seconds_long += dt
        total_steps = BASE_STEPS + long_steps_done
        train_curve.append({"step": total_steps,
                            "long_step": long_steps_done,
                            "train_loss": loss,
                            "lr": lr_at(long_steps_done - 1,
                                        args.max_steps)})
        did_val = False
        v = None
        if (long_steps_done % args.val_every == 0
                or long_steps_done == args.max_steps):
            t0 = time.time()
            v = evaluate(model, val_ids, CONFIG["val_batches"],
                         CONFIG["block_size"], seed=CONFIG["seed"] + 1)
            val_curve.append({"step": total_steps,
                              "long_step": long_steps_done,
                              "val_loss": v})
            did_val = True
            if v < best["val_loss"]:
                samples_b = gen_samples(model, tok)
                frac_b, ok_b, n_b = real_word_fraction(
                    " ".join(s["text"] for s in samples_b), word_set)
                best = {"val_loss": v, "total_step": total_steps,
                        "long_step": long_steps_done,
                        "real_word_fraction": frac_b,
                        "real_word_counts": [ok_b, n_b],
                        "samples": samples_b}
                model.save(args.best_weights)
                print(f"  NEW BEST val {v:.4f} @ total {total_steps}, "
                      f"real-word {frac_b:.3f} ({ok_b}/{n_b}); best "
                      f"weights saved", flush=True)
            print(f"  long {long_steps_done:5d}/{args.max_steps} "
                  f"(total {total_steps}): train {loss:.4f} val {v:.4f} "
                  f"(best {best['val_loss']:.4f} @ "
                  f"{best['total_step']})  "
                  f"lr {lr_at(long_steps_done, args.max_steps):.6f}  "
                  f"chunk {dt:.0f}s + val {time.time()-t0:.0f}s, "
                  f"{train_seconds_long:.0f}s banked", flush=True)
        else:
            print(f"  long {long_steps_done:5d}/{args.max_steps} "
                  f"(total {total_steps}): train {loss:.4f} "
                  f"lr {lr_at(long_steps_done, args.max_steps):.6f}  "
                  f"chunk {dt:.0f}s, {train_seconds_long:.0f}s banked",
                  flush=True)
        save_checkpoint(args.checkpoint, model, opt, rng,
                        long_steps_done, train_seconds_long,
                        val_curve, train_curve, best)

        if did_val and v > DIVERGE_VAL:
            stop_reason = (f"divergence guard: val {v:.4f} > "
                           f"{DIVERGE_VAL} at long-run step "
                           f"{long_steps_done} (total {total_steps})")
            print(f"STOP: {stop_reason}", flush=True)
            break
        if did_val:
            evidence = plateau_triggered(val_curve, long_steps_done)
            if evidence is not None:
                stop_reason = f"early stop, {evidence}"
                print(f"STOP: {stop_reason}", flush=True)
                break
    if stop_reason is None:
        stop_reason = (f"cap reached: {args.max_steps} long-run steps "
                       f"(total {BASE_STEPS + args.max_steps})")
        print(f"STOP: {stop_reason}", flush=True)

    if start_samples is None:
        with open(BASE_RESULTS) as f:
            base = json.load(f)
        start_samples = base["samples"]
        start_frac = base["real_word_fraction_final"]
        start_counts = base["real_word_counts_final"]

    finalize(model, tok, val_curve, train_curve, train_seconds_long,
             long_steps_done, stop_reason, word_set, best,
             args.weights, args.best_weights, args.results,
             args.checkpoint, start_samples, start_frac, start_counts)


if __name__ == "__main__":
    main()
