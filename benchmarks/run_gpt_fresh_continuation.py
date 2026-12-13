"""run_gpt_fresh_continuation.py -- GPT readability, round 4: CONTINUE the
fresh full-corpus model with an LR-decay phase.

WHY THIS RUN EXISTS: the fresh-from-scratch model (3,000 steps, full
Tiny Shakespeare, final val 1.8482, real-word 61.8%) is an honest
negative vs baseline 1.7238 / 83.5% -- BUT the hypothesis is NOT
falsified. The original excerpt-trained model was at val 1.9131 at
~3,250 steps and reached 1.7238 ONLY after an additional 2,000-step
LR-decay continuation. The fresh model is ahead of the original's
trajectory at the same step count, val was still improving at the cap
(1.8956 -> 1.8654 -> 1.8513 -> 1.8482), and the memorisation gap is
gone (train ~1.89 vs val 1.8482). This run mirrors the original's
successful LR-decay continuation on the fresh model: ~2,000 more
steps, fresh cosine decay, same fixed val set. If it does not close
the gap toward ~1.72, the fresh-full-corpus hypothesis is falsified
at this model size.

DESIGN (mirrors the original LR-decay continuation, gpt_results_lrdecay.json):
- Continue from data/gpt_fresh_fullcorpus_checkpoint.json (format
  gpt-fresh-fullcorpus-v1, 3,000 steps, val 1.8482). NEVER touch
  data/gpt_lrdecay_checkpoint.json or data/gpt_model_lrdecay.json.
- Adam state CARRIED from the fresh checkpoint (m/v moments + step
  counter t=3000, restored via run_gpt_long._adam_restore, never
  reset). The adam-carry pilot proved a carried Adam avoids the
  restart transient.
- RNG state CARRIED, so the batch sequence continues exactly where
  the fresh run left off (same seed-42 sequence).
- SAME architecture (2 layers, n_embd 64, 4 heads, block 64, d_ff
  256, 107,453 params), SAME data build (build_texts), SAME fixed
  val set (last 10% of the 160 KB excerpt, 8 batches, seed 43),
  SAME real-word method, SAME prompts/seeds.
- LR: FRESH cosine 0.002 -> 0.0001 over the 2,000 continuation
  steps. Grounded: the original's LR-decay continuation used
  0.004 -> 0.0001 over 2,000 steps from a 3,250-step model; here
  the start LR is halved (0.002) because the fresh model is already
  at val 1.85 and a full 0.004 restart risks a transient -- the
  same reasoning as the adam-carry pilot's small restart LR.
- NO dropout, NO weight decay -- same single-variable design as the
  fresh run. If the continuation does not close the gap, dropout /
  weight decay is the next isolated candidate (needs a decision).
- Val evaluated every --val-every steps (default 250) on the fixed
  set, plus once at continuation step 0 (must reproduce 1.8482 --
  smoke test that the resume is exact).

STOP RULES:
- Hard cap: --max-steps continuation steps (default 2000).
- Divergence guard only: stop if val > 2.5 at any val check (same
  threshold as the fresh run's stop_val). A run above 2.5 is broken,
  not informative; continuing it would waste hours.

CHECKPOINTING (mandatory -- VM restarts have killed long runs):
- Full checkpoint every chunk (default 25 steps) to NEW file
  data/gpt_fresh_continuation_checkpoint.json (format
  gpt-fresh-continuation-v1, atomic tmp + rename): weights + Adam +
  batch rng + step counters + combined curves. The fresh checkpoint
  is NEVER overwritten. A restart loses at most one chunk; relaunch
  the same command to resume (it loads the continuation checkpoint
  if present, else the fresh checkpoint).
- Final weights go to a NEW file
  data/gpt_model_fresh_continuation.json; results to
  benchmarks/gpt_fresh_continuation_results.json.

Usage (low priority):
    setsid nohup nice -n 10 python3 -u benchmarks/run_gpt_fresh_continuation.py \
        --max-steps 2000 >> benchmarks/gpt_fresh_continuation.log 2>&1 < /dev/null &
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
from run_gpt_fresh_fullcorpus import load_checkpoint as load_fresh_checkpoint  # noqa: E402

CONFIG = dict(_long.CONFIG)  # same model + training hyperparams
LR0 = 0.002        # halved restart LR (see docstring)
LR_MIN = 0.0001
CHECKPOINT_FORMAT = "gpt-fresh-continuation-v1"
FRESH_CHECKPOINT = os.path.join(REPO_ROOT, "data",
                                "gpt_fresh_fullcorpus_checkpoint.json")
FRESH_RESULTS = os.path.join(HERE, "gpt_fresh_fullcorpus_results.json")
FULL_CORPUS = os.path.join(REPO_ROOT, "data", "tiny_shakespeare_full.txt")
PROMPTS = _long.PROMPTS  # same prompts/seeds: samples directly comparable
BASE_STEPS = 3000  # steps already banked in the fresh checkpoint
DIVERGE_VAL = 2.5  # divergence guard (same threshold as fresh run)


def lr_at(cont_steps_done, t_decay):
    s = min(max(cont_steps_done, 0), t_decay)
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


def save_checkpoint(path, model, opt, rng, cont_steps_done,
                    train_seconds_cont, train_seconds_total,
                    val_curve, train_curve):
    rng_state = rng.getstate()
    data = {
        "format": CHECKPOINT_FORMAT,
        "config": dict(CONFIG),
        "schedule": {"lr0": LR0, "lr_min": LR_MIN,
                     "kind": "cosine over continuation steps"},
        "base": {"checkpoint": FRESH_CHECKPOINT,
                 "base_steps": BASE_STEPS},
        "cont_steps_done": cont_steps_done,
        "total_steps_done": BASE_STEPS + cont_steps_done,
        "train_seconds_continuation": train_seconds_cont,
        "train_seconds_total": train_seconds_total,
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


def load_continuation_checkpoint(path):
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
    return (model, opt, rng, data["cont_steps_done"],
            data["train_seconds_continuation"],
            data["train_seconds_total"],
            data["val_curve"], data["train_curve"])


def gen_samples(model, tok):
    samples = []
    for prompt in PROMPTS:
        ids = model.generate(tok.encode(prompt), 80, temperature=0.8,
                             top_k=40, seed=1234, context=32)
        samples.append({"prompt": prompt, "text": tok.decode(ids),
                        "temperature": 0.8, "top_k": 40})
    return samples


def finalize(model, tok, val_curve, train_curve, train_seconds_cont,
             train_seconds_total, cont_steps_done, stop_reason, word_set,
             weights_path, results_path, checkpoint_path,
             start_samples, start_frac, start_counts):
    model.save(weights_path)
    print(f"saved weights to {weights_path}", flush=True)
    samples = gen_samples(model, tok)
    frac, ok, n = real_word_fraction(
        " ".join(s["text"] for s in samples), word_set)
    print(f"final real-word fraction: {frac:.3f} ({ok}/{n})", flush=True)
    for s in samples:
        print(f"--- final prompt {s['prompt']!r} ---", flush=True)
        print(s["text"], flush=True)

    with open(FRESH_RESULTS) as f:
        fresh = json.load(f)
    cont_val_curve = [v for v in val_curve if v["step"] > BASE_STEPS]
    results = {
        "model": "char GPT (2-layer transformer, from scratch, pure Python)",
        "approach": "LR-decay CONTINUATION of the fresh-from-scratch "
                    "full-corpus model (3,000 steps, val 1.8482): +2,000 "
                    "steps, fresh cosine LR 0.002 -> 0.0001, Adam carried "
                    "(t=3000), RNG carried (batch sequence continues). "
                    "Mirrors the original model's successful LR-decay "
                    "continuation. Same data, same fixed val set, same "
                    "real-word method. No dropout, no weight decay.",
        "continued_from": {
            "weights_file": "data/gpt_model_fresh_fullcorpus.json",
            "checkpoint": "data/gpt_fresh_fullcorpus_checkpoint.json",
            "steps": BASE_STEPS,
            "val_loss_final": fresh["val_loss_final"],
            "real_word_fraction": fresh["real_word_fraction_final"],
            "results_file": "benchmarks/gpt_fresh_fullcorpus_results.json",
        },
        "baseline_to_beat": {
            "model": "5,250-step LR-decay model (excerpt-trained)",
            "val_loss_best": 1.7238084851179665,
            "real_word_fraction": 0.835,
            "results_file": "benchmarks/gpt_results_lrdecay.json",
        },
        "corpus": "data/tiny_shakespeare_full.txt (1,115,394 chars; "
                  "old 16k val span removed, 4 rare chars removed -- "
                  "see build_texts in run_gpt_adamcarry_pilot.py)",
        "lr_schedule": {"lr0": LR0, "lr_min": LR_MIN,
                        "kind": "cosine over continuation steps"},
        "config": dict(CONFIG, steps_additional=cont_steps_done,
                       steps_total=BASE_STEPS + cont_steps_done),
        "seed": CONFIG["seed"],
        "parameters": model.num_parameters(),
        "val_curve": val_curve,
        "val_curve_continuation": cont_val_curve,
        "train_curve": train_curve,
        "val_loss_start": val_curve[0]["val_loss"],
        "val_loss_continuation_start": cont_val_curve[0]["val_loss"]
            if cont_val_curve else None,
        "val_loss_final": val_curve[-1]["val_loss"],
        "val_loss_best": min(v["val_loss"] for v in val_curve),
        "val_loss_best_continuation": min(
            v["val_loss"] for v in cont_val_curve) if cont_val_curve else None,
        "val_batches": CONFIG["val_batches"],
        "val_set": "FIXED old excerpt val split (last 10% of 160KB file), "
                   "excluded from training text",
        "train_wall_seconds_continuation": round(train_seconds_cont, 1),
        "train_wall_seconds_total": round(train_seconds_total, 1),
        "real_word_method": "fraction of alphabetic tokens in the 4 "
                            "generated samples present in the set of "
                            "lowercase words occurring >=5 times in the "
                            "full corpus",
        "real_word_fraction_start": start_frac,
        "real_word_counts_start": start_counts,
        "real_word_fraction_final": frac,
        "real_word_counts_final": [ok, n],
        "samples_start": start_samples,
        "samples": samples,
        "stop_reason": stop_reason,
        "weights_file": weights_path,
        "checkpoint_file": checkpoint_path,
        "note": ("Continuation of the fresh full-corpus model. The "
                 "5,250-step model, its checkpoint, the fresh model and "
                 "its checkpoint were never overwritten."),
    }
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"saved results to {results_path}", flush=True)
    print(f"RESULT fresh continuation: fixed-val "
          f"{val_curve[0]['val_loss']:.4f} -> {val_curve[-1]['val_loss']:.4f} "
          f"(best {results['val_loss_best']:.4f}) over "
          f"{BASE_STEPS + cont_steps_done} total steps "
          f"({train_seconds_cont:.0f}s continuation); "
          f"real-word {start_frac:.3f} -> {frac:.3f}", flush=True)
    print(f"stop reason: {stop_reason}", flush=True)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-steps", type=int, default=2000,
                    help="continuation steps (default 2000)")
    ap.add_argument("--chunk", type=int, default=25)
    ap.add_argument("--val-every", type=int, default=250)
    ap.add_argument("--checkpoint", default=os.path.join(
        REPO_ROOT, "data", "gpt_fresh_continuation_checkpoint.json"))
    ap.add_argument("--weights", default=os.path.join(
        REPO_ROOT, "data", "gpt_model_fresh_continuation.json"))
    ap.add_argument("--results", default=os.path.join(
        HERE, "gpt_fresh_continuation_results.json"))
    ap.add_argument("--smoke-test", action="store_true",
                    help="load the fresh checkpoint, reproduce its val, "
                         "run 2 steps, exit without saving")
    args = ap.parse_args()

    train_ids, val_ids, tok, info = build_texts()
    print(f"corpus: {info}", flush=True)
    word_set = build_word_set(load_corpus(FULL_CORPUS))
    print(f"real-word set: {len(word_set)} words (>=5 occurrences in "
          f"full corpus)", flush=True)

    if os.path.exists(args.checkpoint):
        (model, opt, rng, cont_steps_done, train_seconds_cont,
         train_seconds_total, val_curve, train_curve) = \
            load_continuation_checkpoint(args.checkpoint)
        print(f"RESUMED continuation from {args.checkpoint}: "
              f"{cont_steps_done} continuation steps done "
              f"(total {BASE_STEPS + cont_steps_done}), "
              f"{train_seconds_cont:.0f}s banked in this phase, "
              f"last val {val_curve[-1]['val_loss']:.4f}, adam t={opt.t}",
              flush=True)
        start_samples = None
        start_frac = None
        start_counts = None
    else:
        (model, opt, rng, fresh_steps, train_seconds_total,
         val_curve, train_curve) = load_fresh_checkpoint(FRESH_CHECKPOINT)
        assert fresh_steps == BASE_STEPS, \
            f"fresh checkpoint steps {fresh_steps} != {BASE_STEPS}"
        print(f"loaded fresh checkpoint {FRESH_CHECKPOINT}: "
              f"{fresh_steps} steps, last val "
              f"{val_curve[-1]['val_loss']:.4f}, adam t={opt.t}", flush=True)
        # Smoke test: restored weights must reproduce the fresh run's
        # final val exactly (resume fidelity).
        t0 = time.time()
        v0 = evaluate(model, val_ids, CONFIG["val_batches"],
                      CONFIG["block_size"], seed=CONFIG["seed"] + 1)
        print(f"  val at continuation step 0 (must reproduce 1.8482): "
              f"{v0:.4f} ({time.time()-t0:.0f}s)", flush=True)
        assert abs(v0 - val_curve[-1]["val_loss"]) < 1e-6, \
            f"resume val mismatch: {v0} vs {val_curve[-1]['val_loss']}"
        start_samples = gen_samples(model, tok)
        start_frac, sok, sn = real_word_fraction(
            " ".join(s["text"] for s in start_samples), word_set)
        start_counts = [sok, sn]
        print(f"  start real-word fraction: {start_frac:.3f} "
              f"({sok}/{sn})", flush=True)
        for s in start_samples:
            print(f"--- start prompt {s['prompt']!r} ---", flush=True)
            print(s["text"], flush=True)
        cont_steps_done = 0
        train_seconds_cont = 0.0
        # Record the start point in the combined curve (total step 3000).
        val_curve.append({"step": BASE_STEPS, "cont_step": 0,
                          "val_loss": v0})

    if args.smoke_test:
        # 2 training steps with the continuation LR, then exit.
        for _ in range(2):
            lr = lr_at(cont_steps_done, args.max_steps)
            batch = random_batch(train_ids, CONFIG["batch_size"],
                                 CONFIG["block_size"], rng)
            loss = model.train_step(batch, opt, clip=CONFIG["clip"], lr=lr)
            cont_steps_done += 1
            print(f"  smoke step {cont_steps_done}: train {loss:.4f} "
                  f"lr {lr:.6f} adam t={opt.t}", flush=True)
        print("SMOKE TEST PASSED: checkpoint loads, val reproduces, "
              "training steps run, Adam t advances. Nothing saved.",
              flush=True)
        return

    best_val = min(v["val_loss"] for v in val_curve)
    best_step = max(v["step"] for v in val_curve
                    if v["val_loss"] <= best_val + 1e-12)
    print(f"=== GPT fresh continuation: +{args.max_steps} steps, cosine "
          f"{LR0} -> {LR_MIN}, Adam carried (t={opt.t}), chunk={args.chunk}, "
          f"val every {args.val_every} steps, batch "
          f"{CONFIG['batch_size']}, block {CONFIG['block_size']} ===",
          flush=True)
    print(f"  starting at continuation step {cont_steps_done} "
          f"(total {BASE_STEPS + cont_steps_done}), best fixed-val so far "
          f"{best_val:.4f} at total step {best_step}", flush=True)
    print(f"  divergence guard: stop if val > {DIVERGE_VAL} at any "
          f"val check", flush=True)

    stop_reason = None
    while cont_steps_done < args.max_steps:
        chunk_steps = min(args.chunk, args.max_steps - cont_steps_done)
        t0 = time.time()
        for _ in range(chunk_steps):
            lr = lr_at(cont_steps_done, args.max_steps)
            batch = random_batch(train_ids, CONFIG["batch_size"],
                                 CONFIG["block_size"], rng)
            loss = model.train_step(batch, opt, clip=CONFIG["clip"], lr=lr)
            cont_steps_done += 1
        dt = time.time() - t0
        train_seconds_cont += dt
        train_seconds_total += dt
        total_steps = BASE_STEPS + cont_steps_done
        train_curve.append({"step": total_steps,
                            "cont_step": cont_steps_done,
                            "train_loss": loss,
                            "lr": lr_at(cont_steps_done - 1,
                                       args.max_steps)})
        did_val = False
        if (cont_steps_done % args.val_every == 0
                or cont_steps_done == args.max_steps):
            t0 = time.time()
            v = evaluate(model, val_ids, CONFIG["val_batches"],
                         CONFIG["block_size"], seed=CONFIG["seed"] + 1)
            val_curve.append({"step": total_steps,
                              "cont_step": cont_steps_done, "val_loss": v})
            did_val = True
            if v < best_val - 0.02:
                best_val = v
                best_step = total_steps
            print(f"  cont {cont_steps_done:4d}/{args.max_steps} "
                  f"(total {total_steps}): train {loss:.4f} val {v:.4f} "
                  f"(best {best_val:.4f} @ {best_step})  "
                  f"lr {lr_at(cont_steps_done, args.max_steps):.6f}  "
                  f"chunk {dt:.0f}s + val {time.time()-t0:.0f}s, "
                  f"{train_seconds_cont:.0f}s banked (phase), "
                  f"{train_seconds_total:.0f}s total", flush=True)
        else:
            print(f"  cont {cont_steps_done:4d}/{args.max_steps} "
                  f"(total {total_steps}): train {loss:.4f} "
                  f"lr {lr_at(cont_steps_done, args.max_steps):.6f}  "
                  f"chunk {dt:.0f}s, {train_seconds_cont:.0f}s banked "
                  f"(phase)", flush=True)
        save_checkpoint(args.checkpoint, model, opt, rng, cont_steps_done,
                        train_seconds_cont, train_seconds_total,
                        val_curve, train_curve)

        if did_val and v > DIVERGE_VAL:
            stop_reason = (f"divergence guard: val {v:.4f} > "
                           f"{DIVERGE_VAL} at continuation step "
                           f"{cont_steps_done} (total {total_steps})")
            print(f"STOP: {stop_reason}", flush=True)
            break
    if stop_reason is None:
        stop_reason = (f"cap reached: {args.max_steps} continuation "
                       f"steps (total {BASE_STEPS + args.max_steps})")
        print(f"STOP: {stop_reason}", flush=True)

    # On resume, start samples/frac were not stored in the checkpoint;
    # regenerate them from the stored start val only if needed -- the
    # results file records the fresh run's final numbers instead.
    if start_samples is None:
        with open(FRESH_RESULTS) as f:
            fresh = json.load(f)
        start_samples = fresh["samples"]
        start_frac = fresh["real_word_fraction_final"]
        start_counts = fresh["real_word_counts_final"]

    finalize(model, tok, val_curve, train_curve, train_seconds_cont,
             train_seconds_total, cont_steps_done, stop_reason, word_set,
             args.weights, args.results, args.checkpoint,
             start_samples, start_frac, start_counts)


if __name__ == "__main__":
    main()
