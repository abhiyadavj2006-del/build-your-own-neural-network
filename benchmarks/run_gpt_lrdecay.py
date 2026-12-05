"""run_gpt_lrdecay.py -- LR-decay continuation of the long GPT run.

Continues the 3,250-step model (data/gpt_model_long.json, val 1.9131,
best 1.8903 @ step 2750) with a COSINE learning-rate decay from
0.004 down to 0.0001 over T_DECAY additional steps. The long run
plateaued at a constant lr 0.004 (val bouncing 1.89-1.97 over its
last 500 steps); decaying the LR is the cheap, principled next lever
-- it lets Adam settle into the basin instead of bouncing around it.

The LR is a pure function of steps done in THIS continuation, so a
resume reproduces the schedule exactly:

    lr(s) = LR_MIN + 0.5 * (LR0 - LR_MIN) * (1 + cos(pi * min(s, T)/T))

Training proceeds in chunks (default 50 steps). After every chunk the
val loss is evaluated and a FULL checkpoint is written (atomic tmp +
rename) to data/gpt_lrdecay_checkpoint.json:

    model weights + Adam moments (t, m, v) + the batch rng state
    + step counters + val/train histories (with per-chunk lr)
    + accumulated train seconds + the LR schedule

A VM restart therefore loses at most the chunk in progress. Relaunch
with the same command to resume; the resumed trajectory continues the
same Adam/rng state and the same LR schedule.

Start state: if data/gpt_lrdecay_checkpoint.json exists, resume from
it; otherwise start from data/gpt_long_checkpoint.json (the long
run's own checkpoint, which carries Adam state -- no fresh-Adam
transient this time) and verify the starting val reproduces 1.9131.

Plateau rule (same as the long run): an improvement only counts if
val < best_val - 0.02 (the 8-batch val estimate is noisy). Stop when
no such improvement has happened for --plateau-window steps (default
500). Hard cap: --max-additional-steps (default T_DECAY = 2000).

Probe workflow: first run with --max-additional-steps 300
--no-finalize (about 35 min at the measured ~7 s/step), compare the
probe val curve against the long run's plateau, then relaunch with
the full cap to continue the SAME schedule to plateau.

Outputs (NEW files only; shipped files are never overwritten):
    data/gpt_lrdecay_checkpoint.json  -- resumable checkpoint
    data/gpt_model_lrdecay.json       -- final weights
    benchmarks/gpt_results_lrdecay.json -- full results + val curve
    benchmarks/gpt_lrdecay.log        -- this script's stdout (redirect)

Usage:
    nohup python3 benchmarks/run_gpt_lrdecay.py --max-additional-steps 300 --no-finalize > benchmarks/gpt_lrdecay_probe.log 2>&1 &
    nohup python3 benchmarks/run_gpt_lrdecay.py > benchmarks/gpt_lrdecay.log 2>&1 &
    # after a restart, relaunch the same command to resume
    python3 benchmarks/run_gpt_lrdecay.py --finalize-only  # write final
        # model + results from the checkpoint without training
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
import run_gpt_long as _long  # noqa: E402  (checkpoint helpers + CONFIG)

CONFIG = dict(_long.CONFIG)  # same model + training hyperparams
LR0 = 0.004        # starting LR (== long run's constant LR)
LR_MIN = 0.0001    # LR floor at the end of the decay horizon
T_DECAY = 2000     # additional steps over which the cosine decays
START_TOTAL_STEPS = 3250  # steps already banked in gpt_model_long.json
LONG_CHECKPOINT = os.path.join(REPO_ROOT, "data",
                               "gpt_long_checkpoint.json")
CHECKPOINT_FORMAT = "gpt-lrdecay-checkpoint-v1"

PROMPTS = _long.PROMPTS  # same prompts/seeds: samples directly comparable


def lr_at(steps_done):
    """Cosine LR decay over this continuation.

    ``steps_done`` counts completed steps in this continuation
    (0 at the start, from the 3,250-step model). Decays from LR0 to
    LR_MIN over T_DECAY steps, then holds at LR_MIN.
    """
    s = min(max(steps_done, 0), T_DECAY)
    return LR_MIN + 0.5 * (LR0 - LR_MIN) * (1.0 + math.cos(math.pi * s / T_DECAY))


SCHEDULE = {"lr0": LR0, "lr_min": LR_MIN, "t_decay": T_DECAY,
            "kind": "cosine"}


# ---------------------------------------------------------------------------
# Checkpointing: full training state (own format; start may come from
# the long run's checkpoint, loaded via run_gpt_long.load_checkpoint)
# ---------------------------------------------------------------------------

def save_checkpoint(path, model, opt, rng, steps_done, train_seconds,
                    val_curve, train_curve):
    rng_state = rng.getstate()
    data = {
        "format": CHECKPOINT_FORMAT,
        "config": dict(CONFIG),
        "schedule": dict(SCHEDULE),
        "start_total_steps": START_TOTAL_STEPS,
        "steps_done": steps_done,  # additional steps beyond the 3250-step run
        "total_steps": START_TOTAL_STEPS + steps_done,
        "train_seconds": train_seconds,
        "val_curve": val_curve,
        "train_curve": train_curve,
        "weights": model.get_weights(),
        "adam": _long._adam_snapshot(opt, model.parameters()),
        # random.Random state: (version, internal tuple, gauss_next)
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
    assert data["schedule"] == SCHEDULE, "checkpoint schedule mismatch"
    model = GPT(**data["weights"]["config"])
    model.set_weights(data["weights"])
    opt = Adam(lr=CONFIG["lr"])
    _long._adam_restore(opt, model.parameters(), data["adam"])
    rng_state = data["rng_state"]
    rng = random.Random()
    rng.setstate((rng_state[0], tuple(rng_state[1]), rng_state[2]))
    return (model, opt, rng, data["steps_done"], data["train_seconds"],
            data["val_curve"], data["train_curve"])


# ---------------------------------------------------------------------------
# Finalisation: weights + samples + results JSON from a trained model
# ---------------------------------------------------------------------------

def finalize(model, tok, val_curve, train_curve, train_seconds,
             steps_done, stop_reason):
    weights_path = os.path.join(REPO_ROOT, "data", "gpt_model_lrdecay.json")
    model.save(weights_path)
    print(f"saved weights to {weights_path}", flush=True)

    samples = []
    print("generated samples (temperature=0.8, top_k=40):", flush=True)
    for prompt in PROMPTS:
        ids = model.generate(tok.encode(prompt), 80, temperature=0.8,
                             top_k=40, seed=1234, context=32)
        sample = tok.decode(ids)
        samples.append({"prompt": prompt, "text": sample,
                        "temperature": 0.8, "top_k": 40})
        print(f"--- prompt {prompt!r} ---", flush=True)
        print(sample, flush=True)
        print("---", flush=True)

    long_results = {}
    long_path = os.path.join(HERE, "gpt_results_long.json")
    if os.path.exists(long_path):
        with open(long_path) as f:
            long_results = json.load(f)

    results = {
        "model": "char GPT (2-layer transformer, from scratch, pure Python)",
        "corpus": "data/tiny_shakespeare.txt (Tiny Shakespeare excerpt, "
                  "public domain, via "
                  "https://raw.githubusercontent.com/karpathy/char-rnn/"
                  "master/data/tinyshakespeare/input.txt)",
        "continued_from": {
            "weights_file": "data/gpt_model_long.json",
            "checkpoint_file": "data/gpt_long_checkpoint.json",
            "steps": START_TOTAL_STEPS,
            "val_loss": long_results.get("val_loss_final"),
            "val_loss_best": long_results.get("val_loss_best"),
            "results_file": "benchmarks/gpt_results_long.json",
        },
        "lr_schedule": dict(SCHEDULE,
                            note="cosine decay from lr0 to lr_min over "
                                 "t_decay additional steps, then hold at "
                                 "lr_min; lr is a pure function of steps "
                                 "done in this continuation, so resumes "
                                 "reproduce the schedule exactly"),
        "config": dict(CONFIG, steps_total=START_TOTAL_STEPS + steps_done,
                       steps_additional=steps_done),
        "seed": CONFIG["seed"],
        "parameters": model.num_parameters(),
        "val_curve": val_curve,
        "train_curve": train_curve,
        "val_loss_start": val_curve[0]["val_loss"],
        "val_loss_final": val_curve[-1]["val_loss"],
        "val_loss_best": min(v["val_loss"] for v in val_curve),
        "val_batches": CONFIG["val_batches"],
        "train_wall_seconds": round(train_seconds, 1),
        "stop_reason": stop_reason,
        "samples": samples,
        "weights_file": "data/gpt_model_lrdecay.json",
        "checkpoint_file": "data/gpt_lrdecay_checkpoint.json",
        "note": ("LR-decay continuation of the 3,250-step run with the "
                 "long run's Adam state carried over (no fresh-Adam "
                 "transient). Val loss uses the same 8 batches (seed 43) "
                 "as the 300-step and long runs, so the curve is directly "
                 "comparable to 1.9131 (long final) / 1.8903 (long best)."),
    }
    results_path = os.path.join(HERE, "gpt_results_lrdecay.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"saved results to {results_path}", flush=True)
    print(f"RESULT lr-decay run: val {val_curve[0]['val_loss']:.4f} -> "
          f"{val_curve[-1]['val_loss']:.4f} "
          f"(best {results['val_loss_best']:.4f}) over "
          f"{steps_done} additional steps ({train_seconds:.0f}s)",
          flush=True)
    print(f"stop reason: {stop_reason}", flush=True)
    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk", type=int, default=50)
    ap.add_argument("--max-additional-steps", type=int, default=T_DECAY)
    ap.add_argument("--plateau-window", type=int, default=500)
    ap.add_argument("--plateau-eps", type=float, default=0.02)
    ap.add_argument("--checkpoint", default=os.path.join(
        REPO_ROOT, "data", "gpt_lrdecay_checkpoint.json"))
    ap.add_argument("--long-checkpoint", default=LONG_CHECKPOINT)
    ap.add_argument("--no-finalize", action="store_true",
                    help="stop after the cap without writing the final "
                         "model + results (probe runs)")
    ap.add_argument("--finalize-only", action="store_true",
                    help="write final model + results from the checkpoint "
                         "without training")
    args = ap.parse_args()

    text = load_corpus(os.path.join(REPO_ROOT, "data", "tiny_shakespeare.txt"))
    tok = CharTokenizer.from_text(text)
    data = tok.encode(text)
    split = int(0.9 * len(data))
    train_ids, val_ids = data[:split], data[split:]

    if os.path.exists(args.checkpoint):
        (model, opt, rng, steps_done, train_seconds,
         val_curve, train_curve) = load_checkpoint(args.checkpoint)
        print(f"RESUMED from {args.checkpoint}: {steps_done} additional "
              f"steps already done (total {START_TOTAL_STEPS + steps_done}), "
              f"{train_seconds:.0f}s banked, last val "
              f"{val_curve[-1]['val_loss']:.4f}, "
              f"lr now {lr_at(steps_done):.6f}", flush=True)
    else:
        (model, opt, rng, long_done, long_seconds,
         _long_val, _long_train) = _long.load_checkpoint(args.long_checkpoint)
        print(f"loaded long checkpoint {args.long_checkpoint}: "
              f"{long_done} additional steps beyond the 300-step run "
              f"(total {START_TOTAL_STEPS}), Adam t={opt.t}, "
              f"{long_seconds:.0f}s banked", flush=True)
        print("NOTE: Adam state carried over from the long run "
              "(no fresh-Adam transient).", flush=True)
        steps_done = 0
        train_seconds = 0.0
        val_curve = []
        train_curve = []
        t0 = time.time()
        v0 = evaluate(model, val_ids, CONFIG["val_batches"],
                      CONFIG["block_size"], seed=CONFIG["seed"] + 1)
        print(f"  val before training (must reproduce 1.9131): {v0:.4f} "
              f"({time.time()-t0:.0f}s)", flush=True)
        val_curve.append({"step": START_TOTAL_STEPS, "val_loss": v0})

    if args.finalize_only:
        print("finalize-only: writing model + results from checkpoint",
              flush=True)
        finalize(model, tok, val_curve, train_curve, train_seconds,
                 steps_done, stop_reason="finalize-only from checkpoint")
        return

    best_val = min(v["val_loss"] for v in val_curve)
    best_step = max(v["step"] for v in val_curve
                    if v["val_loss"] <= best_val + 1e-12)
    print(f"=== LR-decay GPT run: cosine {LR0} -> {LR_MIN} over "
          f"{T_DECAY} steps, chunk={args.chunk} steps, plateau: no "
          f">={args.plateau_eps} val improvement for "
          f"{args.plateau_window} steps, cap "
          f"{args.max_additional_steps} additional steps ===", flush=True)
    print(f"  starting at total step {START_TOTAL_STEPS + steps_done}, "
          f"best val so far {best_val:.4f} at step {best_step}", flush=True)

    stop_reason = None
    while steps_done < args.max_additional_steps:
        chunk_steps = min(args.chunk,
                          args.max_additional_steps - steps_done)
        t0 = time.time()
        for _ in range(chunk_steps):
            lr = lr_at(steps_done)
            batch = random_batch(train_ids, CONFIG["batch_size"],
                                 CONFIG["block_size"], rng)
            loss = model.train_step(batch, opt, clip=CONFIG["clip"], lr=lr)
            steps_done += 1
        dt = time.time() - t0
        train_seconds += dt
        total = START_TOTAL_STEPS + steps_done
        train_curve.append({"step": total, "train_loss": loss,
                            "lr": lr_at(steps_done - 1)})
        t0 = time.time()
        v = evaluate(model, val_ids, CONFIG["val_batches"],
                     CONFIG["block_size"], seed=CONFIG["seed"] + 1)
        val_curve.append({"step": total, "val_loss": v})
        if v < best_val - args.plateau_eps:
            best_val = v
            best_step = total
        print(f"  total step {total:4d} (+{steps_done:4d}): train {loss:.4f} "
              f"val {v:.4f} (best {best_val:.4f} @ {best_step})  "
              f"lr {lr_at(steps_done):.6f}  "
              f"chunk {dt:.0f}s + val {time.time()-t0:.0f}s, "
              f"{train_seconds:.0f}s banked", flush=True)
        save_checkpoint(args.checkpoint, model, opt, rng, steps_done,
                        train_seconds, val_curve, train_curve)
        print(f"  checkpoint saved -> {args.checkpoint}", flush=True)
        if (steps_done >= args.plateau_window
                and total - best_step >= args.plateau_window):
            stop_reason = (f"plateau: no >={args.plateau_eps} val "
                           f"improvement for {args.plateau_window} steps "
                           f"(best {best_val:.4f} at step {best_step})")
            print(f"STOP: {stop_reason}", flush=True)
            break
    if stop_reason is None:
        stop_reason = (f"cap reached: {args.max_additional_steps} "
                       f"additional steps")
        print(f"STOP: {stop_reason}", flush=True)

    if args.no_finalize:
        print("no-finalize: checkpoint saved, final model + results "
              "NOT written (probe run)", flush=True)
        return

    finalize(model, tok, val_curve, train_curve, train_seconds,
             steps_done, stop_reason)


if __name__ == "__main__":
    main()
