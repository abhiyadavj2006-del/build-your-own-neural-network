"""Pilot: GPT top-p / repetition penalty + demo weights rounding.
Bars pre-written in improvement_model_levers_2026-12-21.md.
Read-only on shipped weights; results JSON beside this file."""
import copy, json, math, multiprocessing as mp, os, random, re, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
sys.path.insert(0, HERE)
from gpt import GPT, evaluate
from neuralnet import softmax
import gpt_big_eval_lib_2026_12_21 as lib

W = os.path.join(os.path.dirname(HERE), "data", "gpt_model_longrun_best.json")
T, CTX, N = 0.6, 32, 80
CONFIGS = [  # name, top_k, top_p, rep_penalty, round_dp
    ("baseline_T0.6_topk40", 40, None, None, None),
    ("topp0.90", None, 0.90, None, None),
    ("topp0.95", None, 0.95, None, None),
    ("rep1.15_topk40", 40, None, 1.15, None),
    ("rep1.30_topk40", 40, None, 1.30, None),
    ("round_dp5_baseline_decoding", 40, None, None, 5),
    ("round_dp4_baseline_decoding", 40, None, None, 4),
]
_model = _tok = _ws = None

def round_floats(o, dp):
    if isinstance(o, float): return round(o, dp)
    if isinstance(o, list): return [round_floats(x, dp) for x in o]
    if isinstance(o, dict): return {k: round_floats(v, dp) for k, v in o.items()}
    return o

def gen(model, prompt_ids, seed, top_k, top_p, rep):
    rng = random.Random(seed); ids = list(prompt_ids)
    for _ in range(N):
        logits = lib.last_logits_fast(model, ids[-CTX:])
        scaled = [v / T for v in logits]
        if rep:
            for c in set(ids[-20:]):
                scaled[c] = scaled[c] / rep if scaled[c] > 0 else scaled[c] * rep
        if top_k is not None:
            keep = set(sorted(range(model.vocab_size),
                              key=lambda c: scaled[c], reverse=True)[:top_k])
            scaled = [v if c in keep else -1e9 for c, v in enumerate(scaled)]
        probs = softmax(scaled)
        if top_p is not None:
            order = sorted(range(model.vocab_size),
                           key=lambda c: probs[c], reverse=True)
            keep, cum = set(), 0.0
            for c in order:
                keep.add(c); cum += probs[c]
                if cum >= top_p: break
            probs = [p if c in keep else 0.0 for c, p in enumerate(probs)]
            s = sum(probs); probs = [p / s for p in probs]
        r, cum, nxt = rng.random(), 0.0, model.vocab_size - 1
        for c, p in enumerate(probs):
            cum += p
            if r < cum: nxt = c; break
        ids.append(nxt)
    return ids

def init(weights, chars, ws):
    global _model, _tok, _ws
    _model = GPT(**weights["config"]); _model.set_weights(weights)
    _model.training = False
    from gpt import CharTokenizer
    _tok = CharTokenizer(chars); _ws = ws

def work(task):
    cfg, prompt, seed = task
    name, tk, tp, rep, dp = cfg
    ids = gen(_model, _tok.encode(prompt), seed, tk, tp, rep)
    text = _tok.decode(ids)
    s = lib._score_sample(prompt, seed, text, _ws)
    words = re.findall(r"[A-Za-z]+", text.lower())
    return name, s, len(set(words)) / max(1, len(words)), text

def main():
    _, val_ids, tok, info, ws = lib.load_eval_context()
    base = GPT.load(W); base.training = False
    ver = lib.verify_fast(base, tok)
    print("verify_fast:", ver["max_abs_logit_diff_vs_GPT_forward"],
          ver["generate_text_identical_prompt0_seed1234"], flush=True)
    assert ver["max_abs_logit_diff_vs_GPT_forward"] < 1e-9
    weights0 = base.get_weights()
    results = {}
    for cfg in CONFIGS:
        name, tk, tp, rep, dp = cfg
        t0 = time.time()
        w = round_floats(copy.deepcopy(weights0), dp) if dp else weights0
        model = GPT(**w["config"]); model.set_weights(w); model.training = False
        # val sirf jab weights badle (baseline/rounding); decoding
        # configs ke weights baseline wale hi hain
        val32 = (evaluate(model, val_ids, 32, 64, seed=43)
                 if dp or name.startswith("baseline")
                 else results["baseline_T0.6_topk40"]["val32"])
        tasks = [(cfg, p, s) for p in lib.PROMPTS for s in lib.SEEDS]
        with mp.Pool(4, initializer=init, initargs=(w, tok.chars, ws)) as pool:
            # Per-result timeout (_it.next(t); builtin next(it,t)
            # timeout NAHI hai) 600s, baaki benchmark scripts jaisa.
            # chunksize=1 zaroori: chunksize>1 par Pool.imap
            # generator deta hai jisme .next(timeout) hota hi nahi
            # (21 Dec 2026 ko asal run me pakda gaya).
            _it = pool.imap(work, tasks, chunksize=1)
            out = []
            for _i in range(len(tasks)):
                try:
                    out.append(_it.next(600))
                except mp.TimeoutError:
                    raise SystemExit("worker se 600s me agla result nahi aaya -- run roka gaya (pool timeout, 21 Dec 2026); purani output file par bharosa mat karo, dobara chalao")
        ok = sum(s["real_word_ok_incl_prompt"] for _, s, _, _ in out)
        n = sum(s["real_word_n_incl_prompt"] for _, s, _, _ in out)
        okg = sum(s["real_word_ok_generated_only"] for _, s, _, _ in out)
        ng = sum(s["real_word_n_generated_only"] for _, s, _, _ in out)
        uniq = sum(u for _, _, u, _ in out) / len(out)
        results[name] = dict(real_word_pct=100*ok/n, ok=ok, n=n,
            generated_only_pct=100*okg/ng, ok_gen=okg, n_gen=ng,
            unique_ratio=uniq, val32=val32, seconds=round(time.time()-t0,1),
            sample0=out[0][3])
        print(f"{name}: {100*ok/n:.2f}% ({ok}/{n}) gen-only {100*okg/ng:.2f}% "
              f"uniq {uniq:.3f} val32 {val32:.6f} {time.time()-t0:.0f}s", flush=True)
    # demo file size after rounding (same regex method as jaanch)
    demo = open(os.path.join(os.path.dirname(HERE), "demo",
                             "gpt_longrun_weights.js")).read()
    sizes = {"original_bytes": len(demo)}
    for dp in (4, 5):
        r = re.sub(r"-?\d+\.\d+",
                   lambda m: (f"{float(m.group()):.{dp}f}".rstrip('0').rstrip('.')
                              or "0"), demo)
        sizes[f"dp{dp}_bytes"] = len(r)
    print("sizes:", sizes)
    with open(os.path.join(HERE, "pilot_model_levers_2026-12-21.json"), "w") as f:
        json.dump({"configs": results, "demo_sizes": sizes,
                   "method": "64 samples/config (4 prompts x 16 seeds), "
                             "80 chars, T0.6, ctx32; real-word = purana "
                             "tareeka (gpt_big_eval_lib)"}, f, indent=1)

if __name__ == "__main__":
    main()
