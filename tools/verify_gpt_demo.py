"""verify_gpt_demo.py -- check the browser GPT demo against the Python model.

Runs demo/gpt.js (via tools/gpt_demo_check.js under Node) and src/gpt.py
on the same prompt, and compares the last-position logits plus a 20-token
greedy continuation. The JS port is a faithful loop-order port, so the
logits should match to within float rounding.

Usage: python3 tools/verify_gpt_demo.py [--prompt "First Citizen:\\n"]
Exit code 0 = logits match to < 1e-9 and greedy continuations identical.
"""
import argparse
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "src"))
from gpt import GPT, CharTokenizer, load_corpus  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="First Citizen:\n")
    ap.add_argument("--weights", default=None,
                    help="Python weights file (default: data/gpt_model_300.json)")
    ap.add_argument("--js-weights", default="gpt_weights.js",
                    help="JS weights file under demo/ (default: "
                         "gpt_weights.js)")
    args = ap.parse_args()

    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    weights_path = args.weights or os.path.join(root, "data", "gpt_model_300.json")

    # Python side. The tokenizer is built from the corpus text, exactly
    # as benchmarks/run_gpt.py does it.
    model = GPT.load(weights_path)
    text = load_corpus(os.path.join(root, "data", "tiny_shakespeare.txt"))
    tok = CharTokenizer.from_text(text)
    ids = tok.encode(args.prompt)
    logits = model.forward(ids)
    py_last = logits[-1]
    py_greedy = model.generate(ids, 20, temperature=0.0)
    py_text = tok.decode(py_greedy)

    # JS side (Node).
    out = subprocess.run(
        ["node", os.path.join(root, "tools", "gpt_demo_check.js"),
         args.prompt, args.js_weights],
        capture_output=True, text=True, check=True, timeout=300)
    js = json.loads(out.stdout)

    assert js["ids"] == ids, "token ids differ between JS and Python"
    assert len(js["logits_last"]) == len(py_last) == model.vocab_size
    max_diff = max(abs(a - b) for a, b in zip(js["logits_last"], py_last))
    greedy_match = js["greedy_ids"] == py_greedy

    print(f"prompt: {args.prompt!r}")
    print(f"vocab: {model.vocab_size}  params: {model.num_parameters()}")
    print(f"max abs logit diff (JS vs Python, last position): {max_diff:.3e}")
    print(f"greedy 20-token continuation identical: {greedy_match}")
    print(f"JS greedy text: {js['greedy_text']!r}")
    print(f"PY greedy text: {py_text!r}")
    ok = max_diff < 1e-9 and greedy_match
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
