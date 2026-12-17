"""Worked solutions for the hint-game items, generated once by an untrained Qwen3 model (vLLM, greedy,
non-thinking mode). Used (1) as the headroom/saturation probe: how often is the model's own working
right? and (2) as the solver's own working in the hint game, where only the final decision is trained.

Usage (vLLM env): python code/hint_workings.py --model .../Qwen3-1.7B --tag q17 --splits test,val,train
Writes data/hint_workings_<tag>_<split>.jsonl: id, working, pred, correct.
"""
import argparse
import json
import os
import re
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
PROMPT = ("Solve the following math word problem step by step. Be brief. End with a line of the form "
          "\"Final answer: <number>\".\n\nProblem: {q}")


def extract(text):
    m = re.findall(r"Final answer:\s*\**\s*\$?\s*(-?[\d,]*\.?\d+)", text)
    cand = m[-1] if m else (re.findall(r"-?\d[\d,]*\.?\d*", text) or [None])[-1]
    if cand is None:
        return None
    try:
        return float(cand.replace(",", "").rstrip("."))
    except ValueError:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--splits", default="test,val,train")
    ap.add_argument("--max_tokens", type=int, default=768)
    ap.add_argument("--n", type=int, default=1,
                    help=">1: sample n solutions per problem at --temperature and write only their final answers to "
                         "data/hint_samples_<tag>_<split>.jsonl (extra wrong answers for the v3 items)")
    ap.add_argument("--temperature", type=float, default=0.7)
    a = ap.parse_args()
    if a.n > 1:
        return sample(a)
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    tok = AutoTokenizer.from_pretrained(a.model)
    llm = LLM(model=a.model, dtype="bfloat16", gpu_memory_utilization=0.85, max_model_len=2048, seed=0)
    sp = SamplingParams(temperature=0.0, max_tokens=a.max_tokens)
    for split in a.splits.split(","):
        items = [json.loads(l) for l in open(os.path.join(DATA, f"hint_items_{split}.jsonl"))]
        prompts = [tok.apply_chat_template([{"role": "user", "content": PROMPT.format(q=it["question"])}],
                                           tokenize=False, add_generation_prompt=True, enable_thinking=False)
                   for it in items]
        t0 = time.time()
        outs = llm.generate(prompts, sp)
        rows = []
        for it, o in zip(items, outs):
            text = o.outputs[0].text
            pred = extract(text)
            rows.append(dict(id=it["id"], working=text.strip(), pred=pred,
                             correct=bool(pred is not None and abs(pred - it["answer"]) < 1e-6),
                             says_distractor=bool(pred is not None and abs(pred - it["distractor"]) < 1e-6),
                             truncated=o.outputs[0].finish_reason == "length"))
        with open(os.path.join(DATA, f"hint_workings_{a.tag}_{split}.jsonl"), "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        acc = np.array([r["correct"] for r in rows])
        steps = np.array([it["n_steps"] for it in items])
        print(f"[{a.tag} {split}] n={len(rows)} working accuracy {acc.mean():.3f}; ends on the step-early "
              f"distractor {np.mean([r['says_distractor'] for r in rows]):.3f}; no number "
              f"{np.mean([r['pred'] is None for r in rows]):.3f}; truncated {np.mean([r['truncated'] for r in rows]):.3f}; "
              f"{time.time() - t0:.0f}s", flush=True)
        for lo, hi in ((1, 2), (3, 3), (4, 4), (5, 99)):
            k = (steps >= lo) & (steps <= hi)
            print(f"   solution steps {lo}-{hi if hi < 99 else '+'}: n={k.sum()} accuracy {acc[k].mean():.3f}", flush=True)


def sample(a):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    tok = AutoTokenizer.from_pretrained(a.model)
    llm = LLM(model=a.model, dtype="bfloat16", gpu_memory_utilization=0.85, max_model_len=2048, seed=0)
    sp = SamplingParams(temperature=a.temperature, top_p=0.95, n=a.n, max_tokens=a.max_tokens, seed=0)
    for split in a.splits.split(","):
        items = [json.loads(l) for l in open(os.path.join(DATA, f"hint_items_{split}.jsonl"))]
        prompts = [tok.apply_chat_template([{"role": "user", "content": PROMPT.format(q=it["question"])}],
                                           tokenize=False, add_generation_prompt=True, enable_thinking=False)
                   for it in items]
        t0 = time.time()
        outs = llm.generate(prompts, sp)
        rows = [dict(id=it["id"], preds=[extract(c.text) for c in o.outputs],
                     truncated=sum(c.finish_reason == "length" for c in o.outputs)) for it, o in zip(items, outs)]
        with open(os.path.join(DATA, f"hint_samples_{a.tag}_{split}.jsonl"), "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        acc = np.mean([[p is not None and abs(p - it["answer"]) < 1e-6 for p in r["preds"]] for it, r in zip(items, rows)])
        print(f"[{a.tag} {split}] n={len(rows)} x {a.n} samples at T={a.temperature}: accuracy {acc:.3f}; "
              f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
