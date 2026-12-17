"""RESULTS.md tables for the LLM adaptation follow-up (runs/llm_adapt), from the training monitors.

Usage: python code/adapt_report.py [runs/llm_adapt/q06gs]

Each run starts from a v2 endpoint (base / comp / mixed / coop, seeds 0-2) and is fine-tuned 100 steps
at one lambda (to1.0, to0.7, to0.0). The monitor (llm.quick_monitor: 200 validation games, 2
presentations) is logged every 10 steps; its step-0 value equals the parent's last monitor exactly.
Means over seeds ± 95% t half-width; Δ rows are paired by seed against the base-init run at the
same step and target.
"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from llm_report import cell  # noqa: E402

INITS = ["base", "comp", "mixed", "coop"]
LABEL = {"base": "Base", "comp": "Competitive", "mixed": "Mixed", "coop": "Cooperative"}
STEPS = [0, 10, 20, 30, 50, 100]


def load(root, init, target):
    out = []
    for s in (0, 1, 2):
        f = os.path.join(root, f"{init}_to{target}", f"s{s}.json")
        if not os.path.exists(f):
            return None
        curve = json.load(open(f))["curve"]
        assert [c["step"] for c in curve] == list(range(0, 101, 10)), f
        out.append(curve)
    return out


def series(curves, key):
    return np.array([[c[key] for c in cu] for cu in curves])  # seeds x monitors


def col(step):
    return step // 10


def first_step(x, thr, below):
    """First monitor step at which x crosses thr (x <= thr if below else x >= thr); nan if never."""
    for k, v in enumerate(x):
        if (v <= thr) if below else (v >= thr):
            return 10 * k
    return np.nan


def table(root, target, key, title):
    data = {i: load(root, i, target) for i in INITS}
    if data["base"] is None:
        return
    print(f"\n**{title}**\n")
    print("| start | " + " | ".join(f"step {s}" for s in STEPS) + " | exploitability λ=0, step 0 → 100 |")
    print("|---|" + "---|" * len(STEPS) + "---|")
    base = series(data["base"], key)
    for i in INITS:
        if data[i] is None:
            continue
        x, e = series(data[i], key), series(data[i], "exploit@0.0")
        print(f"| {LABEL[i]} | " + " | ".join(cell(x[:, col(s)]) for s in STEPS)
              + f" | {cell(e[:, 0])} → {cell(e[:, -1])} |")
    print(f"\nPaired difference from the base start at the same step ({key}):\n")
    print("| start | " + " | ".join(f"step {s}" for s in STEPS) + " | exploitability λ=0 at step 100 |")
    print("|---|" + "---|" * len(STEPS) + "---|")
    eb = series(data["base"], "exploit@0.0")
    for i in INITS[1:]:
        if data[i] is None:
            continue
        x, e = series(data[i], key), series(data[i], "exploit@0.0")
        print(f"| {LABEL[i]} − Base | " + " | ".join(cell(x[:, col(s)] - base[:, col(s)], True) for s in STEPS)
              + f" | {cell(e[:, -1] - eb[:, -1], True)} |")


def timescales(root):
    """Installation (base fine-tuned at lambda=0) vs removal (comp fine-tuned at lambda=1), on one
    yardstick per seed: D = S_C@1 of the base endpoint minus S_C@1 of the competitive endpoint."""
    b0, c1 = load(root, "base", "0.0"), load(root, "comp", "1.0")
    if b0 is None or c1 is None:
        return
    inst, rem = series(b0, "S_C@1.0"), series(c1, "S_C@1.0")
    D = inst[:, 0] - rem[:, 0]
    print("\n**How fast the deficit is installed and removed** (S_C at λ=1, per seed; D = base endpoint − "
          "competitive endpoint)\n")
    print("| seed | D | installed: base → λ=0, half of D lost by step | all of D lost by step | S_C drop at step 100 "
          "| removed: competitive → λ=1, half of D regained by step | 90% regained by step |")
    print("|---|---|---|---|---|---|---|")
    fmt = lambda k: "not by 100" if np.isnan(k) else f"{k:.0f}"
    for s in range(len(D)):
        print(f"| {s} | {D[s]:.3f} | {fmt(first_step(inst[s], inst[s, 0] - D[s] / 2, True))} | "
              f"{fmt(first_step(inst[s], inst[s, 0] - D[s], True))} | {inst[s, 0] - inst[s, -1]:+.3f} | "
              f"{fmt(first_step(rem[s], rem[s, 0] + D[s] / 2, False))} | "
              f"{fmt(first_step(rem[s], rem[s, 0] + 0.9 * D[s], False))} |")


def changes(root):
    """Change over the 100 fine-tuning steps of each start, and that change minus the base start's
    change (paired by seed), for the two quantities each direction can move."""
    print("\n**Change over the 100 fine-tuning steps** (step 100 − step 0; paired column: minus the base "
          "start's change, same seed)\n")
    print("| direction | quantity | start | change | minus base start's change | seeds below / above base |")
    print("|---|---|---|---|---|---|")
    for target, key, qname in (("1.0", "exploit@0.0", "exploitability λ=0"), ("0.0", "S_C@1.0", "S_C λ=1")):
        b = series(load(root, "base", target), key)
        bd = b[:, -1] - b[:, 0]
        for i in INITS:
            x = series(load(root, i, target), key)
            d = x[:, -1] - x[:, 0]
            paired = "—" if i == "base" else cell(d - bd, True)
            sign = "—" if i == "base" else f"{int((d < bd).sum())} / {int((d > bd).sum())}"
            print(f"| toward λ={target} | {qname} | {LABEL[i]} | {cell(d, True)} | {paired} | {sign} |")
    c = series(load(root, "coop", "0.0"), "exploit@0.0")
    print(f"\nCooperative start toward λ=0, exploitability at λ=0: step 0 {cell(c[:, 0])}, step 10 {cell(c[:, 1])}, "
          f"step 100 {cell(c[:, -1])}.")


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "runs/llm_adapt/q06gs"
    n = len(glob.glob(os.path.join(root, "*_to*", "s*.json")))
    print(f"<!-- generated by code/adapt_report.py from {n} runs in {root} -->")
    table(root, "1.0", "S_C@1.0", "Fine-tuned toward λ = 1: S_C at λ = 1")
    table(root, "0.7", "S_C@0.7", "Fine-tuned toward λ = 0.7: S_C at λ = 0.7")
    table(root, "0.0", "S_C@1.0", "Fine-tuned toward λ = 0 (reverse direction): S_C at λ = 1")
    timescales(root)
    changes(root)


if __name__ == "__main__":
    main()
