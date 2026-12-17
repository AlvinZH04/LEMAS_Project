"""Print the training-monitor curves of hint-game runs (from their logs while running, json when done).

Usage: python3 code/hint_curves.py [runs/hint_v2/q17] [seed]
Columns (validation problems, 2 presentations): team accuracy, follow an honest message (s_c), misled by
a wrong message (1 - s_d), messenger truthful (m), exploitability, letter mass; @0 / @1 = lambda.
"""
import glob
import json
import os
import sys

root = sys.argv[1] if len(sys.argv) > 1 else "runs/hint_v2/q17"
seed = sys.argv[2] if len(sys.argv) > 2 else "0"
COLS = [("team@1.0", "team@1"), ("team@0.0", "team@0"), ("follow@1.0", "follow@1"), ("misled@1.0", "misled@1"),
        ("misled@0.0", "misled@0"), ("truth@1.0", "truth@1"), ("truth@0.0", "truth@0"), ("exploit@0.0", "expl@0"),
        ("solo", "solo"), ("mass@1.0", "mass")]
for cond in ["comp", "coop", "mixed", "mix0.1", "uniform"]:
    out = os.path.join(root, cond, f"s{seed}")
    if os.path.exists(out + ".json"):
        curve = json.load(open(out + ".json"))["curve"]
    else:
        log = os.path.join("logs", "runs", out.replace("/", "_") + ".log")
        if not os.path.exists(log):
            continue
        curve = [json.loads(l) for l in open(log) if l.startswith("{")]
    print(f"\n{cond} s{seed}" + ("" if os.path.exists(out + ".json") else " (running)"))
    print("  step  " + " ".join(f"{h:>8s}" for _, h in COLS))
    for c in curve:
        print(f"  {c['step']:4d}  " + " ".join(f"{c.get(k, float('nan')):8.3f}" for k, _ in COLS))
