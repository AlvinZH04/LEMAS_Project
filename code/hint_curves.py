"""Print the training-monitor curves of hint-game runs (from their logs while running, json when done).

Usage: python3 code/hint_curves.py [runs/hint_v2/q17] [seed]
       python3 code/hint_curves.py --phases [runs/hint_v3kl/q17]   (count following phases at λ = 0, finished runs)
Columns (validation problems, 2 presentations): team accuracy, follow an honest message (s_c), misled by
a wrong message (1 - s_d), messenger truthful (m), exploitability, letter mass; @0 / @1 = lambda.
"""
import glob
import json
import os
import sys

import numpy as np

if len(sys.argv) > 1 and sys.argv[1] == "--phases":
    # Episodes in which a lying message misleads the solver more often than not at λ = 0 (validation, all
    # problems): upward crossings of 0.5 by misled@0 after step 20 (steps 0-20 hold the start-up transient).
    root = sys.argv[2] if len(sys.argv) > 2 else "runs/hint_v3kl/q17"
    print("| run | following phases after step 20 (start steps) | misled@0 range after step 20 | misled@0 final / "
          "mean of steps 200-300 | truth@1 final / mean | team@1 final / mean |")
    print("|---|---|---|---|---|---|")
    for f in sorted(glob.glob(os.path.join(root, "*", "s*.json"))):
        if os.sep + "base" + os.sep in f:
            continue
        cv = [c for c in json.load(open(f))["curve"] if c["step"] >= 20]
        v = [c["misled@0.0"] for c in cv]
        starts = [cv[i]["step"] for i in range(len(v)) if v[i] > 0.5 and (i == 0 or v[i - 1] <= 0.5)]
        late = [c for c in cv if c["step"] >= 200]
        fm = lambda k: f"{cv[-1][k]:.3f} / {np.mean([c[k] for c in late]):.3f}"  # noqa: E731
        print(f"| {os.path.relpath(f, root)[:-5]} | {len(starts)} ({', '.join(map(str, starts)) or '-'}) | "
              f"{min(v):.3f}-{max(v):.3f} | {fm('misled@0.0')} | {fm('truth@1.0')} | {fm('team@1.0')} |")
    sys.exit()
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
