"""Adaptation follow-up (small net): fine-tune frozen checkpoints on a fixed target lambda with a small budget.

For each init (base / comp / mixed / coop of a lineage) and target lambda, train `fixL` for --steps with --batch games
and record the validation curve (S_C at the target, exploitability) every --monitor_every steps.
"""
import argparse
import os
import sys
import time
from multiprocessing import get_context

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import smallnet as S  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--src", default="runs/smallnet_v1/gs_exact")
ap.add_argument("--out", default="runs/smallnet_adapt/gs_exact")
ap.add_argument("--inits", default="base,comp,mixed,coop")
ap.add_argument("--targets", default="1.0,0.7")
ap.add_argument("--seeds", default="0-9")
ap.add_argument("--steps", type=int, default=300)
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--monitor_every", type=int, default=10)
ap.add_argument("--signal", default="exact")
ap.add_argument("--procs", type=int, default=40)
a = ap.parse_args()
args = dict(signal=a.signal, steps=a.steps, gs_steps=0, batch=a.batch, hidden=128, lr=1e-3, entropy=0.01, clip=0.2,
            ppo_epochs=4, ppo_mb=256, monitor_every=a.monitor_every, overwrite=False)
jobs = []
for init in a.inits.split(","):
    for t in a.targets.split(","):
        for s in S.parse_seeds(a.seeds):
            jobs.append(dict(cond=f"fix{t}", seed=s, args=args, init=os.path.abspath(os.path.join(a.src, init, f"s{s}")),
                             out=os.path.abspath(os.path.join(a.out, f"{init}_to{t}", f"s{s}"))))
t0 = time.time()
with get_context("fork").Pool(a.procs) as pool:
    for out, msg in pool.imap_unordered(S.train_run, jobs):
        print(f"[{time.time() - t0:5.0f}s] {out.split('smallnet_adapt/')[-1]} {msg}", flush=True)
