"""Small policy-network self-play on the lambda family (CPU).

One shared network plays both seats from its own perspective (rows = my actions):
input = [own payoff table (4), other player's table (4)] -> 2 logits over my actions.
Training randomizes row/column order; evaluation averages the 4 orders exactly.

Signals
  exact : ascend each player's exact expected payoff, partner probabilities held fixed
          (zero-variance policy gradient over the two actions) + entropy bonus.
  ppo   : sample one joint action per game, reward = own payoff, advantage = r - V(view, seat),
          clipped PPO surrogate (4 epochs) + value loss + entropy bonus.

Conditions (lambda sampling): comp (0), coop (1), mixed (half 0 / half 1), uniform (U[0,1]),
  gs (general-sum pretraining: U1, U2 independent), mixF (fraction F cooperative, rest competitive),
  fixL (fixed lambda L, used for adaptation).

Usage example
  python smallnet.py --out runs/smallnet/v1 --init random --conditions comp,coop,mixed,uniform \
      --seeds 0-14 --signal exact --steps 3000 --procs 32
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import zlib
from multiprocessing import get_context

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import games as G  # noqa: E402

SWAPS = [(0, 0), (0, 1), (1, 0), (1, 1)]


def parse_seeds(s):
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


# ----------------------------------------------------------------------------- torch pieces
def build(torch, hidden, value=False):
    nn = torch.nn
    inp = 9 if value else 8
    return nn.Sequential(nn.Linear(inp, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                         nn.Linear(hidden, 1 if value else 2))


def sample_lams(cond, B, rng):
    if cond == "comp":
        return np.zeros(B)
    if cond == "coop":
        return np.ones(B)
    if cond == "mixed":
        return (np.arange(B) % 2).astype(float)
    if cond == "uniform":
        return rng.uniform(0, 1, B)
    if cond.startswith("mix"):
        f = float(cond[3:])
        return (rng.uniform(size=B) < f).astype(float)
    if cond.startswith("fix"):
        return np.full(B, float(cond[3:]))
    raise ValueError(cond)


def sample_games(cond, B, rng):
    if cond == "gs":
        U1 = rng.uniform(-1, 1, (B, 2, 2))
        U2 = rng.uniform(-1, 1, (B, 2, 2))
        return U1, U2
    A = rng.uniform(-1, 1, (B, 2, 2))
    C = rng.uniform(-1, 1, (B, 2, 2))
    return G.payoffs(A, C, sample_lams(cond, B, rng))


def present(torch, own, oth, r, c):
    """Apply row swap r and column swap c (per-sample 0/1 tensors) and flatten to features."""
    def sw(x):
        x = torch.where(r[:, None, None].bool(), x.flip(1), x)
        x = torch.where(c[:, None, None].bool(), x.flip(2), x)
        return x
    return torch.cat([sw(own).reshape(-1, 4), sw(oth).reshape(-1, 4)], 1)


def probs0(torch, net, own, oth, r, c):
    """P(my original action 0) and the per-sample full prob vector in original order."""
    logits = net(present(torch, own, oth, r, c))
    pr = torch.softmax(logits, -1)
    pr = torch.where(r[:, None].bool(), pr.flip(1), pr)
    return pr


def eval_probs(torch, net, U1, U2):
    """Exact 4-order average. Returns p (P1 row 0), q (P2 col 0) as numpy."""
    with torch.no_grad():
        U1t = torch.tensor(U1, dtype=torch.float32)
        U2t = torch.tensor(U2, dtype=torch.float32)
        o1, x1 = U1t, U2t
        o2, x2 = U2t.transpose(1, 2), U1t.transpose(1, 2)
        n = len(U1)
        p = torch.zeros(n)
        q = torch.zeros(n)
        for r, c in SWAPS:
            rr = torch.full((n,), r)
            cc = torch.full((n,), c)
            p += probs0(torch, net, o1, x1, rr, cc)[:, 0] / 4
            q += probs0(torch, net, o2, x2, rr, cc)[:, 0] / 4
    return p.numpy().astype(np.float64), q.numpy().astype(np.float64)


def expect_t(U, p, q):
    return (p * q * U[:, 0, 0] + p * (1 - q) * U[:, 0, 1] + (1 - p) * q * U[:, 1, 0]
            + (1 - p) * (1 - q) * U[:, 1, 1])


def entropy(torch, pr):
    return -(pr * torch.log(pr.clamp_min(1e-8))).sum(-1)


# ----------------------------------------------------------------------------- one run
def monitor(torch, net, val):
    A, C = val
    out = {}
    for lam in (0.0, 0.5, 0.7, 1.0):
        U1, U2 = G.payoffs(A, C, lam)
        p, q = eval_probs(torch, net, U1, U2)
        d1, d2 = G.dev_gains(U1, U2, p, q)
        out[f"exploit@{lam}"] = float(((d1 + d2) / 2).mean())
        out[f"S_C@{lam}"] = float(G.shared_score(C, p, q).mean())
    return out


def train_run(job):
    import torch
    torch.set_num_threads(1)
    cond, seed, args, init_path, out_path = job["cond"], job["seed"], job["args"], job["init"], job["out"]
    if os.path.exists(out_path + ".npz") and not args["overwrite"]:
        return out_path, "skip"
    torch.manual_seed(seed)
    rng = np.random.default_rng(10_000 + seed * 101 + zlib.crc32(cond.encode()) % 1000)
    net = build(torch, args["hidden"])
    vnet = build(torch, args["hidden"], value=True)
    if init_path:
        sd = torch.load(init_path + ".pt")
        net.load_state_dict(sd["policy"])
        if "value" in sd:
            vnet.load_state_dict(sd["value"])
    opt = torch.optim.Adam(list(net.parameters()) + list(vnet.parameters()), lr=args["lr"])
    val = G.val_set()
    curve = []
    B, beta = args["batch"], args["entropy"]
    t0 = time.time()
    steps = job.get("steps", args["steps"])
    for step in range(steps + 1):
        if step % args["monitor_every"] == 0 or step == steps:
            m = monitor(torch, net, val)
            m["step"] = step
            curve.append(m)
        if step == steps:
            break
        U1, U2 = sample_games(cond, B, rng)
        U1t = torch.tensor(U1, dtype=torch.float32)
        U2t = torch.tensor(U2, dtype=torch.float32)
        o1, x1 = U1t, U2t
        o2, x2 = U2t.transpose(1, 2), U1t.transpose(1, 2)
        r1, c1, r2, c2 = (torch.randint(0, 2, (B,)) for _ in range(4))
        if args["signal"] == "exact":
            pr1 = probs0(torch, net, o1, x1, r1, c1)
            pr2 = probs0(torch, net, o2, x2, r2, c2)
            p, q = pr1[:, 0], pr2[:, 0]
            E1 = expect_t(U1t, p, q.detach())
            E2 = expect_t(U2t, p.detach(), q)
            loss = -(E1 + E2).mean() - beta * (entropy(torch, pr1) + entropy(torch, pr2)).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        else:  # ppo
            with torch.no_grad():
                pr1 = probs0(torch, net, o1, x1, r1, c1)
                pr2 = probs0(torch, net, o2, x2, r2, c2)
                a1 = torch.bernoulli(pr1[:, 1])  # 1 -> action 1
                a2 = torch.bernoulli(pr2[:, 1])
                ia, ib = a1.long(), a2.long()
                rew1 = U1t[torch.arange(B), ia, ib]
                rew2 = U2t[torch.arange(B), ia, ib]
                old1 = pr1.gather(1, ia[:, None])[:, 0]
                old2 = pr2.gather(1, ib[:, None])[:, 0]
            feats = torch.cat([present(torch, o1, x1, r1, c1), present(torch, o2, x2, r2, c2)])
            seat = torch.cat([torch.zeros(B), torch.ones(B)])[:, None]
            acts = torch.cat([ia, ib])
            old = torch.cat([old1, old2])
            rew = torch.cat([rew1, rew2])
            rflag = torch.cat([r1, r2])
            with torch.no_grad():
                adv = rew - vnet(torch.cat([feats, seat], 1))[:, 0]
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            N = len(acts)
            for _ in range(args["ppo_epochs"]):
                perm = torch.randperm(N)
                for k in range(0, N, args["ppo_mb"]):
                    idx = perm[k:k + args["ppo_mb"]]
                    logits = net(feats[idx])
                    pr = torch.softmax(logits, -1)
                    pr = torch.where(rflag[idx][:, None].bool(), pr.flip(1), pr)
                    new = pr.gather(1, acts[idx][:, None])[:, 0]
                    ratio = new / old[idx].clamp_min(1e-8)
                    s1 = ratio * adv[idx]
                    s2 = ratio.clamp(1 - args["clip"], 1 + args["clip"]) * adv[idx]
                    v = vnet(torch.cat([feats[idx], seat[idx]], 1))[:, 0]
                    loss = (-torch.min(s1, s2).mean() + 0.5 * ((v - rew[idx]) ** 2).mean()
                            - beta * entropy(torch, pr).mean())
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(list(net.parameters()) + list(vnet.parameters()), 1.0)
                    opt.step()
    # ---- export probability tables
    A, C = G.test_set()
    tp, tq = [], []
    for lam in G.LAMBDAS:
        U1, U2 = G.payoffs(A, C, lam)
        p, q = eval_probs(torch, net, U1, U2)
        tp.append(p)
        tq.append(q)
    names, D1, D2 = G.diagnostic_games()
    dp, dq = eval_probs(torch, net, D1, D2)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    torch.save({"policy": net.state_dict(), "value": vnet.state_dict()}, out_path + ".pt")
    np.savez(out_path + ".npz", test_p=np.array(tp), test_q=np.array(tq), diag_p=dp, diag_q=dq,
             diag_names=np.array(names), lambdas=G.LAMBDAS)
    meta = {k: v for k, v in args.items() if k != "overwrite"}
    meta.update(cond=cond, seed=seed, init=init_path, steps=steps, secs=round(time.time() - t0, 1), curve=curve)
    with open(out_path + ".json", "w") as f:
        json.dump(meta, f, indent=1)
    return out_path, f"{time.time() - t0:.0f}s exploit0={curve[-1]['exploit@0.0']:.3f} S_C1={curve[-1]['S_C@1.0']:.3f}"


def save_random_base(args, seed, out_path):
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    net = build(torch, args["hidden"])
    vnet = build(torch, args["hidden"], value=True)
    A, C = G.test_set()
    tp, tq = [], []
    for lam in G.LAMBDAS:
        U1, U2 = G.payoffs(A, C, lam)
        p, q = eval_probs(torch, net, U1, U2)
        tp.append(p)
        tq.append(q)
    names, D1, D2 = G.diagnostic_games()
    dp, dq = eval_probs(torch, net, D1, D2)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    torch.save({"policy": net.state_dict(), "value": vnet.state_dict()}, out_path + ".pt")
    np.savez(out_path + ".npz", test_p=np.array(tp), test_q=np.array(tq), diag_p=dp, diag_q=dq,
             diag_names=np.array(names), lambdas=G.LAMBDAS)
    with open(out_path + ".json", "w") as f:
        json.dump(dict(cond="base", seed=seed, init="random", **{k: v for k, v in args.items() if k != "overwrite"}), f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--init", default="random", help="random | gs (pretrain on general-sum first)")
    ap.add_argument("--conditions", default="comp,coop,mixed,uniform")
    ap.add_argument("--seeds", default="0-14")
    ap.add_argument("--signal", default="exact", choices=["exact", "ppo"])
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--gs_steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--entropy", type=float, default=0.01)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--ppo_epochs", type=int, default=4)
    ap.add_argument("--ppo_mb", type=int, default=256)
    ap.add_argument("--monitor_every", type=int, default=500)
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    args = {k: v for k, v in vars(a).items() if k not in ("out", "conditions", "seeds", "procs", "init")}
    seeds = parse_seeds(a.seeds)
    conds = a.conditions.split(",")
    root = os.path.abspath(a.out)
    os.makedirs(root, exist_ok=True)
    ctx = get_context("fork")
    t0 = time.time()
    # 1) bases
    base_dir = os.path.join(root, f"{a.init}_{a.signal}")
    jobs = []
    if a.init == "random":
        for s in seeds:
            pth = os.path.join(base_dir, "base", f"s{s}")
            if not os.path.exists(pth + ".npz") or a.overwrite:
                save_random_base(args, s, pth)
    else:
        for s in seeds:
            jobs.append(dict(cond="gs", seed=s, args=args, init=None, out=os.path.join(base_dir, "base", f"s{s}"),
                             steps=a.gs_steps))
        with ctx.Pool(a.procs) as pool:
            for out, msg in pool.imap_unordered(train_run, jobs):
                print(f"[{time.time() - t0:6.0f}s] {os.path.relpath(out, root)} {msg}", flush=True)
    # 2) conditions, each seed initialized from its paired base
    jobs = [dict(cond=c, seed=s, args=args, init=os.path.join(base_dir, "base", f"s{s}"),
                 out=os.path.join(base_dir, c, f"s{s}")) for c in conds for s in seeds]
    with ctx.Pool(a.procs) as pool:
        for out, msg in pool.imap_unordered(train_run, jobs):
            print(f"[{time.time() - t0:6.0f}s] {os.path.relpath(out, root)} {msg}", flush=True)


if __name__ == "__main__":
    main()
