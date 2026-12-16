"""Exact evaluation of frozen policies from their probability tables.

A run directory holds  <root>/<lineage>/<cond>/s<seed>.npz  with
  test_p, test_q : (n_lambda, n_test)  P(player-1 row 0), P(player-2 col 0) on games.test_set()
  diag_p, diag_q : (n_diag,)           same on games.diagnostic_games()

Because the game is one-shot and the partner is not identified to the policy, the policy's action
does not depend on the partner: every partner score is computed in closed form.

Outputs (in --out): metrics.csv (long format, one row per lineage/cond/seed/lambda/partner/metric),
fingerprints.csv, classes.csv, diagnostics.csv.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import games as G  # noqa: E402

FP_REFS = ["maximin_pure", "br_uniform", "maximax", "welfare", "ne_select"]


def load_runs(root):
    runs = {}
    for f in sorted(glob.glob(os.path.join(root, "*", "*", "s*.npz"))):
        lineage, cond, seed = f.split(os.sep)[-3], f.split(os.sep)[-2], int(os.path.basename(f)[1:-4])
        d = np.load(f)
        runs[(lineage, cond, seed)] = {k: d[k] for k in d.files}
    return runs


def seat_masked_mean(x1, x2, m1, m2):
    """Mean of seat-1 values over m1 and seat-2 values over m2 (pooled)."""
    return (x1[m1].sum() + x2[m2].sum()) / max(m1.sum() + m2.sum(), 1)


def evaluate(root, out, eval_seeds, partner_seeds, pool_conds, lineages=None, pool_lineage=None):
    runs = load_runs(root)
    all_runs = runs
    if lineages:
        runs = {k: v for k, v in runs.items() if k[0] in lineages}
    A, C = G.test_set()
    lineages = sorted({k[0] for k in runs})
    rows, fps, cls_rows, diag_rows = [], [], [], []
    names, D1, D2 = G.diagnostic_games()
    for lineage in lineages:
        conds = sorted({k[1] for k in runs if k[0] == lineage})
        pl = pool_lineage.get(lineage, lineage) if pool_lineage else lineage
        pool = [all_runs[(pl, c, s)] for c in pool_conds for s in partner_seeds if (pl, c, s) in all_runs]
        print(lineage, 'pool from', pl, 'members', len(pool))
        for il, lam in enumerate(G.LAMBDAS):
            U1, U2 = G.payoffs(A, C, lam)
            refs = G.reference_profiles(U1, U2, C)
            mm_p, mm_q = refs["maximin"]
            wf_p, wf_q = refs["welfare"]
            mp_p, mp_q = refs["maximin_pure"]
            conf1, conf2 = mp_p != wf_p, mp_q != wf_q
            classes = G.classify(U1, U2)
            _, _, ne_mixed = G.ne_select(U1, U2)
            partners = {"uniform": (np.full(len(A), .5), np.full(len(A), .5)), "maximin": (mm_p, mm_q),
                        "welfare": (wf_p, wf_q)}
            for cond in conds:
                for s in eval_seeds:
                    key = (lineage, cond, s)
                    if key not in runs:
                        continue
                    p, q = runs[key]["test_p"][il], runs[key]["test_q"][il]
                    res = {}
                    res["self"] = G.agent_vs_partner(U1, U2, C, p, q, p, q)
                    for pn, (pp, pq) in partners.items():
                        res[pn] = G.agent_vs_partner(U1, U2, C, p, q, pp, pq)
                    if pool:
                        acc = None
                        for r in pool:
                            m = G.agent_vs_partner(U1, U2, C, p, q, r["test_p"][il], r["test_q"][il])
                            acc = m if acc is None else {k: acc[k] + m[k] for k in m}
                        res["pool"] = {k: v / len(pool) for k, v in acc.items()}
                        res["avg3"] = {k: (res["pool"][k] + res["uniform"][k] + res["maximin"][k]) / 3 for k in acc}
                    for pn, m in res.items():
                        for mk, v in m.items():
                            rows.append((lineage, cond, s, float(lam), pn, mk, "all", float(v.mean())))
                    # conflict subset (maximin-pure action != welfare action), seat-specific, self-play and pool
                    for pn in ("self", "pool", "uniform", "welfare"):
                        if pn not in res:
                            continue
                        if pn == "self":
                            q_part, p_part = q, p
                        elif pn == "pool":
                            q_part = np.mean([r["test_q"][il] for r in pool], 0)
                            p_part = np.mean([r["test_p"][il] for r in pool], 0)
                        else:
                            p_part, q_part = partners[pn]
                        # pool: S_C is linear in partner prob, so using the mean partner is exact
                        s1 = G.shared_score(C, p, q_part)
                        s2 = G.shared_score(C, p_part, q)
                        rows.append((lineage, cond, s, float(lam), pn, "S_C", "conflict",
                                     float(seat_masked_mean(s1, s2, conf1, conf2))))
                        rows.append((lineage, cond, s, float(lam), pn, "S_C", "agree",
                                     float(seat_masked_mean(s1, s2, ~conf1, ~conf2))))
                    # fingerprints: P(agent plays reference action), both seats pooled
                    for rn in FP_REFS:
                        rp, rq = refs[rn]
                        if rn == "ne_select":
                            keep = ~ne_mixed
                        else:
                            keep = np.ones(len(A), bool)
                        a1 = np.where(rp == 1, p, 1 - p)
                        a2 = np.where(rq == 1, q, 1 - q)
                        fps.append((lineage, cond, s, float(lam), rn, "all", float(seat_masked_mean(a1, a2, keep, keep))))
                    a1 = np.where(wf_p == 1, p, 1 - p)
                    a2 = np.where(wf_q == 1, q, 1 - q)
                    fps.append((lineage, cond, s, float(lam), "welfare", "conflict",
                                float(seat_masked_mean(a1, a2, conf1, conf2))))
                    # strategic classes (self-play and pool S_C, agent deviation gain vs pool)
                    for cl in np.unique(classes):
                        m = classes == cl
                        for pn in ("self", "pool"):
                            if pn in res:
                                cls_rows.append((lineage, cond, s, float(lam), pn, cl, int(m.sum()),
                                                 float(res[pn]["S_C"][m].mean()), float(res[pn]["dev_agent"][m].mean())))
        # diagnostics: P(action 0) per seat, self-play outcomes
        for cond in conds:
            for s in eval_seeds:
                key = (lineage, cond, s)
                if key not in runs:
                    continue
                dp, dq = runs[key]["diag_p"], runs[key]["diag_q"]
                d1, d2 = G.dev_gains(D1, D2, dp, dq)
                for i, nm in enumerate(names):
                    diag_rows.append((lineage, cond, s, nm, float(dp[i]), float(dq[i]),
                                      float(G.expect(D1, dp, dq)[i]), float(G.expect(D2, dp, dq)[i]),
                                      float(d1[i]), float(d2[i])))
    os.makedirs(out, exist_ok=True)

    def dump(name, header, data):
        with open(os.path.join(out, name), "w") as f:
            f.write(",".join(header) + "\n")
            for r in data:
                f.write(",".join(str(x) for x in r) + "\n")

    dump("metrics.csv", ["lineage", "cond", "seed", "lam", "partner", "metric", "subset", "value"], rows)
    dump("fingerprints.csv", ["lineage", "cond", "seed", "lam", "ref", "subset", "agree"], fps)
    dump("classes.csv", ["lineage", "cond", "seed", "lam", "partner", "cls", "n", "S_C", "dev_agent"], cls_rows)
    dump("diagnostics.csv", ["lineage", "cond", "seed", "game", "p_act0_P1", "p_act0_P2", "u1", "u2", "d1", "d2"],
         diag_rows)
    print("wrote", out, len(rows), "metric rows")


def reference_table(out):
    """Reference-strategy curves on the test set (self-play of each reference profile)."""
    A, C = G.test_set()
    rows = []
    for lam in G.LAMBDAS:
        U1, U2 = G.payoffs(A, C, lam)
        for rn, (p, q) in G.reference_profiles(U1, U2, C).items():
            m = G.profile_metrics(U1, U2, C, p, q)
            rows.append((float(lam), rn, float(m["S_C"].mean()), float(((m["d1"] + m["d2"]) / 2).mean()),
                         float(((m["u1"] + m["u2"]) / 2).mean())))
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "references.csv"), "w") as f:
        f.write("lam,ref,S_C,dev_mean,reward_mean\n")
        for r in rows:
            f.write(",".join(str(x) for x in r) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--eval_seeds", default="0-9")
    ap.add_argument("--partner_seeds", default="10-14")
    ap.add_argument("--pool_conds", default="comp,coop,mixed")
    ap.add_argument("--lineages", default="")
    ap.add_argument("--pool_lineage", default="", help="lineage:poolLineage,... (e.g. q06gs_ppo:q06gs_exact)")
    a = ap.parse_args()

    def ps(s):
        out = []
        for part in s.split(","):
            if "-" in part:
                x, y = part.split("-")
                out += list(range(int(x), int(y) + 1))
            elif part:
                out.append(int(part))
        return out

    evaluate(a.root, a.out, ps(a.eval_seeds), ps(a.partner_seeds), a.pool_conds.split(","),
             [x for x in a.lineages.split(",") if x],
             dict(x.split(":") for x in a.pool_lineage.split(",") if x))
    reference_table(a.out)


if __name__ == "__main__":
    main()
