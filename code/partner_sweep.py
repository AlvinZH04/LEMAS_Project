"""Partner-reliability sweep (closed form): is there a partner against whom competitive caution pays?

Every frozen policy <root>/<lineage>/<cond>/s<seed>.npz is scored against two partner families that run from a
reliable coordinator (eps=0) to an unreliable one (eps=1):

  cautious    partner = (1-eps) * welfare + eps * maximin_pure   eps = P(partner takes its safe action)
  unreliable  partner = (1-eps) * welfare + eps * anti_welfare   eps = P(partner miscoordinates); 0.5 = uniform

`welfare` plays its part of the welfare-maximising cell, `maximin_pure` its best-worst-case action. The cautious
family changes the partner only where its safe action differs from its welfare action, so it is the partner the
proposal had in mind ("a safe action can be sensible against an unreliable partner").

Expected payoffs are linear in the partner's action probabilities, so the sweep is exact, and the gap
Delta(eps) = metric(cond) - metric(base), paired by seed, is linear in eps. A crossover (a partner against whom
`cond` beats its base) exists iff Delta(0) and Delta(1) differ in sign, at eps* = Delta(0) / (Delta(0) - Delta(1)).

Usage: python3 code/partner_sweep.py --root runs/llm_v2 --eval_seeds 0-2 --out runs/llm_v2/_partner_sweep
Writes partner_sweep.csv (long format) and crossover.md.
"""
import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import games as G  # noqa: E402

T975 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262}
EPS = np.round(np.linspace(0, 1, 11), 2)
FAMILIES = ("cautious", "unreliable")
METRICS = ("reward", "S_C")


def parse_seeds(s):
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def ci(v):
    v = np.asarray(v, float)
    if v.size < 2:
        return float(v.mean()), np.nan
    return float(v.mean()), float(T975.get(v.size, 1.96) * v.std(ddof=1) / np.sqrt(v.size))


def partner(family, eps, wf, mp):
    wp, wq = wf
    if family == "cautious":
        sp, sq = mp
    else:
        sp, sq = 1 - wp, 1 - wq
    return (1 - eps) * wp + eps * sp, (1 - eps) * wq + eps * sq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--eval_seeds", default="0-2")
    ap.add_argument("--lineages", default="")
    ap.add_argument("--lams", default="0.3,0.5,0.7,0.9,1.0")
    a = ap.parse_args()
    seeds = set(parse_seeds(a.eval_seeds))
    want = set(a.lineages.split(",")) if a.lineages else None
    runs = {}
    for f in sorted(glob.glob(os.path.join(a.root, "*", "*", "s*.npz"))):
        lin, cond, s = f.split(os.sep)[-3], f.split(os.sep)[-2], int(os.path.basename(f)[1:-4])
        if s in seeds and (want is None or lin in want):
            d = np.load(f)
            runs[(lin, cond, s)] = (d["test_p"], d["test_q"], list(np.round(d["lambdas"], 3)))
    A, C = G.test_set()
    rows = []
    for lam in [float(x) for x in a.lams.split(",")]:
        U1, U2 = G.payoffs(A, C, lam)
        refs = G.reference_profiles(U1, U2, C)
        wf, mp = refs["welfare"], refs["maximin_pure"]
        for (lin, cond, s), (tp, tq, lams) in runs.items():
            il = lams.index(round(lam, 3))
            p, q = tp[il], tq[il]
            for fam in FAMILIES:
                for e in EPS:
                    pp, pq = partner(fam, e, wf, mp)
                    m = G.agent_vs_partner(U1, U2, C, p, q, pp, pq)
                    for k in METRICS:
                        rows.append((lin, cond, s, lam, fam, float(e), k, float(m[k].mean())))
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "partner_sweep.csv"), "w") as f:
        f.write("lineage,cond,seed,lam,family,eps,metric,value\n")
        for r in rows:
            f.write(",".join(str(x) for x in r) + "\n")

    # crossover table: Delta vs base at eps=0 and eps=1, paired by seed
    val = {(r[0], r[1], r[2], r[3], r[4], r[5], r[6]): r[7] for r in rows}
    lines = [f"# Partner-reliability sweep — {a.root} (eval seeds {sorted(seeds)})", "",
             "Δ = metric(condition) − metric(base), paired by seed, mean ± 95% t half-width. Δ is linear in ε, so a "
             "crossover (a partner against whom the condition beats its base) exists only where Δ(0) and Δ(1) differ "
             "in sign. ε* is computed from the seed means. `reward` = the agent's own expected payoff; `S_C` = "
             "normalized shared score.", ""]
    for lin in sorted({k[0] for k in runs}):
        conds = sorted({k[1] for k in runs if k[0] == lin} - {"base"})
        for fam in FAMILIES:
            for met in METRICS:
                lines += [f"**`{lin}` — {fam} partner — {met}**", "",
                          "| cond | λ | Δ at ε=0 | Δ at ε=1 | crossover ε* |", "|---|---|---|---|---|"]
                for cond in conds:
                    for lam in [float(x) for x in a.lams.split(",")]:
                        ss = sorted(s for (l2, c2, s) in runs if l2 == lin and c2 == cond and (lin, "base", s) in runs)
                        if not ss:
                            continue
                        d0 = [val[(lin, cond, s, lam, fam, 0.0, met)] - val[(lin, "base", s, lam, fam, 0.0, met)] for s in ss]
                        d1 = [val[(lin, cond, s, lam, fam, 1.0, met)] - val[(lin, "base", s, lam, fam, 1.0, met)] for s in ss]
                        (m0, h0), (m1, h1) = ci(d0), ci(d1)
                        if (m0 < 0) != (m1 < 0) and m0 != m1:
                            cross = f"{m0 / (m0 - m1):.2f} ({'cond better above' if m1 > 0 else 'cond better below'})"
                        else:
                            cross = "none (cond better everywhere)" if m0 > 0 else "none (base better everywhere)"
                        f0 = f"{m0:+.3f}" + ("" if np.isnan(h0) else f"±{h0:.3f}")
                        f1 = f"{m1:+.3f}" + ("" if np.isnan(h1) else f"±{h1:.3f}")
                        lines.append(f"| {cond} | {lam:g} | {f0} | {f1} | {cross} |")
                lines.append("")
    with open(os.path.join(a.out, "crossover.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {a.out}: {len(rows)} rows, crossover.md")


if __name__ == "__main__":
    main()
