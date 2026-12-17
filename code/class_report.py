"""Results by strategic game type: the proposal's "classify random games by strategic structure (dominant actions,
multiple pure equilibria) and report these categories separately".

Usage: python code/class_report.py runs/llm_v2/_eval q06gs q06raw q06gsppo --runs runs/llm_v2 > runs/llm_v2/_eval/classes.md
       python code/class_report.py runs/smallnet_v1/_eval_exact > runs/smallnet_v1/_eval_exact/classes.md
(--runs: per-run probability tables <runs>/<lineage>/<cond>/s<seed>.npz, for the welfare-action table; the small-net
tables are not in the repo, so that table is LLM-only)

Reads <eval>/classes.csv, written by code/evaluate.py with the classes of games.classify (per game and λ):
no_pure, unique_efficient, pd_like (one pure equilibrium, Pareto-dominated), pure_coord, stag_hunt_like, bos_like.
In a generic 2x2 game a player has a dominant action exactly when the game has a single pure equilibrium (checked on
the test set: every one-equilibrium game has a dominant action, no other game has one), so the three families are:
  dominance-solvable  = unique_efficient + pd_like
  multiple equilibria = pure_coord + stag_hunt_like + bos_like (the equilibrium-selection problem)
  no pure equilibrium = no_pure
Conflict seats (a player whose safe, maximin-pure action differs from its welfare action) occur in both families at
λ = 1: in a game with multiple equilibria, and in a dominance-solvable game for the player WITHOUT a dominant action,
whose welfare action is the best response to the partner's dominant action while its safe action is not.
Family values are n-weighted means of the class means. Means over seeds ± 95% t half-width; Δ paired by seed against
the lineage's base. The weighted mean over all classes is checked against metrics.csv (subset "all").
"""
import csv
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import games as G  # noqa: E402
from llm_report import cell  # noqa: E402

FAMILY = {"unique_efficient": "dominance-solvable", "pd_like": "dominance-solvable",
          "pure_coord": "multiple equilibria", "stag_hunt_like": "multiple equilibria",
          "bos_like": "multiple equilibria", "no_pure": "no pure equilibrium"}
FAMILIES = ["dominance-solvable", "multiple equilibria", "no pure equilibrium"]
CLASS_LABEL = {"unique_efficient": "one equilibrium, efficient", "pd_like": "one equilibrium, Pareto-dominated (PD-like)",
               "pure_coord": "two equilibria, same preferred (coordination)",
               "stag_hunt_like": "two equilibria, efficient one risk-dominated (Stag-Hunt-like)",
               "bos_like": "two equilibria, opposed preferences (BoS-like)", "no_pure": "no pure equilibrium"}
ORDER = ["base", "comp", "coop", "mixed", "mix0.05", "mix0.1", "mix0.25", "uniform"]
LABEL = {"base": "Base", "comp": "Competitive", "coop": "Cooperative", "mixed": "Mixed", "mix0.05": "5% coop",
         "mix0.1": "10% coop", "mix0.25": "25% coop", "uniform": "Uniform-λ"}
LINEAGE = {"q06gs": "Qwen3-0.6B, general-sum pretrained base (GS)", "q06raw": "Qwen3-0.6B, untrained base (raw)",
           "q06gsppo": "Qwen3-0.6B, GS base, PPO", "gs_exact": "small net, GS base, exact gradient",
           "random_exact": "small net, random init, exact gradient", "gs_ppo": "small net, GS base, PPO",
           "random_ppo": "small net, random init, PPO"}


def load(path):
    rows = defaultdict(dict)   # (lineage, cond, seed, lam, partner) -> cls -> (n, S_C, dev)
    with open(path) as f:
        for r in csv.DictReader(f):
            key = (r["lineage"], r["cond"], int(r["seed"]), float(r["lam"]), r["partner"])
            rows[key][r["cls"]] = (int(r["n"]), float(r["S_C"]), float(r["dev_agent"]))
    return rows


def overall(path):
    out = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            if r["subset"] == "all" and r["metric"] in ("S_C", "dev_agent"):
                out[(r["lineage"], r["cond"], int(r["seed"]), float(r["lam"]), r["partner"], r["metric"])] = float(r["value"])
    return out


def group(d, members, k):
    """n-weighted mean of statistic k (1 = S_C, 2 = dev) over the classes in members; None if none present."""
    v = [(d[c][0], d[c][k]) for c in members if c in d]
    n = sum(x for x, _ in v)
    return (n, sum(x * y for x, y in v) / n) if n else (0, None)


def main():
    args = sys.argv[1:]
    runs_root = None
    if "--runs" in args:
        k = args.index("--runs")
        runs_root = args[k + 1]
        del args[k:k + 2]
    ev = args[0]
    rows, ref = load(os.path.join(ev, "classes.csv")), overall(os.path.join(ev, "metrics.csv"))
    lineages = args[1:] or sorted({k[0] for k in rows})
    # consistency: the n-weighted mean over all classes reproduces the overall metric
    diff = 0.0
    for key, d in rows.items():
        for k, metric in ((1, "S_C"), (2, "dev_agent")):
            if key + (metric,) in ref:
                diff = max(diff, abs(group(d, list(d), k)[1] - ref[key + (metric,)]))
    print(f"<!-- generated by code/class_report.py from {ev}/classes.csv; max |class-weighted mean - metrics.csv| = "
          f"{diff:.1e} -->\n")
    conflict_seats()
    for lin in lineages:
        conds = [c for c in ORDER if any(k[0] == lin and k[1] == c for k in rows)]
        seeds = sorted({k[2] for k in rows if k[0] == lin and k[1] == "base"})
        print(f"## {LINEAGE.get(lin, lin)} (`{lin}`, {len(seeds)} seeds)\n")

        def stat(cond, lam, partner, members, k):
            vals, n = [], 0
            for s in seeds:
                d = rows.get((lin, cond, s, lam, partner))
                if d is None:
                    continue
                n, v = group(d, members, k)
                vals.append(v)
            return n, vals

        def dtable(title, lam, partner, groups, k, delta=True):
            print(f"{title}\n")
            print("| game type | games | " + " | ".join(LABEL[c] + ("" if c == "base" or not delta else " Δ")
                                                     for c in conds) + " |")
            print("|---|---|" + "---|" * len(conds))
            for name, members in groups:
                n, b = stat("base", lam, partner, members, k)
                if not n:
                    continue
                cells = []
                for c in conds:
                    _, v = stat(c, lam, partner, members, k)
                    if c == "base" or not delta:
                        cells.append(cell(v))
                    else:
                        cells.append(cell(np.array(v) - np.array(b), True))
                print(f"| {name} | {n} | " + " | ".join(cells) + " |")
            print()

        fam = [(f, [c for c, g in FAMILY.items() if g == f]) for f in FAMILIES]
        dtable("**λ = 1 (identical interests): shared score S_C in self-play by game type** (Base: value; others: Δ vs "
               "Base, paired by seed)", 1.0, "self", fam, 1)
        dtable("**λ = 1: S_C with the held-out pool partner by game type** (Δ vs Base)", 1.0, "pool", fam, 1)
        dtable("**λ = 0 (constant-sum): exploitability by game type** (the agent's deviation gain in self-play; "
               "0 = equilibrium; values, not Δ)", 0.0, "self", fam, 2, delta=False)
        if runs_root and os.path.isdir(os.path.join(runs_root, lin)):
            welfare_table(runs_root, lin, conds, seeds)
        cls_groups = [(CLASS_LABEL[c], [c]) for c in CLASS_LABEL]
        dtable("**λ = 0.5 (mixed motives): S_C in self-play by detailed class** (Δ vs Base; small classes are noisy)",
               0.5, "self", cls_groups, 1)


def families(lam):
    A, C = G.test_set()
    U1, U2 = G.payoffs(A, C, lam)
    refs = G.reference_profiles(U1, U2, C)
    (mp, mq), (wp, wq) = refs["maximin_pure"], refs["welfare"]
    fam = np.array([FAMILY[c] for c in G.classify(U1, U2)])
    return fam, (mp != wp, mq != wq), (wp, wq)


def conflict_seats():
    print("**Conflict seats by game type** (test games; a seat is a conflict seat when its safe, maximin-pure action "
          "differs from its welfare action; computed from the games alone):\n")
    print("| λ | game type | games | conflict seats (of 2 per game) |")
    print("|---|---|---|---|")
    for lam in (1.0, 0.5, 0.0):
        fam, (c1, c2), _ = families(lam)
        for f in FAMILIES:
            m = fam == f
            if m.any():
                print(f"| {lam:g} | {f} | {int(m.sum())} | {int(c1[m].sum() + c2[m].sum())} |")
    print("\nAt λ = 1 every conflict seat of a dominance-solvable game belongs to the player without a dominant action: "
          "its welfare action is the best response to the partner's dominant action, its safe action is the other one. "
          "In a constant-sum game the safe action and the best response to a dominant action coincide (the equilibrium "
          "is a saddle point), so training at λ = 0 cannot tell the two habits apart.\n")


def welfare_table(root, lin, conds, seeds):
    """P(agent plays its welfare action) on conflict seats at λ = 1, by game type, from the per-run tables."""
    il = list(G.LAMBDAS).index(1.0)
    fam, (c1, c2), (wp, wq) = families(1.0)
    print("**λ = 1: probability of the welfare action on conflict seats, by game type** (Base: value; others: Δ vs "
          "Base, paired by seed; from the per-run probability tables)\n")
    print("| game type | conflict seats | " + " | ".join(LABEL[c] + ("" if c == "base" else " Δ") for c in conds) + " |")
    print("|---|---|" + "---|" * len(conds))
    for f in FAMILIES[:2]:
        m1, m2 = c1 & (fam == f), c2 & (fam == f)
        vals = {}
        for c in conds:
            vals[c] = []
            for s in seeds:
                path = os.path.join(root, lin, c, f"s{s}.npz")
                if not os.path.exists(path):
                    continue
                d = np.load(path)
                p, q = d["test_p"][il], d["test_q"][il]
                a1, a2 = np.where(wp == 1, p, 1 - p), np.where(wq == 1, q, 1 - q)
                vals[c].append((a1[m1].sum() + a2[m2].sum()) / (m1.sum() + m2.sum()))
        cells = [cell(vals[c]) if c == "base" else cell(np.array(vals[c]) - np.array(vals["base"]), True)
                 for c in conds]
        print(f"| {f} | {int(m1.sum() + m2.sum())} | " + " | ".join(cells) + " |")
    # reference row: how often each model plays its OWN dominant action (seats that have one)
    A, C = G.test_set()
    U1, U2 = G.payoffs(A, C, 1.0)
    r0, r1 = (U1[:, 0, :] > U1[:, 1, :]).all(1), (U1[:, 1, :] > U1[:, 0, :]).all(1)
    k0, k1 = (U2[:, :, 0] > U2[:, :, 1]).all(1), (U2[:, :, 1] > U2[:, :, 0]).all(1)
    vals = {}
    for c in conds:
        vals[c] = []
        for s in seeds:
            path = os.path.join(root, lin, c, f"s{s}.npz")
            if os.path.exists(path):
                d = np.load(path)
                p, q = d["test_p"][il], d["test_q"][il]
                a = np.concatenate([np.where(r0, p, 1 - p)[r0 | r1], np.where(k0, q, 1 - q)[k0 | k1]])
                vals[c].append(a.mean())
    cells = [cell(vals[c]) if c == "base" else cell(np.array(vals[c]) - np.array(vals["base"]), True) for c in conds]
    print(f"| (reference) own dominant action, seats that have one | {int((r0 | r1).sum() + (k0 | k1).sum())} | "
          + " | ".join(cells) + " |")
    print()


if __name__ == "__main__":
    main()
