"""Summaries from evaluate.py outputs: mean over seeds with 95% t-intervals, paired deltas vs base.

python analysis.py --eval runs/smallnet_v1/_eval_exact [--lams 0.3,0.5,0.7,1.0]
Writes summary.md next to the CSVs and prints it.
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

T975 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262,
        11: 2.228, 12: 2.201, 13: 2.179, 14: 2.160, 15: 2.145, 16: 2.131}


def ci(x):
    x = np.asarray(x, float)
    n = len(x)
    if n < 2:
        return float(x.mean()) if n else np.nan, np.nan
    h = T975.get(n, 1.96) * x.std(ddof=1) / np.sqrt(n)
    return float(x.mean()), float(h)


def fmt(m, h):
    return f"{m:.3f}" if np.isnan(h) else f"{m:.3f}±{h:.3f}"


COND_ORDER = ["base", "comp", "mix0.05", "mix0.1", "mix0.25", "mixed", "coop", "uniform"]


def order(conds):
    return [c for c in COND_ORDER if c in conds] + sorted(c for c in conds if c not in COND_ORDER)


def table(df, lineage, metric, partner, subset, lams, delta_vs=None):
    d = df[(df.lineage == lineage) & (df.metric == metric) & (df.partner == partner) & (df.subset == subset)]
    conds = order(d.cond.unique())
    lines = ["| cond | " + " | ".join(f"λ={l:g}" for l in lams) + " |", "|---|" + "---|" * len(lams)]
    for c in conds:
        cells = []
        for l in lams:
            x = d[(d.cond == c) & np.isclose(d.lam, l)].set_index("seed").value
            if delta_vs and c != delta_vs:
                b = d[(d.cond == delta_vs) & np.isclose(d.lam, l)].set_index("seed").value
                common = x.index.intersection(b.index)
                m, h = ci((x[common] - b[common]).values)
                cells.append(("+" if m >= 0 else "") + fmt(m, h))
            else:
                cells.append(fmt(*ci(x.values)))
        lines.append(f"| {c} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", required=True)
    ap.add_argument("--lams", default="0.3,0.5,0.7,0.9,1.0")
    a = ap.parse_args()
    lams = [float(x) for x in a.lams.split(",")]
    df = pd.read_csv(os.path.join(a.eval, "metrics.csv"))
    fp = pd.read_csv(os.path.join(a.eval, "fingerprints.csv"))
    ref = pd.read_csv(os.path.join(a.eval, "references.csv"))
    out = []
    out.append("# Summary: " + a.eval + "\n")
    out.append("Mean over evaluation seeds ± 95% t-interval half-width. Δ rows: paired by seed against the base.\n")
    out.append("## Reference strategies (self-play) — S_C\n")
    rp = ref.pivot(index="ref", columns="lam", values="S_C")
    out.append("| ref | " + " | ".join(f"λ={l:g}" for l in lams) + " |\n|---|" + "---|" * len(lams))
    for r in rp.index:
        out.append(f"| {r} | " + " | ".join(f"{rp.loc[r, l]:.3f}" for l in lams) + " |")
    out.append("")
    for lineage in sorted(df.lineage.unique()):
        out.append(f"## Lineage `{lineage}`\n")
        out.append("**Exploitability at λ=0** (agent's mean deviation gain, self-play; 0 = equilibrium):\n")
        out.append(table(df, lineage, "dev_agent", "self", "all", [0.0]))
        for partner in ("self", "pool", "uniform", "maximin", "welfare", "avg3"):
            out.append(f"\n**S_C vs {partner}**\n")
            out.append(table(df, lineage, "S_C", partner, "all", lams))
            out.append(f"\nΔ S_C vs base ({partner}):\n")
            out.append(table(df, lineage, "S_C", partner, "all", lams, delta_vs="base"))
        out.append("\n**S_C on the conflict subset (maximin action ≠ welfare action), vs pool**\n")
        out.append(table(df, lineage, "S_C", "pool", "conflict", lams))
        out.append("\n**Individual reward vs pool**\n")
        out.append(table(df, lineage, "reward", "pool", "all", [0.0] + lams))
        out.append("\n**Agent deviation gain vs pool** (lower = closer to a best response to the pool)\n")
        out.append(table(df, lineage, "dev_agent", "pool", "all", [0.0] + lams))
        out.append("\n**Fingerprint: P(welfare action) on conflict games**\n")
        f = fp[(fp.lineage == lineage) & (fp.ref == "welfare") & (fp.subset == "conflict")]
        f = f.rename(columns={"agree": "value"}).assign(metric="x", partner="x", subset="x")
        out.append(table(f, lineage, "x", "x", "x", lams))
        for rn in ("maximin_pure", "br_uniform", "ne_select"):
            out.append(f"\n**Fingerprint: P(agree with {rn}), all games**\n")
            f = fp[(fp.lineage == lineage) & (fp.ref == rn) & (fp.subset == "all")]
            f = f.rename(columns={"agree": "value"}).assign(metric="x", partner="x", subset="x")
            out.append(table(f, lineage, "x", "x", "x", [0.0] + lams))
        out.append("")
    txt = "\n".join(out)
    with open(os.path.join(a.eval, "summary.md"), "w") as fh:
        fh.write(txt)
    print(txt)


if __name__ == "__main__":
    main()
