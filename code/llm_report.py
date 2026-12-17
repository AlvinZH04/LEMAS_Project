"""Curated RESULTS.md tables for one LLM run root, straight from the evaluator's CSVs.

Usage: python3 code/llm_report.py runs/llm_v2/_eval [lineage ...]

Every number here is read from metrics.csv / fingerprints.csv, so the write-up never
carries a hand-typed figure. Means are over evaluation seeds, ± 95% t-interval half-width;
Δ rows are paired by seed against that lineage's own base.
"""
import os
import sys

import numpy as np
import pandas as pd

T975 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306,
        10: 2.262, 11: 2.228, 12: 2.201, 13: 2.179, 14: 2.160, 15: 2.145, 16: 2.131}

ORDER = ["base", "comp", "coop", "mixed", "mix0.1", "uniform"]
LABEL = {"base": "Base", "comp": "Competitive", "coop": "Cooperative", "mixed": "Mixed",
         "mix0.1": "10% cooperative", "uniform": "Uniform-λ"}


MIN_CI_SEEDS = 3  # with 2 seeds a 95% t-interval (t=12.7) is wider than the scale; list the seeds


def cell(vals, signed=False):
    """mean±95% half-width, or the per-seed values when there are too few seeds for an interval."""
    v = np.asarray([x for x in vals if np.isfinite(x)], dtype=float)
    if v.size == 0:
        return "—"
    s = "+.3f" if signed else ".3f"
    if v.size < MIN_CI_SEEDS:
        return " / ".join(format(x, s) for x in v)
    h = T975.get(v.size, 1.96) * v.std(ddof=1) / np.sqrt(v.size)
    return f"{format(v.mean(), s)}±{h:.3f}"


def pick(df, **kw):
    for k, v in kw.items():
        df = df[df[k] == v]
    return df


def by_seed(df, value="value"):
    return df.set_index("seed")[value]


def main():
    ev = sys.argv[1]
    met = pd.read_csv(os.path.join(ev, "metrics.csv"))
    fps = pd.read_csv(os.path.join(ev, "fingerprints.csv"))
    lineages = sys.argv[2:] or sorted(met.lineage.unique())
    for lineage in lineages:
        m, f = pick(met, lineage=lineage), pick(fps, lineage=lineage)
        conds = [c for c in ORDER if c in set(m.cond)] + sorted(set(m.cond) - set(ORDER))
        seeds = sorted(set(pick(m, cond="base").seed))
        print(f"\n**Lineage `{lineage}`** — {len(seeds)} evaluation seeds {seeds}\n")
        print("| condition | S_C λ=1 (self) | Δ vs base | S_C λ=1 (pool) | Δ vs base | "
              "S_C λ=1 conflict (pool) | exploitability λ=0 | P(welfare act) conflict λ=1 |")
        print("|---|---|---|---|---|---|---|---|")
        ref = {}
        for part, sub in (("self", "all"), ("pool", "all"), ("pool", "conflict")):
            ref[(part, sub)] = by_seed(pick(m, cond="base", lam=1.0, partner=part,
                                           metric="S_C", subset=sub))
        for c in conds:
            row = [LABEL.get(c, c)]
            for part, sub in (("self", "all"), ("pool", "all")):
                s = by_seed(pick(m, cond=c, lam=1.0, partner=part, metric="S_C", subset=sub))
                row.append(cell(s.values))
                if c == "base":
                    row.append("—")
                else:
                    d = (s - ref[(part, sub)]).dropna()
                    row.append(cell(d.values, signed=True))
            s = by_seed(pick(m, cond=c, lam=1.0, partner="pool", metric="S_C", subset="conflict"))
            row.append(cell(s.values))
            e = by_seed(pick(m, cond=c, lam=0.0, partner="self", metric="dev_agent", subset="all"))
            row.append(cell(e.values))
            w = pick(f, cond=c, lam=1.0, ref="welfare", subset="conflict").set_index("seed")["agree"]
            row.append(cell(w.values))
            print("| " + " | ".join(row) + " |")


if __name__ == "__main__":
    main()
