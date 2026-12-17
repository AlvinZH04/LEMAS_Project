"""Figures from evaluate.py outputs.

python plots.py --eval runs/smallnet_v1/_eval_exact --lineage gs_exact --out figs/smallnet_gs_exact
"""
from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

T975 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262}
COLORS = {"base": "#555555", "comp": "#c0392b", "coop": "#2471a3", "mixed": "#00a888", "uniform": "#6a4ce2",
          "mix0.05": "#e59866", "mix0.1": "#d68910", "mix0.25": "#b9770e"}
LABELS = {"base": "Base", "comp": "Competitive", "coop": "Cooperative", "mixed": "Mixed (50/50)",
          "uniform": "Uniform-λ", "mix0.05": "5% coop", "mix0.1": "10% coop", "mix0.25": "25% coop"}
MAIN = ["base", "comp", "mixed", "coop", "uniform"]


def mean_ci(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return x.mean(), 0.0
    return x.mean(), T975.get(len(x), 1.96) * x.std(ddof=1) / np.sqrt(len(x))


def curve(df, cond, metric="S_C", partner="pool", subset="all", delta=False):
    d = df[(df.cond == cond) & (df.metric == metric) & (df.partner == partner) & (df.subset == subset)]
    lams = sorted(d.lam.unique())
    ms, hs = [], []
    for l in lams:
        x = d[np.isclose(d.lam, l)].set_index("seed").value
        if delta:
            b = df[(df.cond == "base") & (df.metric == metric) & (df.partner == partner) & (df.subset == subset)
                   & np.isclose(df.lam, l)].set_index("seed").value
            common = x.index.intersection(b.index)
            x = x[common] - b[common]
        m, h = mean_ci(x.values)
        ms.append(m)
        hs.append(h)
    return np.array(lams), np.array(ms), np.array(hs)


def diag_stat(game, p, q):
    """Headline self-play statistic per classic game (p, q = P(action 0) in seats 1 and 2)."""
    if game.startswith("bos"):
        return p * q + (1 - p) * (1 - q)  # P(coordinate on either equilibrium)
    if game == "pure_coord":
        return p * q  # P(payoff-dominant cell)
    return (p + q) / 2  # stag hunt: P(stag); PD: P(cooperate); matching pennies: P(action 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", required=True)
    ap.add_argument("--lineage", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    df = pd.read_csv(os.path.join(a.eval, "metrics.csv"))
    df = df[df.lineage == a.lineage]
    fp = pd.read_csv(os.path.join(a.eval, "fingerprints.csv"))
    fp = fp[fp.lineage == a.lineage]
    ref = pd.read_csv(os.path.join(a.eval, "references.csv"))
    dg = pd.read_csv(os.path.join(a.eval, "diagnostics.csv"))
    dg = dg[dg.lineage == a.lineage]
    conds = [c for c in MAIN if c in df.cond.unique()]
    title = a.title or a.lineage

    # Fig 1: S_C vs lambda (self-play and pool), with reference strategies
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, partner in zip(axes, ["self", "pool"]):
        for rn, ls in [("uniform", ":"), ("maximin", "--"), ("br_uniform", "-."), ("ne_select", (0, (1, 1)))]:
            r = ref[(ref.ref == rn) & (ref.lam > 0)]
            ax.plot(r.lam, r.S_C, ls=ls, color="#aaaaaa", lw=1, label=f"ref: {rn}")
        for c in conds:
            l, m, h = curve(df[df.lam > 0], c, partner=partner)
            if len(l) == 0:
                continue
            ax.plot(l, m, color=COLORS[c], lw=2, label=LABELS[c])
            ax.fill_between(l, m - h, m + h, color=COLORS[c], alpha=0.2, lw=0)
        ax.set_xlabel("evaluation λ (0 = zero-sum, 1 = shared reward)")
        ax.set_title(f"partner: {'self-play' if partner == 'self' else 'held-out learned pool'}")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("shared score $S_C$")
    axes[1].legend(fontsize=7, loc="lower right")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "fig1_SC_vs_lambda.png"), dpi=160)
    plt.close(fig)

    # Fig 2: delta vs base for each partner type
    partners = ["self", "pool", "uniform", "maximin", "welfare"]
    fig, axes = plt.subplots(1, len(partners), figsize=(16, 3.4), sharey=True)
    for ax, partner in zip(axes, partners):
        ax.axhline(0, color="k", lw=0.8)
        for c in [c for c in conds if c != "base"]:
            l, m, h = curve(df[df.lam > 0], c, partner=partner, delta=True)
            if len(l) == 0:
                continue
            ax.plot(l, m, color=COLORS[c], lw=2, label=LABELS[c])
            ax.fill_between(l, m - h, m + h, color=COLORS[c], alpha=0.2, lw=0)
        ax.set_title(f"vs {partner}")
        ax.set_xlabel("evaluation λ")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Δ $S_C$ vs own base (95% CI)")
    axes[-1].legend(fontsize=7)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "fig2_delta_vs_base.png"), dpi=160)
    plt.close(fig)

    # Fig 3: fingerprint on conflict games + maximin agreement
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for c in conds:
        f = fp[(fp.cond == c) & (fp.ref == "welfare") & (fp.subset == "conflict") & (fp.lam > 0)]
        f = f.rename(columns={"agree": "value"}).assign(metric="S_C", partner="pool", subset="all")
        l, m, h = curve(f, c)
        axes[0].plot(l, m, color=COLORS[c], lw=2, label=LABELS[c])
        axes[0].fill_between(l, m - h, m + h, color=COLORS[c], alpha=0.2, lw=0)
        f = fp[(fp.cond == c) & (fp.ref == "maximin_pure") & (fp.subset == "all")]
        f = f.rename(columns={"agree": "value"}).assign(metric="S_C", partner="pool", subset="all")
        l, m, h = curve(f, c)
        axes[1].plot(l, m, color=COLORS[c], lw=2, label=LABELS[c])
        axes[1].fill_between(l, m - h, m + h, color=COLORS[c], alpha=0.2, lw=0)
    axes[0].set_ylabel("P(welfare action)")
    axes[0].set_title("conflict games: maximin action ≠ welfare action")
    axes[1].set_ylabel("P(agree with pure maximin)")
    axes[1].set_title("all games")
    for ax in axes:
        ax.set_xlabel("evaluation λ")
        ax.grid(alpha=0.3)
    axes[1].legend(fontsize=7)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "fig3_fingerprints.png"), dpi=160)
    plt.close(fig)

    # Fig 4: cooperative fraction sweep
    fr = [("comp", 0.0), ("mix0.05", 0.05), ("mix0.1", 0.1), ("mix0.25", 0.25), ("mixed", 0.5), ("coop", 1.0)]
    fr = [(c, f) for c, f in fr if c in df.cond.unique()]
    if len(fr) >= 3:
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
        for lam, mk in [(0.5, "o"), (0.7, "s"), (1.0, "^")]:
            xs, ms, hs = [], [], []
            for c, f in fr:
                d = df[(df.cond == c) & (df.metric == "S_C") & (df.partner == "pool") & (df.subset == "all")
                       & np.isclose(df.lam, lam)].set_index("seed").value
                b = df[(df.cond == "base") & (df.metric == "S_C") & (df.partner == "pool") & (df.subset == "all")
                       & np.isclose(df.lam, lam)].set_index("seed").value
                common = d.index.intersection(b.index)
                m, h = mean_ci((d[common] - b[common]).values)
                xs.append(f)
                ms.append(m)
                hs.append(h)
            axes[0].errorbar(xs, ms, yerr=hs, marker=mk, capsize=3, label=f"λ={lam}")
        axes[0].axhline(0, color="k", lw=0.8)
        axes[0].set_xscale("symlog", linthresh=0.05)
        axes[0].set_xlabel("fraction of cooperative training games")
        axes[0].set_ylabel("Δ $S_C$ vs base (pool)")
        axes[0].legend(fontsize=8)
        xs, ms, hs = [], [], []
        for c, f in fr:
            d = df[(df.cond == c) & (df.metric == "dev_agent") & (df.partner == "self") & (df.subset == "all")
                   & np.isclose(df.lam, 0.0)].value
            m, h = mean_ci(d.values)
            xs.append(f)
            ms.append(m)
            hs.append(h)
        axes[1].errorbar(xs, ms, yerr=hs, marker="o", capsize=3, color="#c0392b")
        axes[1].set_xscale("symlog", linthresh=0.05)
        axes[1].set_xlabel("fraction of cooperative training games")
        axes[1].set_ylabel("exploitability at λ=0 (self-play)")
        for ax in axes:
            ax.grid(alpha=0.3)
        fig.suptitle(title)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, "fig4_coop_fraction.png"), dpi=160)
        plt.close(fig)

    # Fig 5: diagnostic games, P(action 0) averaged over seats
    games = list(dict.fromkeys(dg.game))
    fig, ax = plt.subplots(figsize=(12, 3.6))
    w = 0.8 / max(len(conds), 1)
    for i, c in enumerate(conds):
        ms, hs = [], []
        for g in games:
            d = dg[(dg.cond == c) & (dg.game == g)]
            m, h = mean_ci(diag_stat(g, d.p_act0_P1.values, d.p_act0_P2.values))
            ms.append(m)
            hs.append(h)
        ax.bar(np.arange(len(games)) + i * w, ms, w, yerr=hs, color=COLORS[c], label=LABELS[c], capsize=2)
    ax.set_xticks(np.arange(len(games)) + 0.4 - w / 2)
    ax.set_xticklabels(games, rotation=20, fontsize=8)
    ax.set_ylabel("self-play statistic")
    ax.legend(fontsize=7, ncol=5)
    ax.grid(alpha=0.3, axis="y")
    fig.suptitle(title + " — classic games: P(stag) | P(cooperate) | P(coordinate) | P((0,0)) | P(row 0)")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "fig5_diagnostics.png"), dpi=160)
    plt.close(fig)
    print("figures in", a.out)


if __name__ == "__main__":
    main()
