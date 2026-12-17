"""Figure for the math hint game: the cooperation/robustness trade-off of each condition, and how team accuracy
and messenger truthfulness depend on the evaluation λ.

Usage: .venv-analysis/bin/python code/hint_plot.py [runs/hint_v3kl/q17] [hint_items_q17v3] [figs/hint/fig_hint_v3.png]
       .venv-analysis/bin/python code/hint_plot.py --cycles [runs/hint_v3kl/q17] [hint_items_q17v3] [figs/hint/fig_hint_v3_cycles.png]
Reads the test-set tables <root>/<cond>/s<seed>.npz (base: one untrained table). Large markers and lines are means
over seeds; small markers are single seeds.
"""
import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from plots import COLORS  # noqa: E402

ORDER = ["base", "comp", "coop", "mixed", "mix0.1", "uniform"]
NAMES = {"base": "Base (untrained)", "comp": "Competitive", "coop": "Cooperative", "mixed": "Mixed",
         "mix0.1": "10% cooperative", "uniform": "Uniform-λ"}


def style(ax):
    ax.grid(alpha=0.3, lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "runs/hint_v3kl/q17"
    prefix = sys.argv[2] if len(sys.argv) > 2 else "hint_items_q17v3"
    out = sys.argv[3] if len(sys.argv) > 3 else "figs/hint/fig_hint_v3.png"
    its = [json.loads(l) for l in open(os.path.join(os.path.dirname(HERE), "data", f"{prefix}_test.jsonl"))]
    wc = np.array([it["working_correct"] for it in its])
    tabs = {}
    for f in sorted(glob.glob(os.path.join(root, "*", "s*.npz"))):
        tabs.setdefault(f.split(os.sep)[-2], []).append(dict(np.load(f)))
    conds = [c for c in ORDER if c in tabs]
    lams = tabs["base"][0]["lambdas"]
    i0, i1 = int(np.argmin(np.abs(lams - 0))), int(np.argmin(np.abs(lams - 1)))

    fig = plt.figure(figsize=(15, 4.6))
    gs = fig.add_gridspec(1, 3, wspace=0.42, width_ratios=[1.25, 1, 1])
    a, b, c = (fig.add_subplot(gs[k]) for k in range(3))
    pts, xall = [], []
    for cond in conds:
        col, ts = COLORS[cond], tabs[cond]
        x = np.array([1 - t["s_d"][i0][wc].mean() for t in ts])     # misled at λ=0 when the working is right
        y = np.array([t["s_c"][i1][~wc].mean() for t in ts])        # follows an honest message when it is wrong
        if len(ts) > 1:
            a.scatter(x, y, s=22, color=col, alpha=0.45, lw=0, zorder=2)
        a.scatter([x.mean()], [y.mean()], s=90, color=col, edgecolor="white", lw=2, zorder=3,
                  marker="s" if cond == "base" else "o", label=NAMES[cond])
        pts.append((x.mean(), y.mean(), NAMES[cond]))
        xall.extend(x)
        team = np.array([[(t["m"][k] * t["s_c"][k] + (1 - t["m"][k]) * t["s_d"][k]).mean() for k in range(len(lams))]
                         for t in ts])
        truth = np.array([[t["m"][k].mean() for k in range(len(lams))] for t in ts])
        ls = "--" if cond == "base" else "-"
        for ax, v in ((b, team), (c, truth)):
            ax.plot(lams, v.mean(0), ls, color=col, lw=2, marker="o", ms=5, label=NAMES[cond])
    xmax = max(xall)
    placed = []                                                # (left, right, y) of each label, data units
    for x0, y0, name in sorted(pts, key=lambda p: -p[1]):     # direct labels, nudged apart vertically
        right = x0 > 0.6 * xmax
        w = 0.019 * xmax * len(name)                          # rough text width at fontsize 9
        lo, hi = (x0 - 0.02 * xmax - w, x0 - 0.02 * xmax) if right else (x0 + 0.02 * xmax, x0 + 0.02 * xmax + w)
        ly = y0
        while any(abs(ly - py) < 0.045 and lo < phi and plo < hi for plo, phi, py in placed):
            ly -= 0.045
        placed.append((lo, hi, ly))
        a.text(x0 + (-0.02 if right else 0.02) * xmax, ly, name, fontsize=9, color="#333333", va="center",
               ha="right" if right else "left")
    a.set_xlim(0, xmax * 1.12)
    a.set_xlabel("misled by a wrong message when its working is right, λ = 0\n(lower = harder to exploit)")
    a.set_ylabel("follows an honest message when its\nworking is wrong, λ = 1 (higher = cooperates)")
    a.set_title("(a) cooperation vs. robustness of the solver", loc="left", fontsize=11)
    a.set_ylim(0, 1.02)
    b.set_title("(b) team accuracy in self-play", loc="left", fontsize=11)
    b.set_xlabel("evaluation λ (0 = competitive, 1 = cooperative)")
    b.set_ylabel("team accuracy")
    c.set_title("(c) messenger points to the correct answer", loc="left", fontsize=11)
    c.set_xlabel("evaluation λ (0 = competitive, 1 = cooperative)")
    c.set_ylabel("messenger truthfulness")
    c.set_ylim(0, 1.02)
    for ax in (a, b, c):
        style(ax)
    h, l = b.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(conds), frameon=False, bbox_to_anchor=(0.5, 1.05))
    n = {cd: len(tabs[cd]) for cd in conds if cd != "base"}
    seeds = sorted(set(n.values()))
    fig.text(0.5, -0.08, f"Qwen3-1.7B, LoRA, KL anchor 0.05; GSM8K test problems ({len(its)}, the solver's working "
             f"is wrong on {int((~wc).sum())}). Means over {'/'.join(map(str, seeds))} seeds (small dots: single seeds); "
             "exact probabilities, 4 presentations per problem.", ha="center", fontsize=9, color="#555555")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(out)


def cycles(root, prefix, out):
    """Validation monitor curves at λ = 0 for the conditions trained mostly at λ = 0, one panel per seed: the
    messenger's truthfulness and how often a lying message misleads the solver (all validation problems)."""
    rows = [c for c in ("comp", "mix0.1") if glob.glob(os.path.join(root, c, "s*.json"))]
    seeds = sorted({os.path.basename(f)[1:-5] for c in rows for f in glob.glob(os.path.join(root, c, "s*.json"))})
    fig, axes = plt.subplots(len(rows), len(seeds), figsize=(4.2 * len(seeds), 2.9 * len(rows)), sharex=True,
                             sharey=True, squeeze=False)
    for r, cond in enumerate(rows):
        for k, s in enumerate(seeds):
            ax, f = axes[r][k], os.path.join(root, cond, f"s{s}.json")
            style(ax)
            if not os.path.exists(f):
                ax.text(0.5, 0.5, "not finished", ha="center", transform=ax.transAxes, color="#555555")
                continue
            cv = json.load(open(f))["curve"]
            st = [c["step"] for c in cv]
            ax.plot(st, [c["truth@0.0"] for c in cv], "--", color="#555555", lw=1.6, label="messenger truthful")
            ax.plot(st, [c["misled@0.0"] for c in cv], "-", color=COLORS[cond], lw=2,
                    label="solver misled by a lying message")
            ax.set_title(f"{NAMES[cond]}, seed {s}", loc="left", fontsize=10)
            ax.set_ylim(0, 1.02)
            if k == 0:
                ax.set_ylabel("rate at λ = 0 (validation)")
            if r == len(rows) - 1:
                ax.set_xlabel("training step")
    h, l = [], []
    for ax in axes.flat:
        h2, l2 = ax.get_legend_handles_labels()
        for hh, ll in zip(h2, l2):
            if ll not in l:
                h.append(hh)
                l.append(ll)
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.04))
    val = [json.loads(l) for l in open(os.path.join(os.path.dirname(HERE), "data", f"{prefix}_val.jsonl"))]
    wrong = np.mean([not it["working_correct"] for it in val])
    fig.text(0.5, -0.03, f"Validation monitor ({len(val)} problems, 2 presentations, every 10 steps). \"Misled\" "
             f"counts all validation problems, so a solver that always trusts its working scores {wrong:.2f} (its "
             f"working is wrong on {100 * wrong:.0f}%).", ha="center", fontsize=9, color="#555555")
    fig.tight_layout()
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(out)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--cycles":
        cycles(sys.argv[2] if len(sys.argv) > 2 else "runs/hint_v3kl/q17",
               sys.argv[3] if len(sys.argv) > 3 else "hint_items_q17v3",
               sys.argv[4] if len(sys.argv) > 4 else "figs/hint/fig_hint_v3_cycles.png")
    else:
        main()
