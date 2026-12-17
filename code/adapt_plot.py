"""Figure for the LLM adaptation follow-up: monitor curves of the v2 endpoints fine-tuned 100 steps.

Usage: .venv-analysis/bin/python code/adapt_plot.py [runs/llm_adapt/q06gs] [figs/llm_adapt]
Lines are means over seeds 0-2; bands span the seeds (min to max).
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plots import COLORS, LABELS  # noqa: E402

INITS = ["base", "comp", "mixed", "coop"]
NAMES = {"base": "Base", "comp": "Competitive", "mixed": "Mixed", "coop": "Cooperative"}


def curves(root, init, target, key):
    out = []
    for s in (0, 1, 2):
        c = json.load(open(os.path.join(root, f"{init}_to{target}", f"s{s}.json")))["curve"]
        out.append([x[key] for x in c])
    return np.array(out)


def panel(ax, root, target, key, label_ends=False):
    steps = np.arange(0, 101, 10)
    ends = []
    for i in INITS:
        x = curves(root, i, target, key)
        ax.fill_between(steps, x.min(0), x.max(0), color=COLORS[i], alpha=0.15, lw=0)
        ax.plot(steps, x.mean(0), color=COLORS[i], lw=2, label=NAMES[i])
        ends.append((x.mean(0)[-1], i))
    if label_ends:
        for y, i in ends:
            ax.annotate(NAMES[i], (100, y), xytext=(6, 0), textcoords="offset points", va="center",
                        fontsize=9, color="#333333")
    ax.set_xlim(0, 100)
    ax.set_xlabel("fine-tuning step")
    ax.grid(alpha=0.3, lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "runs/llm_adapt/q06gs"
    out = sys.argv[2] if len(sys.argv) > 2 else "figs/llm_adapt"
    os.makedirs(out, exist_ok=True)
    fig = plt.figure(figsize=(15, 4.2))
    gs = fig.add_gridspec(1, 3, wspace=0.62)
    a = fig.add_subplot(gs[0])
    b = fig.add_subplot(gs[1], sharey=a)
    c = fig.add_subplot(gs[2])
    panel(a, root, "1.0", "S_C@1.0")
    a.set_title("(a) fine-tuned toward λ = 1", loc="left", fontsize=11)
    a.set_ylabel("shared score $S_C$ at λ = 1")
    panel(b, root, "0.0", "S_C@1.0", label_ends=True)
    b.set_title("(b) fine-tuned toward λ = 0", loc="left", fontsize=11)
    panel(c, root, "1.0", "exploit@0.0")
    c.set_title("(c) fine-tuned toward λ = 1", loc="left", fontsize=11)
    c.set_ylabel("exploitability at λ = 0")
    c.set_ylim(bottom=0)
    h, l = a.get_legend_handles_labels()
    fig.legend(h, [f"start: {x}" for x in l], loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.text(0.5, -0.06, "Qwen3-0.6B, GS lineage. Each start is a v2 endpoint (400 steps); lines: mean of 3 seeds, "
             "bands: range over seeds. Training monitor: 200 validation games, 2 presentations.",
             ha="center", fontsize=9, color="#555555")
    f = os.path.join(out, "fig_adapt_curves.png")
    fig.savefig(f, dpi=150, bbox_inches="tight")
    print(f)


if __name__ == "__main__":
    main()
