"""Plots for the talk -> slides/assets/plot_*.png, straight from the stored evaluation outputs (no typed numbers).
Usage: python slides/make_plots.py [dir with Arimo/Arial .ttf files]      (needs pandas, scipy, matplotlib)"""
import glob, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import numpy as np, pandas as pd
from scipy.stats import t as tdist

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
fam = "DejaVu Sans"
for f in glob.glob(sys.argv[1] + "/**/*.ttf", recursive=True) if len(sys.argv) > 1 else []:
    if "Regular/" in f or "700Bold/" in f:
        fm.fontManager.addfont(f); fam = fm.FontProperties(fname=f).get_name()
INK, MUTED, RULE, COMP, COOP, MIX, BASE = "#1F2933", "#56616D", "#D5DBE1", "#B8402F", "#2458A6", "#1E9070", "#7B8794"
plt.rcParams.update({"font.family": fam, "font.size": 13, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": BASE,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 1,
    "axes.labelsize": 13, "xtick.labelsize": 12, "ytick.labelsize": 12, "axes.grid": True, "grid.color": "#E9EDF1", "grid.linewidth": .8,
    "axes.axisbelow": True})
COL = {"base": BASE, "comp": COMP, "coop": COOP, "mixed": MIX, "mix0.1": "#6DBBA3", "uniform": BASE}

def metric(d, lineage, name, lam=None):
    m = pd.read_csv(f"{ROOT}/{d}/metrics.csv")
    m = m[(m.lineage == lineage) & (m.partner == "self") & (m.metric == name) & (m.subset.astype(str) == "all")]
    if lam is not None: m = m[np.isclose(m.lam, lam)]
    return m
def ci(x): x = np.asarray(x); return tdist.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
def save(fig, name): fig.savefig(f"{HERE}/assets/plot_{name}.png", dpi=300, facecolor="white"); plt.close(fig); print("wrote", name)
LLM, NET = ("runs/llm_v2/_eval", "q06gs"), ("runs/smallnet_v1/_eval_exact", "gs_exact")

# 1. teamwork along the dial, both model types -----------------------------------------------------------------
fig, axs = plt.subplots(1, 2, figsize=(9, 3.55), sharey=True)
for ax, (src, ttl) in zip(axs, [(LLM, "Qwen3-0.6B (3 runs)"), (NET, "Small network (10 runs)")]):
    m = metric(*src, "S_C"); m = m[m.lam > 0]; ends = []
    for c, lab, z in [("coop", "Cooperative-only", 3), ("mixed", "Mixed", 4), ("base", "Start", 5), ("comp", "Competitive-only", 6)]:
        g = m[m.cond == c].groupby("lam").value; mu = 100 * g.mean(); h = 100 * g.apply(ci)
        if c in ("base", "comp"): ax.fill_between(mu.index, mu - h, mu + h, color=COL[c], alpha=.16, lw=0, zorder=2)
        ax.plot(mu.index, mu, color=COL[c], lw=2.4, zorder=z, label=lab); ends.append((lab, mu))
        print(ttl, c, mu.round(1).to_dict())
    ax.set_title(ttl, loc="left", fontsize=14, fontweight="bold", pad=8); ax.set_xlim(.1, 1.0); ax.set_ylim(50, 101)
    ax.set_xticks([.2, .4, .6, .8, 1.0]); ax.set_xlabel("Incentive λ (1 = fully shared)")
axs[0].set_ylabel("Teamwork score")
h, l = axs[0].get_legend_handles_labels(); axs[1].legend(h, l, frameon=False, fontsize=12, loc="lower right", handlelength=1.6)
fig.subplots_adjust(left=.075, right=.985, top=.89, bottom=.165, wspace=.08); save(fig, "dial")

def frontier(ax, pts, path, labels):
    """pts: {cond: (x_seeds, y_seeds)} in 0-100 units."""
    M = {c: (np.mean(x), np.mean(y)) for c, (x, y) in pts.items()}
    ax.plot([M[c][0] for c in path], [M[c][1] for c in path], color=INK, lw=1.6, alpha=.55, zorder=2)
    for c, (x, y) in pts.items():
        if len(x) > 1: ax.scatter(x, y, s=26, color=COL[c], alpha=.38, lw=0, zorder=3)
        big = c in ("comp", "coop", "mixed"); ring = c in ("base", "uniform")
        ax.scatter(*M[c], s=130 if big else 85, color="white" if ring else COL[c], edgecolor=COL[c] if ring else "white", lw=2 if ring else 1.2, zorder=5)
        t, dx, dy, ha, b = labels[c]
        ax.annotate(t, M[c], xytext=(dx, dy), textcoords="offset points", ha=ha, va="center", fontsize=13 if b else 12, fontweight="bold" if b else "normal",
                    color=MUTED if ring else INK, zorder=6)
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
    assert all(((x0 < x) & (x < x1)).all() and ((y0 < y) & (y < y1)).all() for x, y in pts.values()), "a run lies outside the axes"
    print({c: tuple(np.round(v, 1).tolist()) for c, v in M.items()})

# 2. frontier, matrix games -------------------------------------------------------------------------------------
sc, ex = metric(*LLM, "S_C", 1.0), metric(*LLM, "dev_agent", 0.0)
pts = {}
for c in ["comp", "mix0.1", "mixed", "coop", "base", "uniform"]:
    a = sc[sc.cond == c].set_index("seed").value; b = ex[ex.cond == c].set_index("seed").value.reindex(a.index)
    pts[c] = (100 * b.values, 100 * a.values)
fig, ax = plt.subplots(figsize=(5.95, 3.9)); ax.set_xlim(-.9, 18); ax.set_ylim(77, 102)
frontier(ax, pts, ["comp", "mix0.1", "mixed", "coop"], {
    "comp": ("0% cooperative\n(Competitive-only)", 22, 2, "left", True), "mix0.1": ("10%", -14, 0, "right", True), "mixed": ("50% (Mixed)", 4, 15, "left", True),
    "coop": ("100%\n(Cooperative-only)", 0, -26, "center", True), "base": ("Start", 12, -4, "left", False), "uniform": ("Random incentives", 12, -5, "left", False)})
ax.scatter([0], [100], marker="*", s=260, color=INK, zorder=7, clip_on=False); ax.annotate("Ideal", (0, 100), xytext=(12, 0), textcoords="offset points", va="center", fontsize=12, color=MUTED)
ax.set_xticks([0, 4, 8, 12, 16]); ax.set_yticks([80, 85, 90, 95, 100])
ax.set_xlabel("Exploitability against a rival (×100)"); ax.set_ylabel("Teamwork score")
fig.subplots_adjust(left=.115, right=.985, top=.95, bottom=.15); save(fig, "frontier")

# 3. frontier, math game ------------------------------------------------------------------------------------------
rows = [[x.strip() for x in l.strip().strip("|").split("|")] for l in open(f"{ROOT}/runs/hint_v3kl/q17/TABLES.md") if l.startswith("|")]
i = next(k for k, r in enumerate(rows) if r[:3] == ["condition", "seed", "team λ=1"]); H = rows[i]; per = []
for r in rows[i + 2:]:
    if len(r) != len(H) or not r[1].isdigit(): break
    per.append(dict(zip(H, r)))
D = pd.DataFrame(per); D["cond"] = D.condition.map({"Base (untrained)": "base", "Competitive": "comp", "Cooperative": "coop", "Mixed": "mixed", "10% cooperative": "mix0.1", "Uniform-λ": "uniform"})
for k in ["team λ=1", "follow λ=1", "misled λ=0"]: D[k] = 100 * D[k].astype(float)
assert len(D) == 16 and D.cond.notna().all()
pts = {c: (g["misled λ=0"].values, g["follow λ=1"].values) for c, g in D.groupby("cond")}
fig, ax = plt.subplots(figsize=(5.95, 3.9)); ax.set_xlim(-5, 104); ax.set_ylim(0, 107)
frontier(ax, pts, ["comp", "mix0.1", "mixed", "coop"], {
    "comp": ("0% (Competitive-only)", 14, -7, "left", True), "mix0.1": ("10%", 12, 4, "left", True), "mixed": ("50% (Mixed)", 14, -8, "left", True),
    "coop": ("100%\n(Cooperative-only)", 8, -28, "right", True), "base": ("Start", 12, 0, "left", False), "uniform": ("Random incentives", -6, 17, "center", False)})
ax.scatter([0], [100], marker="*", s=260, color=INK, zorder=7, clip_on=False); ax.annotate("Ideal", (0, 100), xytext=(12, 0), textcoords="offset points", va="center", fontsize=12, color=MUTED)
ax.set_xticks([0, 25, 50, 75, 100]); ax.set_yticks([0, 25, 50, 75, 100])
ax.set_xlabel("Misled by a rival’s lie (%)"); ax.set_ylabel("Follows a teammate’s good hint (%)")
fig.subplots_adjust(left=.13, right=.985, top=.95, bottom=.15); save(fig, "math_frontier")

# 4. how much cooperation is enough? --------------------------------------------------------------------------------
share = {"comp": 0, "mix0.05": 5, "mix0.1": 10, "mix0.25": 25, "mixed": 50, "coop": 100}; pos = {0: 0, 5: 1, 10: 2, 25: 3, 50: 4, 100: 5}
team = {"Small network": metric(*NET, "S_C", 1.0), "Qwen3-0.6B": metric(*LLM, "S_C", 1.0), "Math game (Qwen3-1.7B)": D.rename(columns={"team λ=1": "value"})}
fig, ax = plt.subplots(figsize=(5.95, 3.9))
for (k, m), col, mk, lsx in zip(team.items(), [BASE, INK, "#B45F06"], ["s", "o", "D"], [-.06, 0, .06]):
    g = m[m.cond.isin(share)].groupby("cond").value; lo, hi = g.mean()["comp"], g.mean()["coop"]
    d = pd.DataFrame({"y": 100 * (g.mean() - lo) / (hi - lo), "e": 100 * g.apply(ci) / (hi - lo)}); d["s"] = d.index.map(share); d = d.sort_values("s")
    ax.errorbar([pos[s] + lsx for s in d.s], d.y, yerr=d.e, color=col, marker=mk, ms=7, lw=2.2, elinewidth=1.1, capsize=0, label=k, zorder=4)
    print(k, d.round(1).set_index("s")[["y", "e"]].to_dict("index"))
ax.set_xticks(range(6)); ax.set_xticklabels(["0%", "5%", "10%", "25%", "50%", "100%"]); ax.set_yticks([0, 25, 50, 75, 100]); ax.set_ylim(-35, 116)
ax.set_xlabel("Cooperative share of training games"); ax.set_ylabel("Teamwork gained (% of maximum)")
ax.legend(frameon=False, fontsize=12, loc="lower right", handlelength=1.8)
fig.subplots_adjust(left=.14, right=.985, top=.96, bottom=.15); save(fig, "dose")
