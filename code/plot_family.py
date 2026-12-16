"""Figure 0: strategic structure and reference-strategy S_C across the lambda family (200k random pairs)."""
import os
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import games as G

A, C = G.sample_pairs(200_000, 0)
lams = np.round(np.linspace(0, 1, 21), 2)
classes = ["no_pure", "unique_efficient", "pd_like", "pure_coord", "stag_hunt_like", "bos_like"]
share = {c: [] for c in classes}
refs = {r: [] for r in ["uniform", "maximin", "br_uniform", "ne_select", "welfare"]}
conflict = []
for lam in lams:
    U1, U2 = G.payoffs(A, C, lam)
    cl = G.classify(U1, U2)
    for c in classes:
        share[c].append(np.mean(cl == c))
    R = G.reference_profiles(U1, U2, C)
    for r in refs:
        refs[r].append(G.shared_score(C, *R[r]).mean())
    conflict.append(np.mean(R["maximin_pure"][0] != R["welfare"][0]))
fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
bottom = np.zeros(len(lams))
cols = ["#bbbbbb", "#7fb3d5", "#e59866", "#2471a3", "#229954", "#7d3c98"]
for c, col in zip(classes, cols):
    ax[0].fill_between(lams, bottom, bottom + share[c], color=col, label=c.replace("_", " "))
    bottom += np.array(share[c])
ax[0].set_xlabel("λ (0 = zero-sum, 1 = shared reward)"); ax[0].set_ylabel("share of games"); ax[0].set_ylim(0, 1)
ax[0].legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3); ax[0].set_title("strategic class (pure equilibria)")
names = {"uniform": "uniform random", "maximin": "both maximin (zero-sum play)", "br_uniform": "best response to uniform",
         "ne_select": "selected Nash equilibrium", "welfare": "welfare cell"}
for r, ls in zip(refs, [":", "--", "-.", "-", (0, (1, 1))]):
    ax[1].plot(lams[1:], refs[r][1:], ls=ls, lw=2, label=names[r])
ax[1].plot(lams[1:], conflict[1:], color="#c0392b", lw=1, alpha=.7, label="share: maximin ≠ welfare action")
ax[1].set_xlabel("λ"); ax[1].set_ylabel("$S_C$ (self-play) / share"); ax[1].set_title("reference strategies")
ax[1].legend(fontsize=7); ax[1].grid(alpha=.3)
fig.tight_layout(); os.makedirs("figs", exist_ok=True); fig.savefig("figs/fig0_game_family.png", dpi=160)
print("ok")
