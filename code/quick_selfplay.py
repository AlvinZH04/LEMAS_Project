"""Self-play S_C and exploitability on the test set for every finished run (quick table)."""
import glob, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import games as G

root = sys.argv[1] if len(sys.argv) > 1 else "runs/llm_v1"
A, C = G.test_set()
LS = [0.0, 0.5, 0.7, 1.0]
print(f"{'run':40s} " + " ".join(f"S@{l:<4}" for l in LS) + "  expl@0  welf_fp@1")
for f in sorted(glob.glob(os.path.join(root, "*", "*", "s*.npz"))):
    d = np.load(f)
    lams = list(np.round(d["lambdas"], 3))
    out = []
    for l in LS:
        i = lams.index(l)
        out.append(G.shared_score(C, d["test_p"][i], d["test_q"][i]).mean())
    U1, U2 = G.payoffs(A, C, 0.0)
    g1, g2 = G.dev_gains(U1, U2, d["test_p"][0], d["test_q"][0])
    U1, U2 = G.payoffs(A, C, 1.0)
    wp, wq = G.reference_profiles(U1, U2, C)["welfare"]
    il = lams.index(1.0)
    fp = 0.5 * (np.mean(1 - np.abs(d["test_p"][il] - wp)) + np.mean(1 - np.abs(d["test_q"][il] - wq)))
    print(f"{os.path.relpath(f, root):40s} " + " ".join(f"{v:.3f} " for v in out) + f"  {np.mean(np.maximum(g1, g2)):.3f}   {fp:.3f}")
