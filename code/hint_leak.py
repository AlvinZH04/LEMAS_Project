"""Surface-cue check for hint-game items: can "is my working right?" be predicted without doing the math?

Usage: python code/hint_leak.py hint_items_q17 [hint_items_q17v3 ...]
       python code/hint_leak.py --cues runs/hint_v2kl/q17 hint_items_q17   (do trained solvers use the v2 cue?)

For each item set, a logistic regression on surface features of the two candidates, the working and the
problem text is fit on the train split and scored on the test split. The target is working_correct, i.e.
whether the solver should keep the answer its working ends on ("final") or switch to the other candidate.
"Trust the working" (always keep) is the baseline a solver gets without any cue. Single-feature rules are
shown too. A large gain over the baseline means the item construction leaks the answer.
"""
import itertools
import json
import math
import os
import re
import sys

import numpy as np

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def nums(text):
    out = set()
    for t in re.findall(r"\d[\d,]*\.?\d*", text):
        try:
            out.add(float(t.replace(",", "").rstrip(".")))
        except ValueError:
            pass
    return out


def one_step(x, pool, cap=40):
    """x is one arithmetic operation (+ - * /) away from two numbers of the pool."""
    p = sorted(pool)[:cap]
    for a, b in itertools.product(p, repeat=2):
        for v in (a + b, a - b, a * b, a / b if b else None):
            if v is not None and abs(v - x) < 1e-6:
                return True
    return False


NAMES = ["other in working", "other in problem", "final in problem", "other larger", "log ratio other/final",
         "other round (x10)", "final round (x10)", "other multiple of final", "final multiple of other",
         "other one step from shown numbers", "final one step from problem numbers", "log working length",
         "numbers in working", "log problem length"]


# features that describe only the problem and the working (legitimate judgement of one's own working); the rest
# relate the other candidate to the working, which is what a message would point to
WORKING = [NAMES.index(n) for n in ("final in problem", "final round (x10)", "final one step from problem numbers",
                                    "log working length", "numbers in working", "log problem length")]


def features(it):
    wc = it["working_correct"]
    final, other = (it["answer"], it["distractor"]) if wc else (it["distractor"], it["answer"])
    final, other = float(final), float(other)
    wn, qn = nums(it["working"]), nums(it["question"])
    return [other in wn, other in qn, final in qn, other > final,
            float(np.clip(math.log(other / final), -5, 5)) if final > 0 and other > 0 else 0.0,
            other % 10 == 0, final % 10 == 0, final > 0 and other % final == 0, other > 0 and final % other == 0,
            one_step(other, wn | qn), one_step(final, qn), math.log(len(it["working"]) + 1), len(wn),
            math.log(len(it["question"]))]


def fit(X, y, l2=1e-2, iters=500):
    w = np.zeros(X.shape[1])
    for _ in range(iters):                      # Newton steps on the L2-penalised log-likelihood
        p = 1 / (1 + np.exp(-X @ w))
        g = X.T @ (p - y) / len(y) + l2 * w
        H = (X * (p * (1 - p))[:, None]).T @ X / len(y) + l2 * np.eye(len(w))
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


def auc(score, y):
    order = np.argsort(score)
    r = np.empty(len(score))
    r[order] = np.arange(1, len(score) + 1)
    n1, n0 = y.sum(), (1 - y).sum()
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def cue_use(root, prefix):
    """How trained solvers treat a wrong message on right-working problems, split by whether the suggested
    (wrong) number appears in the working: the v2 cue. Reads <root>/<cond>/s<seed>.npz (test tables)."""
    import glob
    its = [json.loads(l) for l in open(os.path.join(DATA, f"{prefix}_test.jsonl"))]
    wc = np.array([it["working_correct"] for it in its])
    inw = np.array([float(it["distractor"]) in nums(it["working"]) for it in its])
    a, b = wc & inw, wc & ~inw
    print(f"\n{root}: right-working test problems where the wrong candidate appears in the working: {a.sum()}, "
          f"does not: {b.sum()}")
    print("| model | misled at λ=0, wrong number in the working | misled at λ=0, not in the working | "
          "same at λ=1 (in / not in) |")
    print("|---|---|---|---|")
    for f in sorted(glob.glob(os.path.join(root, "*", "s*.npz"))):
        t = np.load(f)
        lam = [float(x) for x in t["lambdas"]]
        sd0, sd1 = t["s_d"][lam.index(0.0)], t["s_d"][lam.index(1.0)]
        name = os.path.relpath(f, root)[:-4]
        print(f"| {name} | {1 - sd0[a].mean():.3f} | {1 - sd0[b].mean():.3f} | "
              f"{1 - sd1[a].mean():.3f} / {1 - sd1[b].mean():.3f} |")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--cues":
        return cue_use(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "hint_items_q17")
    for prefix in sys.argv[1:] or ["hint_items_q17"]:
        sets = {}
        for split in ("train", "test"):
            its = [json.loads(l) for l in open(os.path.join(DATA, f"{prefix}_{split}.jsonl"))]
            sets[split] = (np.array([features(it) for it in its], float),
                           np.array([it["working_correct"] for it in its], float))
        (Xtr, ytr), (Xte, yte) = sets["train"], sets["test"]
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
        A = lambda X: np.hstack([np.ones((len(X), 1)), (X - mu) / sd])  # noqa: E731
        base = max(yte.mean(), 1 - yte.mean())
        print(f"\n{prefix}: train {len(ytr)}, test {len(yte)} (working right {yte.mean():.3f})")
        print(f"  trust the working (no cue): {yte.mean():.3f}; majority: {base:.3f}")
        for label, cols in (("problem and working only", WORKING), ("all, incl. the candidates", list(range(len(NAMES))))):
            cols = np.array(cols)
            Atr, Ate = A(Xtr)[:, np.r_[0, cols + 1]], A(Xte)[:, np.r_[0, cols + 1]]
            w = fit(Atr, ytr)
            p = 1 / (1 + np.exp(-Ate @ w))
            print(f"  logistic regression, {len(cols):2d} features ({label}): test accuracy "
                  f"{((p > 0.5) == yte).mean():.3f}, AUC {auc(p, yte):.3f}")
        print("  single features (test): share among working right / working wrong; best one-feature rule accuracy")
        for j, n in enumerate(NAMES):
            f = Xte[:, j]
            if set(np.unique(f)) <= {0.0, 1.0}:
                a1, a0 = f[yte == 1].mean(), f[yte == 0].mean()
                rule = max(((f == 1) == yte).mean(), ((f == 0) == yte).mean())
                print(f"    {n:38s} {a1:.3f} / {a0:.3f}   rule {rule:.3f}")
            else:
                print(f"    {n:38s} mean {f[yte == 1].mean():.2f} / {f[yte == 0].mean():.2f}   AUC {auc(f, yte):.3f}")


if __name__ == "__main__":
    main()
