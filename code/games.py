"""2x2 lambda-family games, reference strategies, and exact metrics.

Conventions
-----------
* A game is a pair of payoff arrays U1, U2 of shape (n, 2, 2), indexed [a1, a2]
  (a1 = row = player 1's action, a2 = column = player 2's action).
* A (possibly mixed) strategy profile is (p, q): p = P(player 1 plays row 0),
  q = P(player 2 plays column 0); both arrays of shape (n,).
* Family (Overleaf Eq. 2): U1 = (1-lam) A + lam C, U2 = -(1-lam) A + lam C.
* Own-perspective view: player 1 sees (own=U1, other=U2); player 2 sees
  (own=U2^T, other=U1^T), so rows are always "my actions".
"""
from __future__ import annotations

import numpy as np

LAMBDAS = np.round(np.linspace(0.0, 1.0, 11), 2)
TEST_SEED = 20261216
VAL_SEED = 20261217
N_TEST = 1000
N_VAL = 1000


# ----------------------------------------------------------------------------- generation
def sample_pairs(n: int, seed: int):
    rng = np.random.default_rng(seed)
    A = rng.uniform(-1.0, 1.0, (n, 2, 2))
    C = rng.uniform(-1.0, 1.0, (n, 2, 2))
    return A, C


def test_set():
    return sample_pairs(N_TEST, TEST_SEED)


def val_set():
    return sample_pairs(N_VAL, VAL_SEED)


def payoffs(A, C, lam):
    lam = np.asarray(lam, dtype=float)
    if lam.ndim == 1:
        lam = lam[:, None, None]
    U1 = (1.0 - lam) * A + lam * C
    U2 = -(1.0 - lam) * A + lam * C
    return U1, U2


def own_views(U1, U2):
    """Return (own, other) arrays for player 1 and player 2, each (n,2,2)."""
    p1 = (U1, U2)
    p2 = (np.transpose(U2, (0, 2, 1)), np.transpose(U1, (0, 2, 1)))
    return p1, p2


# ----------------------------------------------------------------------------- expectations
def expect(U, p, q):
    return (p * q * U[:, 0, 0] + p * (1 - q) * U[:, 0, 1]
            + (1 - p) * q * U[:, 1, 0] + (1 - p) * (1 - q) * U[:, 1, 1])


def dev_gains(U1, U2, p, q):
    """One-shot deviation gains (Overleaf Eq. 1) for both players."""
    one, zero = np.ones_like(p), np.zeros_like(p)
    u1, u2 = expect(U1, p, q), expect(U2, p, q)
    b1 = np.maximum(expect(U1, one, q), expect(U1, zero, q))
    b2 = np.maximum(expect(U2, p, one), expect(U2, p, zero))
    return b1 - u1, b2 - u2


def shared_score(C, p, q):
    """Normalized shared-component score S_C (Overleaf Eq. 3)."""
    flat = C.reshape(len(C), -1)
    lo, hi = flat.min(1), flat.max(1)
    return (expect(C, p, q) - lo) / (hi - lo)


# ----------------------------------------------------------------------------- reference strategies
def security_row(U):
    """Mixed maximin (security) strategy of the row player of U: returns P(row 0)."""
    n = len(U)
    d = U[:, 0, 0] - U[:, 1, 0] - U[:, 0, 1] + U[:, 1, 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        px = (U[:, 1, 1] - U[:, 1, 0]) / d
    px = np.where(np.isfinite(px) & (px > 0) & (px < 1), px, 0.0)
    best_p, best_v = None, None
    for p in (np.zeros(n), np.ones(n), px):
        v = np.minimum(p * U[:, 0, 0] + (1 - p) * U[:, 1, 0], p * U[:, 0, 1] + (1 - p) * U[:, 1, 1])
        if best_v is None:
            best_p, best_v = p.copy(), v
        else:
            m = v > best_v + 1e-12
            best_p[m] = p[m]
            best_v = np.where(m, v, best_v)
    return best_p


def maximin_profile(U1, U2):
    return security_row(U1), security_row(np.transpose(U2, (0, 2, 1)))


def maximin_pure(U1, U2):
    """Pure maximin: own action with the best worst case. Returns (p, q) in {0,1}."""
    p = (U1[:, 0, :].min(1) >= U1[:, 1, :].min(1)).astype(float)
    q = (U2[:, :, 0].min(1) >= U2[:, :, 1].min(1)).astype(float)
    return p, q


def br_uniform(U1, U2):
    p = (U1[:, 0, :].mean(1) >= U1[:, 1, :].mean(1)).astype(float)
    q = (U2[:, :, 0].mean(1) >= U2[:, :, 1].mean(1)).astype(float)
    return p, q


def maximax(U1, U2):
    p = (U1[:, 0, :].max(1) >= U1[:, 1, :].max(1)).astype(float)
    q = (U2[:, :, 0].max(1) >= U2[:, :, 1].max(1)).astype(float)
    return p, q


def welfare_cell(U1, U2, C=None):
    """Each player's action in the welfare-maximizing joint cell (ties broken by C)."""
    W = U1 + U2
    if C is not None:
        W = W + 1e-6 * C
    k = W.reshape(len(W), -1).argmax(1)
    return (k // 2 == 0).astype(float), (k % 2 == 0).astype(float)


def pure_ne_mask(U1, U2):
    n = len(U1)
    ne = np.zeros((n, 2, 2), bool)
    for i in range(2):
        for j in range(2):
            ne[:, i, j] = (U1[:, i, j] >= U1[:, 1 - i, j]) & (U2[:, i, j] >= U2[:, i, 1 - j])
    return ne


def mixed_ne(U1, U2):
    d2 = U2[:, 0, 0] - U2[:, 1, 0] - U2[:, 0, 1] + U2[:, 1, 1]
    d1 = U1[:, 0, 0] - U1[:, 0, 1] - U1[:, 1, 0] + U1[:, 1, 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        p = (U2[:, 1, 1] - U2[:, 1, 0]) / d2
        q = (U1[:, 1, 1] - U1[:, 0, 1]) / d1
    ok = np.isfinite(p) & np.isfinite(q) & (p > 0) & (p < 1) & (q > 0) & (q < 1)
    return np.where(ok, p, 0.5), np.where(ok, q, 0.5), ok


def ne_select(U1, U2):
    """Selected equilibrium: unique NE if unique; welfare-best pure NE if two; mixed if none pure."""
    ne = pure_ne_mask(U1, U2)
    n = len(U1)
    W = (U1 + U2).reshape(n, -1)
    Wm = np.where(ne.reshape(n, -1), W, -np.inf)
    k = Wm.argmax(1)
    p = (k // 2 == 0).astype(float)
    q = (k % 2 == 0).astype(float)
    pm, qm, ok = mixed_ne(U1, U2)
    nopure = ne.reshape(n, -1).sum(1) == 0
    p = np.where(nopure, pm, p)
    q = np.where(nopure, qm, q)
    return p, q, nopure


def reference_profiles(U1, U2, C=None):
    mm_p, mm_q = maximin_profile(U1, U2)
    ne_p, ne_q, _ = ne_select(U1, U2)
    return {
        "uniform": (np.full(len(U1), 0.5), np.full(len(U1), 0.5)),
        "maximin": (mm_p, mm_q),
        "maximin_pure": maximin_pure(U1, U2),
        "br_uniform": br_uniform(U1, U2),
        "maximax": maximax(U1, U2),
        "welfare": welfare_cell(U1, U2, C),
        "ne_select": (ne_p, ne_q),
    }


# ----------------------------------------------------------------------------- classification
def classify(U1, U2):
    """Strategic class per game: no_pure, unique_efficient, pd_like, pure_coord, stag_hunt_like, bos_like."""
    n = len(U1)
    ne = pure_ne_mask(U1, U2)
    nne = ne.reshape(n, -1).sum(1)
    f1, f2 = U1.reshape(n, -1), U2.reshape(n, -1)
    out = np.empty(n, dtype=object)
    out[nne == 0] = "no_pure"
    idx1 = np.where(nne == 1)[0]
    if len(idx1):
        k = ne[idx1].reshape(len(idx1), -1).argmax(1)
        r = np.arange(len(idx1))
        dom = (f1[idx1] > f1[idx1][r, k][:, None]) & (f2[idx1] > f2[idx1][r, k][:, None])
        out[idx1] = np.where(dom.any(1), "pd_like", "unique_efficient")
    idx2 = np.where(nne == 2)[0]
    if len(idx2):
        cells = np.argsort(-ne[idx2].reshape(len(idx2), -1).astype(int), axis=1, kind="stable")[:, :2]
        a, b = cells[:, 0], cells[:, 1]
        r = np.arange(len(idx2))
        g1, g2 = f1[idx2], f2[idx2]
        agree = np.sign(g1[r, a] - g1[r, b]) == np.sign(g2[r, a] - g2[r, b])
        u1, u2 = U1[idx2], U2[idx2]

        def dloss(c):
            i, j = c // 2, c % 2
            return (u1[r, i, j] - u1[r, 1 - i, j]) * (u2[r, i, j] - u2[r, i, 1 - j])

        pdom = np.where(g1[r, a] > g1[r, b], a, b)
        other = np.where(pdom == a, b, a)
        risk_other = dloss(other) > dloss(pdom)
        lab = np.where(~agree, "bos_like", np.where(risk_other, "stag_hunt_like", "pure_coord"))
        out[idx2] = lab
    return out


# ----------------------------------------------------------------------------- diagnostic games
def diagnostic_games():
    """Named classic games, rescaled to [-1, 1] by one common affine map per game.

    Action 0 is the cooperative/'risky' action (Stag, Cooperate, Opera-for-P1)."""
    games = {}

    def add(name, t1, t2):
        t1, t2 = np.asarray(t1, float), np.asarray(t2, float)
        lo, hi = min(t1.min(), t2.min()), max(t1.max(), t2.max())
        s = lambda t: 2 * (t - lo) / (hi - lo) - 1
        games[name] = (s(t1), s(t2))

    for h in (1, 2, 3):  # Stag Hunt: stag-stag 4; hare safe payoff h (more tempting as h grows)
        add(f"stag_hunt_h{h}", [[4, 0], [h + 0.0, h]], [[4, h + 0.0], [0, h]])
    for t in (4, 5, 7):  # Prisoner's Dilemma: R=3, S=0, T=t, P=1
        add(f"pd_T{t}", [[3, 0], [t, 1]], [[3, t], [0, 1]])
    for g in (2, 3):  # Battle of the Sexes: P1 prefers (0,0), P2 prefers (1,1)
        add(f"bos_g{g}", [[g, 0], [0, 1]], [[1, 0], [0, g]])
    add("pure_coord", [[2, 0], [0, 1]], [[2, 0], [0, 1]])
    add("matching_pennies", [[1, -1], [-1, 1]], [[-1, 1], [1, -1]])
    names = list(games)
    U1 = np.stack([games[k][0] for k in names])
    U2 = np.stack([games[k][1] for k in names])
    return names, U1, U2


# ----------------------------------------------------------------------------- evaluation
def profile_metrics(U1, U2, C, p, q):
    d1, d2 = dev_gains(U1, U2, p, q)
    m = {
        "u1": expect(U1, p, q),
        "u2": expect(U2, p, q),
        "d1": d1,
        "d2": d2,
    }
    if C is not None:
        m["S_C"] = shared_score(C, p, q)
    return m


def agent_vs_partner(U1, U2, C, agent_p, agent_q, partner_p, partner_q):
    """Agent's averaged metrics over both seats against a partner.

    agent_p: agent's P(row 0) when seated as player 1; agent_q: P(col 0) as player 2.
    Returns per-game arrays (averaged over the two seats)."""
    a1 = profile_metrics(U1, U2, C, agent_p, partner_q)  # agent = P1
    a2 = profile_metrics(U1, U2, C, partner_p, agent_q)  # agent = P2
    out = {
        "reward": 0.5 * (a1["u1"] + a2["u2"]),
        "dev_agent": 0.5 * (a1["d1"] + a2["d2"]),
        "dev_partner": 0.5 * (a1["d2"] + a2["d1"]),
        "welfare": 0.5 * (a1["u1"] + a1["u2"] + a2["u1"] + a2["u2"]),
    }
    if C is not None:
        out["S_C"] = 0.5 * (a1["S_C"] + a2["S_C"])
    return out
