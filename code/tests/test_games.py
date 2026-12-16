"""Checks closed forms in games.py against brute force. Run: python3 code/tests/test_games.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import games as G  # noqa: E402


def test_security_vs_grid():
    A, C = G.sample_pairs(3000, 1)
    for lam in (0.0, 0.3, 0.7, 1.0):
        U1, U2 = G.payoffs(A, C, lam)
        p = G.security_row(U1)
        grid = np.linspace(0, 1, 2001)
        vals = np.minimum(grid[None] * U1[:, 0, 0, None] + (1 - grid[None]) * U1[:, 1, 0, None],
                          grid[None] * U1[:, 0, 1, None] + (1 - grid[None]) * U1[:, 1, 1, None])
        vgrid = vals.max(1)
        vp = np.minimum(p * U1[:, 0, 0] + (1 - p) * U1[:, 1, 0], p * U1[:, 0, 1] + (1 - p) * U1[:, 1, 1])
        assert np.all(vp >= vgrid - 1e-3), "security value below grid optimum"


def test_ne_and_dev_gains():
    A, C = G.sample_pairs(3000, 2)
    for lam in (0.0, 0.5, 1.0):
        U1, U2 = G.payoffs(A, C, lam)
        ne = G.pure_ne_mask(U1, U2)
        for i in range(2):
            for j in range(2):
                p = np.full(len(U1), float(i == 0))
                q = np.full(len(U1), float(j == 0))
                d1, d2 = G.dev_gains(U1, U2, p, q)
                brute = (d1 <= 1e-12) & (d2 <= 1e-12)
                assert np.array_equal(brute, ne[:, i, j])
        pm, qm, ok = G.mixed_ne(U1, U2)
        d1, d2 = G.dev_gains(U1[ok], U2[ok], pm[ok], qm[ok])
        assert np.abs(d1).max() < 1e-9 and np.abs(d2).max() < 1e-9
        nne = ne.reshape(len(U1), -1).sum(1)
        # generic 2x2: interior NE iff 0 or 2 pure NE
        assert np.array_equal(ok, (nne == 0) | (nne == 2))
        if lam == 0.0:  # zero-sum: security strategies form an equilibrium
            mp, mq = G.maximin_profile(U1, U2)
            d1, d2 = G.dev_gains(U1, U2, mp, mq)
            assert max(d1.max(), d2.max()) < 1e-9


def test_shared_score_and_welfare():
    A, C = G.sample_pairs(3000, 3)
    for lam in (0.2, 1.0):
        U1, U2 = G.payoffs(A, C, lam)
        p, q = G.welfare_cell(U1, U2, C)
        s = G.shared_score(C, p, q)
        assert np.allclose(s, 1.0)
        r = np.random.default_rng(0)
        s2 = G.shared_score(C, r.uniform(size=len(C)), r.uniform(size=len(C)))
        assert s2.min() >= 0 and s2.max() <= 1


def test_views_and_symmetry():
    A, C = G.sample_pairs(500, 4)
    U1, U2 = G.payoffs(A, C, 0.4)
    (o1, x1), (o2, x2) = G.own_views(U1, U2)
    assert np.allclose(o2[:, 1, 0], U2[:, 0, 1]) and np.allclose(x2[:, 0, 1], U1[:, 1, 0])
    # player 2's security strategy computed from its own view equals maximin_profile's q
    _, q = G.maximin_profile(U1, U2)
    assert np.allclose(G.security_row(o2), q)


def test_classes():
    A, C = G.sample_pairs(5000, 5)
    U1, U2 = G.payoffs(A, C, 1.0)
    cls = G.classify(U1, U2)
    assert set(np.unique(cls)) <= {"unique_efficient", "pure_coord"}
    names, D1, D2 = G.diagnostic_games()
    dc = dict(zip(names, G.classify(D1, D2)))
    assert dc["stag_hunt_h3"] == "stag_hunt_like", dc
    assert dc["pd_T5"] == "pd_like", dc
    assert dc["bos_g2"] == "bos_like", dc
    assert dc["matching_pennies"] == "no_pure", dc


def test_agent_vs_partner_selfplay_identity():
    A, C = G.sample_pairs(200, 6)
    U1, U2 = G.payoffs(A, C, 0.6)
    r = np.random.default_rng(1)
    p, q = r.uniform(size=200), r.uniform(size=200)
    m = G.agent_vs_partner(U1, U2, C, p, q, p, q)
    direct = G.profile_metrics(U1, U2, C, p, q)
    assert np.allclose(m["S_C"], direct["S_C"])
    assert np.allclose(m["reward"], 0.5 * (direct["u1"] + direct["u2"]))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
