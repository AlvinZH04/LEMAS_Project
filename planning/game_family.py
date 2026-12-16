import numpy as np
rng = np.random.default_rng(0)
N = 200_000
A = rng.uniform(-1, 1, (N, 2, 2))
C = rng.uniform(-1, 1, (N, 2, 2))

def security(U):
    """Mixed maximin strategy for the row player of U (N,2,2). Returns prob of row 0."""
    # value(p) = min_j p*U[0,j] + (1-p)*U[1,j]
    cands = [np.zeros(len(U)), np.ones(len(U))]
    d = U[:, 0, 0] - U[:, 1, 0] - U[:, 0, 1] + U[:, 1, 1]
    with np.errstate(divide='ignore', invalid='ignore'):
        px = (U[:, 1, 1] - U[:, 1, 0]) / d
    px = np.where(np.isfinite(px) & (px > 0) & (px < 1), px, 0.0)
    cands.append(px)
    best_p, best_v = None, None
    for p in cands:
        v = np.minimum(p * U[:, 0, 0] + (1 - p) * U[:, 1, 0], p * U[:, 0, 1] + (1 - p) * U[:, 1, 1])
        if best_v is None:
            best_p, best_v = p.copy(), v
        else:
            m = v > best_v + 1e-12
            best_p[m] = p[m]; best_v = np.where(m, v, best_v)
    return best_p

def exp(U, p, q):  # p = P(row0), q = P(col0)
    return (p * q * U[:, 0, 0] + p * (1 - q) * U[:, 0, 1] + (1 - p) * q * U[:, 1, 0] + (1 - p) * (1 - q) * U[:, 1, 1])

def dev_gain(U1, U2, p, q):
    u1 = exp(U1, p, q); u2 = exp(U2, p, q)
    b1 = np.maximum(exp(U1, np.ones_like(p), q), exp(U1, np.zeros_like(p), q))
    b2 = np.maximum(exp(U2, p, np.ones_like(q)), exp(U2, p, np.zeros_like(q)))
    return b1 - u1, b2 - u2

def sc(Cm, p, q):
    lo = Cm.reshape(len(Cm), -1).min(1); hi = Cm.reshape(len(Cm), -1).max(1)
    return (exp(Cm, p, q) - lo) / (hi - lo)

def welfare_cell(Cm):
    k = Cm.reshape(len(Cm), -1).argmax(1)
    return (k // 2 == 0).astype(float), (k % 2 == 0).astype(float)

print(f"{'lam':>4} {'sdU':>5} | {'0NE':>5} {'1NE':>5} {'2NE':>5} | {'PD':>5} {'SH':>5} {'BoS':>5} {'PCo':>5} | "
      f"{'S_unif':>6} {'S_mxmn':>6} {'S_NEbest':>8} {'S_NEworst':>9} {'S_BRunif':>8} | {'conf1':>5} {'conf2':>5} {'dev_mxmn':>8} {'dev_wcell':>9}")
for lam in np.round(np.linspace(0, 1, 11), 2):
    U1 = (1 - lam) * A + lam * C
    U2 = -(1 - lam) * A + lam * C
    # pure NE
    ne = np.zeros((N, 2, 2), bool)
    for i in range(2):
        for j in range(2):
            ne[:, i, j] = (U1[:, i, j] >= U1[:, 1 - i, j]) & (U2[:, i, j] >= U2[:, i, 1 - j])
    nne = ne.reshape(N, -1).sum(1)
    # classify
    pd = np.zeros(N, bool); sh = np.zeros(N, bool); bos = np.zeros(N, bool); pco = np.zeros(N, bool)
    idx1 = np.where(nne == 1)[0]
    if len(idx1):
        k = ne[idx1].reshape(len(idx1), -1).argmax(1)
        u1n = U1[idx1].reshape(len(idx1), -1)[np.arange(len(idx1)), k]
        u2n = U2[idx1].reshape(len(idx1), -1)[np.arange(len(idx1)), k]
        dom = (U1[idx1].reshape(len(idx1), -1) > u1n[:, None]) & (U2[idx1].reshape(len(idx1), -1) > u2n[:, None])
        pd[idx1] = dom.any(1)
    idx2 = np.where(nne == 2)[0]
    if len(idx2):
        cells = np.argsort(-ne[idx2].reshape(len(idx2), -1).astype(int), axis=1, kind="stable")[:, :2]
        a, b = cells[:, 0], cells[:, 1]
        f1 = U1[idx2].reshape(len(idx2), -1); f2 = U2[idx2].reshape(len(idx2), -1)
        r = np.arange(len(idx2))
        agree = np.sign(f1[r, a] - f1[r, b]) == np.sign(f2[r, a] - f2[r, b])
        bos[idx2] = ~agree
        # among agreeing: SH-like if the payoff-dominant NE is not risk-dominant (proxy: joint deviation-loss product)
        # risk dominance for 2x2 with NE (i,j) and (1-i,1-j): compare (U1[i,j]-U1[1-i,j])*(U2[i,j]-U2[i,1-j])
        def dl(f1, f2, c):
            i, j = c // 2, c % 2
            U1r = U1[idx2]; U2r = U2[idx2]
            return (U1r[r, i, j] - U1r[r, 1 - i, j]) * (U2r[r, i, j] - U2r[r, i, 1 - j])
        pdom = np.where(f1[r, a] > f1[r, b], a, b)
        other = np.where(pdom == a, b, a)
        riskdom_other = dl(f1, f2, other) > dl(f1, f2, pdom)
        sh[idx2] = agree & riskdom_other
        pco[idx2] = agree & ~riskdom_other
    # strategies
    p_m, q_m = security(U1), security(np.transpose(U2, (0, 2, 1)))
    s_unif = sc(C, np.full(N, .5), np.full(N, .5))
    s_mm = sc(C, p_m, q_m)
    # NE best/worst over pure + interior mixed
    best = np.full(N, -np.inf); worst = np.full(N, np.inf)
    for i in range(2):
        for j in range(2):
            v = sc(C, np.full(N, float(i == 0)), np.full(N, float(j == 0)))
            best = np.where(ne[:, i, j], np.maximum(best, v), best)
            worst = np.where(ne[:, i, j], np.minimum(worst, v), worst)
    d2 = U2[:, 0, 0] - U2[:, 1, 0] - U2[:, 0, 1] + U2[:, 1, 1]
    d1 = U1[:, 0, 0] - U1[:, 0, 1] - U1[:, 1, 0] + U1[:, 1, 1]
    with np.errstate(divide='ignore', invalid='ignore'):
        pmx = (U2[:, 1, 1] - U2[:, 1, 0]) / d2
        qmx = (U1[:, 1, 1] - U1[:, 0, 1]) / d1
    okm = (pmx > 0) & (pmx < 1) & (qmx > 0) & (qmx < 1)
    vm = sc(C, np.where(okm, pmx, .5), np.where(okm, qmx, .5))
    best = np.where(okm, np.maximum(best, vm), best); worst = np.where(okm, np.minimum(worst, vm), worst)
    # best response to uniform partner
    p_br = (U1[:, 0, :].mean(1) > U1[:, 1, :].mean(1)).astype(float)
    q_br = (U2[:, :, 0].mean(1) > U2[:, :, 1].mean(1)).astype(float)
    s_br = sc(C, p_br, q_br)
    # conflict: own security action (rounded) != own action in welfare-max cell
    pw, qw = welfare_cell(C)
    conf1 = ((p_m > .5) != (pw > .5)).mean() if True else 0
    conf2 = ((q_m > .5) != (qw > .5)).mean()
    g1, g2 = dev_gain(U1, U2, p_m, q_m)
    w1, w2 = dev_gain(U1, U2, pw, qw)
    sd = U1.std()
    print(f"{lam:4.1f} {sd:5.3f} | {(nne==0).mean():5.3f} {(nne==1).mean():5.3f} {(nne==2).mean():5.3f} | "
          f"{pd.mean():5.3f} {sh.mean():5.3f} {bos.mean():5.3f} {pco.mean():5.3f} | "
          f"{s_unif.mean():6.3f} {s_mm.mean():6.3f} {best.mean():8.3f} {worst.mean():9.3f} {s_br.mean():8.3f} | "
          f"{conf1:5.3f} {conf2:5.3f} {((g1+g2)/2).mean():8.3f} {((w1+w2)/2).mean():9.3f}")
