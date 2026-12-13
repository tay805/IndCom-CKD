import sys
import numpy as np
import pandas as pd
from pathlib import Path

RUNS = Path(sys.argv[1])
OUT = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
SEEDS = [0, 1, 2, 3, 4]
K = 5
ALPHAS = [0.10, 0.05]


def lvl(n, a):
    return int(np.ceil((n + 1) * (1 - a)))


def kth(v, k):
    v = np.sort(v)
    return v[k - 1] if k <= len(v) else np.inf


def oaps_scores(P):
    n = len(P)
    S = np.full((n, K), np.inf)
    r = np.arange(n)
    lo = P.argmax(1)
    hi = lo.copy()
    mass = P[r, lo].copy()
    S[r, lo] = mass
    for _ in range(K - 1):
        pl = np.where(lo > 0, P[r, np.maximum(lo - 1, 0)], -1.0)
        ph = np.where(hi < K - 1, P[r, np.minimum(hi + 1, K - 1)], -1.0)
        gl = (pl >= ph) & (lo > 0)
        gh = ~gl & (hi < K - 1)
        lo = np.where(gl, lo - 1, lo)
        hi = np.where(gh, hi + 1, hi)
        mass = mass + np.where(gl, pl, 0) + np.where(gh, ph, 0)
        S[r[gl], lo[gl]] = mass[gl]
        S[r[gh], hi[gh]] = mass[gh]
    return np.round(S, 9)


def hull(inc, P):
    anyi = inc.any(1)
    mode = P.argmax(1)
    lo = np.where(anyi, inc.argmax(1), mode)
    hi = np.where(anyi, K - 1 - inc[:, ::-1].argmax(1), mode)
    m = np.zeros_like(inc)
    for k in range(K):
        m[:, k] = (k >= lo) & (k <= hi)
    return m


def m_ours(Pc, yc, Pt, a):
    inc = np.zeros(Pt.shape, bool)
    for y in range(K):
        q = kth(-Pc[yc == y, y], lvl((yc == y).sum(), a))
        inc[:, y] = -Pt[:, y] <= q
    return hull(inc, Pt)


def m_oaps(Pc, yc, Pt, a):
    Sc, St = oaps_scores(Pc), oaps_scores(Pt)
    q = kth(Sc[np.arange(len(yc)), yc], lvl(len(yc), a))
    return St <= q


def m_cc_oaps(Pc, yc, Pt, a):
    Sc, St = oaps_scores(Pc), oaps_scores(Pt)
    inc = np.zeros(Pt.shape, bool)
    for y in range(K):
        q = kth(Sc[yc == y, y], lvl((yc == y).sum(), a))
        inc[:, y] = St[:, y] <= q
    return hull(inc, Pt)


def intervals(P):
    n = len(P)
    mode = P.argmax(1)
    cs = np.concatenate([np.zeros((n, 1)), P.cumsum(1)], 1)
    best = []
    for L in range(1, K + 1):
        bm, bl = np.full(n, -1.0), np.zeros(n, int)
        for l in range(0, K - L + 1):
            h = l + L - 1
            ok = (mode >= l) & (mode <= h)
            m = np.round(cs[:, h + 1] - cs[:, l], 9)
            better = ok & (m > bm)
            bm = np.where(better, m, bm)
            bl = np.where(better, l, bl)
        best.append((bm, bl, L))
    return best


def mincps_sets(best, tau):
    n = len(best[0][0])
    lo, hi, done = np.zeros(n, int), np.zeros(n, int), np.zeros(n, bool)
    for bm, bl, L in best:
        take = ~done & (bm >= tau - 1e-12)
        lo[take], hi[take] = bl[take], bl[take] + L - 1
        done |= take
    lo[~done], hi[~done] = 0, K - 1
    return lo, hi


def m_min_cps(Pc, yc, Pt, a):
    bc, bt = intervals(Pc), intervals(Pt)
    need = lvl(len(yc), a) / len(yc)
    grid = np.linspace(0, 1, 1001)
    covs = {}
    def cov(i):
        if i not in covs:
            lo, hi = mincps_sets(bc, grid[i])
            covs[i] = ((yc >= lo) & (yc <= hi)).mean()
        return covs[i]
    lo_i, hi_i = 0, len(grid) - 1
    while lo_i < hi_i:
        mid = (lo_i + hi_i) // 2
        if cov(mid) >= need:
            hi_i = mid
        else:
            lo_i = mid + 1
    lo, hi = mincps_sets(bt, grid[lo_i])
    m = np.zeros(Pt.shape, bool)
    for k in range(K):
        m[:, k] = (k >= lo) & (k <= hi)
    return m


def rps(P):
    F = P.cumsum(1)[:, :K - 1]
    S = np.zeros(P.shape)
    for y in range(K):
        ind = (y <= np.arange(K - 1)).astype(float)
        S[:, y] = ((F - ind[None, :]) ** 2).mean(1)
    return np.round(S, 9)


def m_rps(Pc, yc, Pt, a):
    q = kth(rps(Pc)[np.arange(len(yc)), yc], lvl(len(yc), a))
    return rps(Pt) <= q


def aps(P):
    o = np.argsort(-P, 1, kind="stable")
    rank = np.empty_like(o)
    np.put_along_axis(rank, o, np.arange(K)[None, :].repeat(len(P), 0), 1)
    ps = np.take_along_axis(P, o, 1).cumsum(1)
    return np.round(np.take_along_axis(ps, rank, 1), 9), rank + 1


def m_rc3p(Pc, yc, Pt, a):
    Sc, Rc = aps(Pc)
    St, Rt = aps(Pt)
    inc = np.zeros(Pt.shape, bool)
    for y in range(K):
        m = yc == y
        ry = Rc[m, y]
        k = next(k for k in range(1, K + 1) if (ry > k).mean() < a)
        ay = a - (ry > k).mean()
        q = kth(Sc[m, y], int(np.ceil((1 - ay) * (m.sum() + 1))))
        inc[:, y] = (St[:, y] <= q) & (Rt[:, y] <= k)
    return inc


def m_pas(Pc, yc, Pt, a):
    prev = np.bincount(yc, minlength=K) / len(yc)
    q = kth(-Pc[np.arange(len(yc)), yc] / prev[yc], lvl(len(yc), a))
    return -Pt / prev[None, :] <= q


METHODS = {"cc_lac_hull": m_ours, "oaps": m_oaps, "cc_oaps": m_cc_oaps, "min_cps": m_min_cps, "rps": m_rps, "rc3p": m_rc3p, "pas": m_pas}
rows = []
for s in SEEDS:
    pc = pd.read_csv(RUNS / "proposed" / f"seed{s}" / "pred_val_tune.csv")
    pt = pd.read_csv(RUNS / "proposed" / f"seed{s}" / "pred_test.csv")
    Pc, Pt = pc[[f"p{k}" for k in range(K)]].values, pt[[f"p{k}" for k in range(K)]].values
    Pc, Pt = Pc / Pc.sum(1, keepdims=True), Pt / Pt.sum(1, keepdims=True)
    yc, yt = pc["stage"].values, pt["stage"].values
    for a in ALPHAS:
        for name, f in METHODS.items():
            inc = f(Pc, yc, Pt, a)
            nk = inc.sum(1)
            span = np.where(nk > 0, (K - 1 - inc[:, ::-1].argmax(1)) - inc.argmax(1) + 1, 0)
            rows.append(pd.DataFrame({"seqn": pt["seqn"].values, "stage": yt, "seed": s, "alpha": a, "method": name,
                                      "covered": inc[np.arange(len(yt)), yt].astype(int), "size": nk, "noncontig": (span > nk).astype(int)}))
pd.concat(rows).to_csv(OUT / "per_person_seed.csv.gz", index=False)
print("done", OUT)
