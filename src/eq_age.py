import sys
import numpy as np
import pandas as pd
from pathlib import Path
R = Path(sys.argv[1])
OUT = Path(sys.argv[2])
FOLDS = ["2011-2012", "2013-2014", "2015-2016", "2017-2020"]
SEEDS = [0, 1, 2, 3, 4]
ALPHAS = [0.10, 0.05, 0.20]
K = 5
CUTS = [90.0, 60.0, 45.0, 30.0]
OUT.mkdir(parents=True, exist_ok=True)


def egfr(ls, age, female):
    scr = np.exp(ls)
    k = np.where(female, 0.7, 0.9)
    a = np.where(female, -0.241, -0.302)
    r = scr / k
    return 142 * np.minimum(r, 1) ** a * np.maximum(r, 1) ** -1.200 * 0.9938 ** age * np.where(female, 1.012, 1.0)


def inv(c, age, female):
    lo, hi = np.full(len(age), -6.0), np.full(len(age), 6.0)
    for _ in range(80):
        m = (lo + hi) / 2
        g = egfr(m, age, female) >= c
        lo, hi = np.where(g, m, lo), np.where(g, hi, m)
    return (lo + hi) / 2


def bands(age, female):
    b = np.stack([inv(c, age, female) for c in CUTS], 1)
    lo = np.concatenate([np.full((len(age), 1), -np.inf), b], 1)
    hi = np.concatenate([b, np.full((len(age), 1), np.inf)], 1)
    return lo, hi


def eq_scores(mu, age, female):
    lo, hi = bands(age, female)
    m = mu[:, None]
    return np.maximum(0, np.maximum(m - hi, lo - m))


def cq(s, a):
    s = np.sort(s)
    n = len(s)
    j = int(np.ceil((n + 1) * (1 - a))) - 1
    return s[j] if j < n else np.inf


def hull(inc, fallback):
    any_ = inc.any(1)
    lo = np.where(any_, inc.argmax(1), fallback)
    hi = np.where(any_, K - 1 - inc[:, ::-1].argmax(1), fallback)
    return lo, hi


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


EDGES = [17, 39, 59, 200]


def ageband(age):
    return np.digitize(age, [39.5, 59.5])


def cellmap(yc, bc):
    M = {}
    for y in range(K):
        n = {b: int(((yc == y) & (bc == b)).sum()) for b in range(3)}
        grp = {0: {0}, 1: {1}, 2: {2}}
        if n[0] < 30:
            grp[1] |= grp.pop(0)
        if 1 in grp and sum(n[b] for b in grp[1]) < 30:
            grp[2] |= grp.pop(1)
        if 2 in grp and sum(n[b] for b in grp[2]) < 30 and len(grp) > 1:
            k2 = max(k for k in grp if k != 2)
            grp[k2] |= grp.pop(2)
        for k, bs in grp.items():
            for b in bs:
                M[(y, b)] = k
    return M


def mondrian(Sc, yc, bc, St, bt, a):
    M = cellmap(yc, bc)
    inc = np.zeros(St.shape, bool)
    for y in range(K):
        cc = np.array([M[(y, b)] for b in bc])
        ct = np.array([M[(y, b)] for b in bt])
        for c in set(M[(y, b)] for b in range(3)):
            q = cq(Sc[(yc == y) & (cc == c), y], a)
            m = ct == c
            inc[m, y] = St[m, y] <= q
    return inc


rows = []
for f in FOLDS:
    for s in SEEDS:
        rc = pd.read_csv(R / f"fold_{f}" / "runs" / "raw_creg" / f"seed{s}" / "raw_val_tune.csv")
        rt = pd.read_csv(R / f"fold_{f}" / "runs" / "raw_creg" / f"seed{s}" / "raw_test.csv")
        pc = pd.read_csv(R / f"fold_{f}" / "runs" / "proposed" / f"seed{s}" / "pred_val_tune.csv").set_index("seqn").loc[rc.seqn]
        pt = pd.read_csv(R / f"fold_{f}" / "runs" / "proposed" / f"seed{s}" / "pred_test.csv").set_index("seqn").loc[rt.seqn]
        assert (pc.stage.values == rc.stage.values).all() and (pt.stage.values == rt.stage.values).all()
        yc, yt = rc.stage.values, rt.stage.values
        assert (eq_scores(rc.log_scr.values, rc.age.values, rc.female.values.astype(bool))[np.arange(len(yc)), yc] == 0).all()
        Ec = eq_scores(rc.mu.values, rc.age.values, rc.female.values.astype(bool))
        Et = eq_scores(rt.mu.values, rt.age.values, rt.female.values.astype(bool))
        Pc = pc[[f"p{k}" for k in range(K)]].values
        Pt = pt[[f"p{k}" for k in range(K)]].values
        Pc, Pt = Pc / Pc.sum(1, keepdims=True), Pt / Pt.sum(1, keepdims=True)
        Oc, Ot = oaps_scores(Pc), oaps_scores(Pt)
        for a in ALPHAS:
            out = {}
            inc = np.stack([Et[:, y] <= cq(Ec[yc == y, y], a) for y in range(K)], 1)
            out["eq_range"] = hull(inc, Et.argmin(1))
            inc = np.stack([-Pt[:, y] <= cq(-Pc[yc == y, y], a) for y in range(K)], 1)
            out["opi_cond"] = hull(inc, Pt.argmax(1))
            q = cq(Oc[np.arange(len(yc)), yc], a)
            out["oaps"] = hull(Ot <= q, Pt.argmax(1))
            bc, bt = ageband(rc.age.values), ageband(rt.age.values)
            out["eq_age"] = hull(mondrian(Ec, yc, bc, Et, bt, a), Et.argmin(1))
            out["prob_age"] = hull(mondrian(-Pc, yc, bc, -Pt, bt, a), Pt.argmax(1))
            for m, (lo, hi) in out.items():
                rows.append(pd.DataFrame({"fold": f, "seed": s, "alpha": a, "method": m, "seqn": rt.seqn.values, "stage": yt, "age": rt.age.values,
                                          "lo": lo, "hi": hi, "covered": ((yt >= lo) & (yt <= hi)).astype(int), "size": hi - lo + 1}))
D = pd.concat(rows)
D.to_csv(OUT / "per_person_seed.csv.gz", index=False)
print(D.groupby(["alpha", "method"])[["covered", "size"]].mean().round(3))
