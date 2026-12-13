import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression

RUNS = Path(sys.argv[1])
D = Path(sys.argv[2])
OUT = Path(sys.argv[3])
CAL, TGT = "val_tune", "test"
SEEDS = [0, 1, 2, 3, 4]
K = 5
ALPHAS = [0.10, 0.05, 0.20]
CLIP = (0.05, 20.0)
OUT.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(D / "cohort.csv").set_index("seqn")
sp = pd.read_csv(D / "split.csv").set_index("seqn")
feats = json.load(open(D / "features.json"))["features"]


def scores(P):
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


def wquant(cs, cw, tw, alpha):
    o = np.argsort(cs)
    cs, cum = cs[o], np.cumsum(cw[o])
    need = (cum[-1] + tw) * (1 - alpha)
    j = np.searchsorted(cum, need - 1e-12)
    return np.where(j < len(cs), cs[np.minimum(j, len(cs) - 1)], np.inf)


def sets(Sc, yc, St, rc, rt, alpha, cond):
    inc = np.zeros(St.shape, bool)
    for y in range(K):
        if cond:
            m = yc == y
            q = wquant(Sc[m, y], rc[m], rt, alpha)
        else:
            q = wquant(Sc[np.arange(len(yc)), yc], rc, rt, alpha)
        inc[:, y] = St[:, y] <= q
    any_ = inc.any(1)
    lo = np.where(any_, inc.argmax(1), 0)
    hi = np.where(any_, K - 1 - inc[:, ::-1].argmax(1), -1)
    return lo, hi


def prep():
    idx = {p: sp.index[sp["partition"] == p] for p in ["train", CAL, TGT]}
    Xr = {p: df.loc[i, feats].astype(float) for p, i in idx.items()}
    med = Xr["train"].median()
    miss = [c for c in feats if Xr["train"][c].isna().any()]
    Xi = {p: pd.concat([x.fillna(med), x[miss].isna().astype(float).add_suffix("_missing")], axis=1) for p, x in Xr.items()}
    mu, sd = Xi["train"].mean(), Xi["train"].std().replace(0, 1)
    return {p: ((x - mu) / sd) for p, x in Xi.items() if p != "train"}


X = prep()
Z = np.vstack([X[CAL].values, X[TGT].values])
lab = np.r_[np.zeros(len(X[CAL])), np.ones(len(X[TGT]))]
dc = LogisticRegression(C=1.0, max_iter=5000).fit(Z, lab)
ratio = lambda x: np.clip(dc.predict_proba(x)[:, 1] / dc.predict_proba(x)[:, 0] * len(X[CAL]) / len(X[TGT]), *CLIP)
r_cal = pd.Series(ratio(X[CAL].values), index=X[CAL].index)
r_tgt = pd.Series(ratio(X[TGT].values), index=X[TGT].index)
from sklearn.metrics import roc_auc_score
meta = {"domain_auc_in_sample": float(roc_auc_score(lab, dc.predict_proba(Z)[:, 1])), "ratio_cal_quantiles": np.quantile(r_cal, [0, .05, .5, .95, 1]).round(3).tolist(),
        "ratio_tgt_quantiles": np.quantile(r_tgt, [0, .05, .5, .95, 1]).round(3).tolist(), "ess_cal_weights": float(r_cal.sum() ** 2 / (r_cal ** 2).sum()), "n_cal": len(r_cal), "n_tgt": len(r_tgt)}
METHODS = {"oaps": (False, False), "cc_oaps": (False, True), "w_oaps": (True, False), "sc_shift": (True, True)}
rows = []
for s in SEEDS:
    pc = pd.read_csv(RUNS / "proposed" / f"seed{s}" / f"pred_{CAL}.csv").set_index("seqn")
    pt = pd.read_csv(RUNS / "proposed" / f"seed{s}" / f"pred_{TGT}.csv").set_index("seqn")
    Pc, Pt = pc[[f"p{k}" for k in range(K)]].values, pt[[f"p{k}" for k in range(K)]].values
    Pc, Pt = Pc / Pc.sum(1, keepdims=True), Pt / Pt.sum(1, keepdims=True)
    yc, yt = pc["stage"].values, pt["stage"].values
    Sc, St = scores(Pc), scores(Pt)
    assert np.isfinite(Sc).all()
    for a in ALPHAS:
        inc = np.zeros(Pt.shape, bool)
        for y in range(K):
            cs = np.sort(-Pc[yc == y, y])
            n = len(cs)
            j = int(np.ceil((n + 1) * (1 - a))) - 1
            q = cs[j] if j < n else np.inf
            inc[:, y] = -Pt[:, y] <= q
        anyi = inc.any(1)
        mode = Pt.argmax(1)
        lo = np.where(anyi, inc.argmax(1), mode)
        hi = np.where(anyi, K - 1 - inc[:, ::-1].argmax(1), mode)
        rows.append(pd.DataFrame({"seqn": pt.index.values, "stage": yt, "seed": s, "alpha": a, "method": "cc_lac_hull", "lo": lo, "hi": hi,
                                  "covered": ((yt >= lo) & (yt <= hi)).astype(int), "size": hi - lo + 1}))
        for m, (wt, cond) in METHODS.items():
            rc = r_cal.loc[pc.index].values if wt else np.ones(len(yc))
            rt = r_tgt.loc[pt.index].values if wt else np.ones(len(yt))
            lo, hi = sets(Sc, yc, St, rc, rt, a, cond)
            rows.append(pd.DataFrame({"seqn": pt.index.values, "stage": yt, "seed": s, "alpha": a, "method": m, "lo": lo, "hi": hi,
                                      "covered": ((yt >= lo) & (yt <= hi)).astype(int), "size": np.maximum(hi - lo + 1, 0)}))
R = pd.concat(rows)
R.to_csv(OUT / "per_person_seed.csv.gz", index=False)
json.dump(meta, open(OUT / "density_ratio_meta.json", "w"), indent=1)
G = R.groupby(["alpha", "method", "seed"])
summ = []
for (a, m, s), g in G:
    r = {"alpha": a, "method": m, "seed": s, "coverage": g.covered.mean(), "size": g["size"].mean()}
    for k in range(K):
        r[f"cov_G{k}"] = g.covered[g.stage == k].mean()
        r[f"size_G{k}"] = g["size"][g.stage == k].mean()
    r["worst_stage_cov"] = min(r[f"cov_G{k}"] for k in range(K))
    summ.append(r)
S = pd.DataFrame(summ)
S.to_csv(OUT / "summary_per_seed.csv", index=False)
print(meta)
print(S.groupby(["alpha", "method"]).mean(numeric_only=True).drop(columns="seed").round(3).to_string())
