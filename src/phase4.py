import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import spearmanr

RUNS = Path(sys.argv[1])
D = Path(sys.argv[2])
PART = sys.argv[3]
OUT = Path(sys.argv[4])
METHODS = sys.argv[5].split(",")
K = 5
B = 2000
OUT.mkdir(parents=True, exist_ok=True)
cohort = pd.read_csv(D / "cohort.csv").set_index("seqn")
feats = json.load(open(D / "features.json"))["features"]


def per_sample(m):
    preds = []
    for d in sorted((RUNS / m).glob("seed*")):
        p = pd.read_csv(d / f"pred_{PART}.csv").set_index("seqn")
        yp = p["pred"].values if "pred" in p else p[[f"p{k}" for k in range(K)]].values.argmax(1)
        preds.append(yp)
    preds = np.array(preds)
    y = p["stage"].values
    return p.index, y, np.abs(preds - y).mean(0), (preds - y).mean(0), np.rint(preds.mean(0)).astype(int)


idx, y, _, _, _ = per_sample(METHODS[0])
AE, SE, PR = {}, {}, {}
for m in METHODS:
    i2, _, a, s, pr = per_sample(m)
    assert (i2 == idx).all()
    AE[m], SE[m], PR[m] = a, s, pr
c = cohort.loc[idx]
egfr = c["egfr"].values
dist = np.abs(egfr[:, None] - np.array([30, 45, 60, 90])[None]).min(1)
g = pd.DataFrame(index=idx)
g["stage"] = y
g["age_band"] = pd.cut(c["age"], [17, 39, 64, 200], labels=["18-39", "40-64", "65+"]).astype(str)
g["sex"] = np.where(c["female"] == 1, "female", "male")
g["race"] = c[[f for f in feats if f.startswith("race_")]].idxmax(axis=1).str.replace("race_", "").values
g["diabetes"] = c["diabetes_dx"].map({1.0: "yes", 0.0: "no"}).fillna("missing").values
g["hypertension"] = c["hypertension_dx"].map({1.0: "yes", 0.0: "no"}).fillna("missing").values
g["n_missing"] = c[feats].isna().sum(axis=1).values
g["missing_band"] = pd.cut(g["n_missing"], [-1, 0, 3, 100], labels=["0", "1-3", "4+"]).astype(str)
g["dist_to_cutoff"] = dist
g["cutoff_band"] = pd.cut(dist, [-0.01, 2.5, 5, 10, 1000], labels=["<=2.5", "2.5-5", "5-10", ">10"]).astype(str)
g["egfr"] = egfr
g["age"] = c["age"].values
for m in METHODS:
    g[f"ae_{m}"] = AE[m]
    g[f"pred_{m}"] = PR[m]
g.to_csv(OUT / "per_sample.csv")

rng = np.random.default_rng(20261212)
PAIRS = [("proposed", "catboost", "full method vs CatBoost"), ("tree_thr", "catboost", "threshold step"), ("proposed", "tree_thr", "combination step")]


def macro_sub(a, yy, ii=None):
    if ii is not None:
        a, yy = a[ii], yy[ii]
    ks = [k for k in range(K) if (yy == k).sum() > 0]
    return np.mean([a[yy == k].mean() for k in ks])


rows = []
for var in ["age_band", "sex", "race", "diabetes", "hypertension", "missing_band", "cutoff_band"]:
    for lev, sub in g.groupby(var):
        sel = g.index.isin(sub.index)
        yy = y[sel]
        present = [k for k in range(K) if (yy == k).sum() >= 5]
        keep = np.isin(yy, present)
        r = {"variable": var, "level": lev, "n": int(sel.sum()), "n_ge_G3a": int((yy >= 2).sum()), "classes_in_macro": ",".join(map(str, present))}
        if not present:
            rows.append(r)
            continue
        for m in METHODS:
            r[f"macro_mae_{m}"] = macro_sub(AE[m][sel][keep], yy[keep])
        byc = [np.where(yy[keep] == k)[0] for k in present]
        boots = [np.concatenate([rng.choice(ix, len(ix)) for ix in byc]) for _ in range(B)]
        for a, b, name in PAIRS:
            if a in AE and b in AE:
                da, db = AE[a][sel][keep], AE[b][sel][keep]
                d = macro_sub(da, yy[keep]) - macro_sub(db, yy[keep])
                bd = np.array([macro_sub(da, yy[keep], ii) - macro_sub(db, yy[keep], ii) for ii in boots])
                r[f"{name}: diff"] = d
                r[f"{name}: ci_lo"] = np.quantile(bd, 0.025)
                r[f"{name}: ci_hi"] = np.quantile(bd, 0.975)
        rows.append(r)
sg = pd.DataFrame(rows)
sg.to_csv(OUT / "subgroups.csv", index=False)

corr = []
for m in METHODS:
    for prop in ["dist_to_cutoff", "n_missing", "age", "egfr"]:
        rr = spearmanr(g[prop], g[f"ae_{m}"], nan_policy="omit")
        corr.append({"method": m, "property": prop, "spearman_rho": rr.statistic, "p": rr.pvalue, "n": len(g)})
pd.DataFrame(corr).to_csv(OUT / "error_correlations.csv", index=False)

worst = g.sort_values(["ae_proposed", "dist_to_cutoff"], ascending=[False, False]).head(25)
worst[["stage", "egfr", "dist_to_cutoff", "age", "sex", "diabetes", "hypertension", "n_missing", "ae_proposed", "pred_proposed", "ae_catboost", "pred_catboost"]].to_csv(OUT / "worst_cases_proposed.csv")
fail = []
for m in METHODS:
    for k in range(K):
        s = y == k
        fail.append({"method": m, "stage": k, "n": int(s.sum()), "exact": float((AE[m][s] == 0).mean()),
                     "off_by_1": float(((AE[m][s] > 0) & (AE[m][s] <= 1)).mean()), "off_by_2plus": float((AE[m][s] > 1).mean()),
                     "under": float((SE[m][s] < 0).mean()), "over": float((SE[m][s] > 0).mean())})
pd.DataFrame(fail).to_csv(OUT / "failure_types.csv", index=False)
pd.set_option("display.width", 250)
cols = ["variable", "level", "n", "n_ge_G3a"] + [f"macro_mae_{m}" for m in ["proposed", "tree_thr", "catboost"]] + [c for c in sg.columns if ":" in c]
print(sg[cols].round(3).to_string())
