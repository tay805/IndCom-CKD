import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score, confusion_matrix

RUNS = Path(sys.argv[1])
D = Path(sys.argv[2])
PART = sys.argv[3]
OUT = Path(sys.argv[4])
METHODS = sys.argv[5].split(",")
SEEDS = [0, 1, 2, 3, 4]
K = 5
OUT.mkdir(parents=True, exist_ok=True)
cohort = pd.read_csv(D / "cohort.csv").set_index("seqn")
feats = json.load(open(D / "features.json"))["features"]


def probs(m):
    ps = [pd.read_csv(RUNS / m / f"seed{s}" / f"pred_{PART}.csv").set_index("seqn") for s in SEEDS]
    y = ps[0]["stage"]
    return y, [p[[f"p{k}" for k in range(K)]].values for p in ps]


def macro(y, yp):
    return np.mean([np.abs(yp[y == k] - k).mean() for k in range(K)])


Y, PS = None, {}
for m in METHODS:
    Y, PS[m] = probs(m)
y = Y.values
idx = Y.index
c = cohort.loc[idx]

rows = []
for m in METHODS:
    for s, P in enumerate(PS[m]):
        cum = P[:, ::-1].cumsum(1)[:, ::-1]
        r = {"method": m, "seed": s}
        for k in range(1, K):
            r[f"auroc_ge_G{k}"] = roc_auc_score(y >= k, cum[:, k])
        yp = P.argmax(1)
        for k in range(K):
            sel = y == k
            r[f"signed_err_G{k}"] = (yp[sel] - k).mean()
            r[f"under_G{k}"] = (yp[sel] < k).mean()
            r[f"over_G{k}"] = (yp[sel] > k).mean()
        r["macro_mae_argmax"] = macro(y, yp)
        r["macro_mae_median"] = macro(y, (P.cumsum(1) >= 0.5).argmax(1))
        r["macro_mae_expected_rounded"] = macro(y, np.clip(np.rint(P @ np.arange(K)), 0, K - 1).astype(int))
        rows.append(r)
rank = pd.DataFrame(rows)
rank.to_csv(OUT / "ranking_and_direction_per_seed.csv", index=False)
rs = rank.drop(columns="seed").groupby("method", sort=False).agg(["mean", "std"])
rs.columns = [f"{a}_{b}" for a, b in rs.columns]
rs.to_csv(OUT / "ranking_and_direction_summary.csv")

cms = []
for m in METHODS:
    cm = np.mean([confusion_matrix(y, P.argmax(1), labels=range(K)) for P in PS[m]], axis=0)
    for t in range(K):
        cms.append({"method": m, "true": t, **{f"pred_{k}": cm[t, k] for k in range(K)}})
pd.DataFrame(cms).to_csv(OUT / "confusion_mean_over_seeds.csv", index=False)

ae = {m: np.mean([np.abs(P.argmax(1) - y) for P in PS[m]], axis=0) for m in METHODS}
pairs = []
for a in METHODS:
    for b in METHODS:
        if a >= b:
            continue
        ea, eb = ae[a], ae[b]
        orc = np.minimum(ea, eb)
        r = {"a": a, "b": b, "corr_abs_err": np.corrcoef(ea, eb)[0, 1],
             "frac_a_better": (ea < eb).mean(), "frac_b_better": (eb < ea).mean(), "frac_equal": (ea == eb).mean(),
             "oracle_macro_mae": np.mean([orc[y == k].mean() for k in range(K)]),
             "avg_prob_macro_mae": np.mean([macro(y, ((np.mean(PS[a], 0) + np.mean(PS[b], 0)) / 2).argmax(1))])}
        for k in range(K):
            r[f"frac_a_better_G{k}"] = (ea[y == k] < eb[y == k]).mean()
            r[f"frac_b_better_G{k}"] = (eb[y == k] < ea[y == k]).mean()
        pairs.append(r)
pd.DataFrame(pairs).to_csv(OUT / "pairwise_complementarity.csv", index=False)

egfr = c["egfr"].values
bounds = np.array([30, 45, 60, 90])
dist = np.abs(egfr[:, None] - bounds[None]).min(1)
sub = pd.DataFrame(index=idx)
sub["stage"] = y
sub["age_band"] = pd.cut(c["age"], [17, 39, 64, 200], labels=["18-39", "40-64", "65+"]).astype(str)
sub["sex"] = np.where(c["female"] == 1, "female", "male")
race = c[[f for f in feats if f.startswith("race_")]].idxmax(axis=1).str.replace("race_", "")
sub["race"] = race.values
sub["diabetes"] = c["diabetes_dx"].map({1.0: "yes", 0.0: "no"}).fillna("missing").values
sub["hypertension"] = c["hypertension_dx"].map({1.0: "yes", 0.0: "no"}).fillna("missing").values
sub["n_missing_inputs"] = c[feats].isna().sum(1).values
sub["missing_band"] = pd.cut(sub["n_missing_inputs"], [-1, 0, 3, 100], labels=["0", "1-3", "4+"]).astype(str)
sub["dist_to_boundary"] = dist
sub["boundary_band"] = pd.cut(dist, [-0.01, 2.5, 5, 10, 1000], labels=["<=2.5", "2.5-5", "5-10", ">10"]).astype(str)
for m in METHODS:
    sub[f"ae_{m}"] = ae[m]
sub.to_csv(OUT / "per_sample_properties_and_errors.csv")
srows = []
for var in ["age_band", "sex", "race", "diabetes", "hypertension", "missing_band", "boundary_band"]:
    for lev, g in sub.groupby(var):
        r = {"variable": var, "level": lev, "n": len(g), "n_stage_ge_G3a": int((g["stage"] >= 2).sum())}
        for m in METHODS:
            r[f"mae_{m}"] = g[f"ae_{m}"].mean()
            present = [k for k in range(K) if (g["stage"] == k).sum() >= 5]
            r[f"macro_mae_{m}"] = np.mean([g.loc[g["stage"] == k, f"ae_{m}"].mean() for k in present])
            r["classes_used_in_macro"] = ",".join(map(str, present))
        srows.append(r)
pd.DataFrame(srows).to_csv(OUT / "subgroup_errors.csv", index=False)
corr = []
for m in METHODS:
    for prop in ["dist_to_boundary", "n_missing_inputs"]:
        from scipy.stats import spearmanr
        rr = spearmanr(sub[prop], sub[f"ae_{m}"])
        corr.append({"method": m, "property": prop, "spearman_rho": rr.statistic, "p": rr.pvalue})
    for k in range(K):
        g = sub[sub["stage"] == k]
        rr = spearmanr(g["dist_to_boundary"], g[f"ae_{m}"])
        corr.append({"method": m, "property": f"dist_to_boundary_within_G{k}", "spearman_rho": rr.statistic, "p": rr.pvalue})
pd.DataFrame(corr).to_csv(OUT / "error_property_correlations.csv", index=False)
print("done")
