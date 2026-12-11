import sys
import json
import itertools
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import wilcoxon
from sklearn.metrics import cohen_kappa_score, f1_score, roc_auc_score, recall_score

RUNS = Path(sys.argv[1])
D = Path(sys.argv[2])
PART = sys.argv[3]
OUT = Path(sys.argv[4])
METHODS = sys.argv[5].split(",")
SEEDS = [0, 1, 2, 3, 4]
K = 5
B = 2000
OUT.mkdir(parents=True, exist_ok=True)
sp = pd.read_csv(D / "split.csv").set_index("seqn")


def seeds_of(m):
    return sorted(int(d.name[4:]) for d in (RUNS / m).glob("seed*") if (d / f"pred_{PART}.csv").exists())


def load(m, s):
    return pd.read_csv(RUNS / m / f"seed{s}" / f"pred_{PART}.csv").set_index("seqn")


def macro_mae(y, yp):
    return np.mean([np.abs(yp[y == k] - k).mean() for k in range(K)])


def ece(y, P, bins=15):
    conf = P.max(1)
    pred = P.argmax(1)
    e = 0.0
    edges = np.linspace(0, 1, bins + 1)
    for a, b in zip(edges[:-1], edges[1:]):
        s = (conf > a) & (conf <= b)
        if s.any():
            e += s.mean() * abs((pred[s] == y[s]).mean() - conf[s].mean())
    return e


def metrics(y, P, yp):
    oh = np.eye(K)[y]
    r = {"macro_mae": macro_mae(y, yp), "mae": np.abs(yp - y).mean(), "qwk": cohen_kappa_score(y, yp, weights="quadratic"),
         "macro_f1": f1_score(y, yp, average="macro", zero_division=0), "balanced_acc": recall_score(y, yp, average="macro", zero_division=0),
         "accuracy": (yp == y).mean(), "auroc_egfr_lt60": roc_auc_score(y >= 2, P[:, 2:].sum(1)),
         "brier": ((P - oh) ** 2).sum(1).mean(), "ece": ece(y, P),
         "n_classes_never_predicted": int(K - len(np.unique(yp)))}
    rec = recall_score(y, yp, average=None, labels=range(K), zero_division=0)
    for k in range(K):
        r[f"recall_G{k}"] = rec[k]
        r[f"mae_G{k}"] = np.abs(yp[y == k] - k).mean()
    return r


rows, ae = [], {}
for m in METHODS:
    errs = []
    for s in seeds_of(m):
        p = load(m, s)
        y = p["stage"].values
        P = p[[f"p{k}" for k in range(K)]].values
        yp = p["pred"].values.astype(int) if "pred" in p else P.argmax(1)
        rows.append({"method": m, "seed": s, "n": len(y), **metrics(y, P, yp)})
        errs.append(np.abs(yp - y))
    ae[m] = pd.Series(np.mean(errs, axis=0), index=p.index)
per_seed = pd.DataFrame(rows)
per_seed.to_csv(OUT / "metrics_per_seed.csv", index=False)
summ = per_seed.drop(columns=["seed"]).groupby("method", sort=False).agg(["mean", "std"])
summ.columns = [f"{a}_{b}" for a, b in summ.columns]
summ.to_csv(OUT / "metrics_summary.csv")
y = load(METHODS[0], 0)["stage"]
aedf = pd.DataFrame(ae)
aedf.insert(0, "stage", y)
aedf.insert(1, "cluster_id", sp.loc[aedf.index, "cluster_id"])
aedf.to_csv(OUT / "per_sample_abs_error.csv")

rng = np.random.default_rng(20261210)
yv = y.values
idx_by_class = [np.where(yv == k)[0] for k in range(K)]
boot = [np.concatenate([rng.choice(ix, len(ix)) for ix in idx_by_class]) for _ in range(B)]


def macro_from_ae(a, ii):
    return np.mean([a[ii][yv[ii] == k].mean() for k in range(K)])


cl = aedf.groupby("cluster_id")[METHODS].mean()
NP = 10000
wvec = 1.0 / (K * np.bincount(yv, minlength=K)[yv])
cl_codes = pd.factorize(aedf["cluster_id"])[0]
prng = np.random.default_rng(20261211)
S = prng.choice([-1.0, 1.0], size=(NP, len(yv)))
SC = prng.choice([-1.0, 1.0], size=(NP, cl_codes.max() + 1))[:, cl_codes]


def perm_p(d, signs):
    obs = d @ wvec
    null = signs @ (d * wvec)
    return obs, (1 + np.sum(np.abs(null) >= abs(obs) - 1e-12)) / (NP + 1)


tests = []
for a, b in itertools.combinations(METHODS, 2):
    d = (aedf[a] - aedf[b]).values
    nz = d[d != 0]
    st = wilcoxon(aedf[a], aedf[b], zero_method="wilcox") if len(nz) else None
    ranks = pd.Series(np.abs(nz)).rank().values
    rb = (ranks[nz > 0].sum() - ranks[nz < 0].sum()) / ranks.sum() if len(nz) else 0.0
    md = macro_from_ae(aedf[a].values, np.arange(len(yv))) - macro_from_ae(aedf[b].values, np.arange(len(yv)))
    bd = np.array([macro_from_ae(aedf[a].values, ii) - macro_from_ae(aedf[b].values, ii) for ii in boot])
    dc = (cl[a] - cl[b]).values
    stc = wilcoxon(cl[a], cl[b]) if np.any(dc != 0) else None
    obs, pp = perm_p(d, S)
    _, ppc = perm_p(d, SC)
    tests.append({"a": a, "b": b, "perm_macro_mae_diff": obs, "perm_p": pp, "cluster_perm_p": ppc, "n": len(d), "n_nonzero": len(nz), "mean_diff_ae": d.mean(), "median_diff_ae": np.median(d),
                  "macro_mae_diff": md, "macro_mae_diff_ci_lo": np.quantile(bd, 0.025), "macro_mae_diff_ci_hi": np.quantile(bd, 0.975),
                  "wilcoxon_p": st.pvalue if st else 1.0, "rank_biserial": rb,
                  "n_clusters": len(dc), "cluster_mean_diff": dc.mean(), "cluster_wilcoxon_p": stc.pvalue if stc else 1.0})
t = pd.DataFrame(tests)
for col in ["perm_p", "cluster_perm_p", "wilcoxon_p", "cluster_wilcoxon_p"]:
    o = np.argsort(t[col].values)
    m_ = len(o)
    adj = np.empty(m_)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (m_ - r) * t[col].values[i]))
        adj[i] = run
    t[col + "_holm"] = adj
t.to_csv(OUT / "paired_tests.csv", index=False)
json.dump({"partition": PART, "methods": METHODS, "seeds": SEEDS, "bootstrap": B, "bootstrap_stratified_by": "stage",
           "per_sample_error": "absolute ordinal error of argmax, averaged over seeds", "primary_test": "paired sign-flip permutation test on macro-MAE difference (class-weighted), 10000 permutations, two-sided; cluster version flips whole clusters", "secondary_test": "Wilcoxon signed-rank on per-sample absolute error (micro)",
           "macro_f1_zero_division": 0, "n_samples": int(len(yv)), "n_clusters": int(len(cl))}, open(OUT / "eval_meta.json", "w"), indent=1)
pd.set_option("display.width", 250)
print(summ[[c for c in summ.columns if c.split("_")[-1] == "mean" and not c.startswith("recall") and not c.startswith("mae_G")]].round(3).to_string())
