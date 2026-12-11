import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import norm

RUNS = Path(sys.argv[1])
RAW = sys.argv[2] if len(sys.argv) > 2 else "raw_creg"
NAMES = sys.argv[3].split(",") if len(sys.argv) > 3 else ["d_eq_fixed", "e_eq_thr"]
TUNE = sys.argv[4] if len(sys.argv) > 4 else "eq_tuning.json"
SEEDS = [0, 1, 2, 3, 4]
K = 5
G = np.array([90.0, 60.0, 45.0, 30.0])
TGRID = np.round(np.arange(0.10, 0.901, 0.05), 2)
parts = [p for p in ["val_tune", "test", "extended", "train", "val_select"] if (RUNS / RAW / "seed0" / f"raw_{p}.csv").exists()]


def egfr(scr, age, female):
    k = np.where(female, 0.7, 0.9)
    a = np.where(female, -0.241, -0.302)
    r = scr / k
    return 142 * np.minimum(r, 1) ** a * np.maximum(r, 1) ** -1.200 * 0.9938 ** age * np.where(female, 1.012, 1.0)


def scr_at(g, age, female):
    k = np.where(female, 0.7, 0.9)
    a = np.where(female, -0.241, -0.302)
    base = 142 * 0.9938 ** age * np.where(female, 1.012, 1.0)
    q = g / base
    r = np.where(q >= 1, q ** (1 / a), q ** (-1 / 1.2))
    return r * k


def stage_of(e):
    return (e[:, None] < G[None, :]).sum(1)


def cum(d):
    ls = np.stack([np.log(scr_at(g, d["age"].values, d["female"].values > 0.5)) for g in G], 1)
    return 1 - norm.cdf((ls - d["mu"].values[:, None]) / d["sigma"].values[:, None])


def probs(C):
    full = np.concatenate([np.ones((len(C), 1)), C, np.zeros((len(C), 1))], 1)
    return np.clip(-np.diff(full, axis=1), 0, None)


def load(p):
    return [pd.read_csv(RUNS / RAW / f"seed{s}" / f"raw_{p}.csv") for s in SEEDS]


d0 = load("val_tune")[0]
chk = np.max(np.abs(egfr(scr_at(G[1], d0["age"].values, d0["female"].values > 0.5), d0["age"].values, d0["female"].values > 0.5) - G[1]))
assert chk < 1e-6, chk
lab = stage_of(egfr(np.exp(d0["log_scr"].values), d0["age"].values, d0["female"].values > 0.5))
assert (lab == d0["stage"].values).mean() > 0.999, (lab == d0["stage"].values).mean()
rv = load("val_tune")
y = rv[0]["stage"].values
w = 1.0 / (K * np.bincount(y, minlength=K)[y])
cv = [cum(r) for r in rv]
thr = []
for k in range(K - 1):
    tgt = y >= k + 1
    err = np.array([sum(((c[:, k] >= t) != tgt) @ w for c in cv) for t in TGRID])
    b = np.flatnonzero(np.isclose(err, err.min()))
    thr.append(float(TGRID[b[np.argmin(np.abs(TGRID[b] - 0.5))]]))
json.dump({"e_thresholds": thr, "inversion_max_abs_err": float(chk), "label_reproduction": float((lab == d0["stage"].values).mean())}, open(RUNS / TUNE, "w"), indent=1)
for p in parts:
    for s, r in enumerate(load(p)):
        C = cum(r)
        P = probs(C)
        fem = r["female"].values > 0.5
        outs = dict(zip(NAMES, [stage_of(egfr(np.exp(r["mu"].values), r["age"].values, fem)), (C >= np.array(thr)).sum(1)]))
        for name, pred in outs.items():
            o = pd.DataFrame(P, columns=[f"p{k}" for k in range(K)])
            o.insert(0, "seqn", r["seqn"].values)
            o.insert(1, "stage", r["stage"].values)
            o["pred"] = pred
            dd = RUNS / name / f"seed{s}"
            dd.mkdir(parents=True, exist_ok=True)
            o.to_csv(dd / f"pred_{p}.csv", index=False, float_format="%.6g")
print(json.load(open(RUNS / TUNE)))
