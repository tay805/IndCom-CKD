import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import norm

RUNS = Path(sys.argv[1])
SEEDS = [0, 1, 2, 3, 4]
K = 5
CUTS = np.log([90.0, 60.0, 45.0, 30.0])
OFFS = np.round(np.arange(-0.20, 0.2001, 0.02), 2)
TGRID = np.round(np.arange(0.10, 0.901, 0.05), 2)
parts = [p for p in ["val_tune", "test", "extended", "train", "val_select"] if (RUNS / "raw_reg" / "seed0" / f"raw_{p}.csv").exists()]


def load(kind, p):
    return [pd.read_csv(RUNS / f"raw_{kind}" / f"seed{s}" / f"raw_{p}.csv") for s in SEEDS]


def cw(y):
    return 1.0 / (K * np.bincount(y, minlength=K)[y])


def stage_from_mu(mu, cuts):
    return (mu[:, None] < cuts[None, :]).sum(1)


def probs_reg(mu, sigma, cuts):
    c = norm.cdf((cuts[None, :] - mu[:, None]) / sigma)
    full = np.concatenate([np.zeros((len(mu), 1)), c, np.ones((len(mu), 1))], 1)
    return np.diff(full, axis=1)


def probs_cum(C):
    C = np.minimum.accumulate(C, axis=1)
    full = np.concatenate([np.ones((len(C), 1)), C, np.zeros((len(C), 1))], 1)
    return np.clip(-np.diff(full, axis=1), 0, None)


rv = load("reg", "val_tune")
y = rv[0]["stage"].values
w = cw(y)
off = []
for k in range(K - 1):
    tgt = y >= k + 1
    err = np.array([sum(((r["mu"].values < CUTS[k] + o) != tgt) @ w for r in rv) for o in OFFS])
    b = np.flatnonzero(np.isclose(err, err.min()))
    off.append(float(OFFS[b[np.argmin(np.abs(OFFS[b]))]]))
tuned_cuts = CUTS + np.array(off)
cv = load("cum", "val_tune")
thr = []
for k in range(K - 1):
    tgt = y >= k + 1
    err = np.array([sum(((c[f"c{k + 1}"].values >= t) != tgt) @ w for c in cv) for t in TGRID])
    b = np.flatnonzero(np.isclose(err, err.min()))
    thr.append(float(TGRID[b[np.argmin(np.abs(TGRID[b] - 0.5))]]))
json.dump({"b_offsets_log": off, "b_cutoffs_egfr": np.exp(tuned_cuts).round(2).tolist(), "c_thresholds": thr}, open(RUNS / "candidate_tuning.json", "w"), indent=1)
for p in parts:
    rr, cc = load("reg", p), load("cum", p)
    for s in range(len(SEEDS)):
        mu, sig = rr[s]["mu"].values, rr[s]["sigma"].values[0]
        C = cc[s][[f"c{k}" for k in range(1, K)]].values
        outs = {"a_reg_fixed": (probs_reg(mu, sig, CUTS), stage_from_mu(mu, CUTS)),
                "b_reg_tuned": (probs_reg(mu, sig, tuned_cuts), stage_from_mu(mu, tuned_cuts)),
                "c_cumulative": (probs_cum(C), (C >= np.array(thr)).sum(1))}
        for name, (P, pred) in outs.items():
            d = RUNS / name / f"seed{s}"
            d.mkdir(parents=True, exist_ok=True)
            o = pd.DataFrame(P, columns=[f"p{k}" for k in range(K)])
            o.insert(0, "seqn", rr[s]["seqn"].values)
            o.insert(1, "stage", rr[s]["stage"].values)
            o["pred"] = pred
            o.to_csv(d / f"pred_{p}.csv", index=False, float_format="%.6g")
print(json.load(open(RUNS / "candidate_tuning.json")))
