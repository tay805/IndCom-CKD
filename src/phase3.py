import sys
import json
import hashlib
import itertools
import numpy as np
import pandas as pd
from pathlib import Path

RUNS = Path(sys.argv[1])
OUT = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
SEEDS = [0, 1, 2, 3, 4]
K = 5
SPACE = {
    "tree_models": ["catboost", "lightgbm", "xgboost"],
    "linear_models": ["logreg", "ordinal", "mlp"],
    "weight_on_tree": [round(x, 1) for x in np.arange(0, 1.01, 0.1)],
    "thresholds": [round(x, 2) for x in np.arange(0.10, 0.901, 0.05)],
    "combination": "convex combination of cumulative probabilities P(stage>=k) of seed s of each model",
    "decision": "stage = number of cut-offs k in 1..4 with combined P(stage>=k) >= t_k",
    "threshold_fit": "each t_k chosen separately to minimise the class-weighted (1/(K n_class)) binary error at cut-off k, summed over seeds; ties -> value closest to 0.5",
    "selection": "minimum mean macro-MAE over seeds on val_tune; ties -> weight closest to 0 or 1, then first in list order",
    "tune_partition": "val_tune",
}
SP = OUT / "search_space.json"
if SP.exists():
    assert json.load(open(SP)) == SPACE, "search space changed after it was fixed"
else:
    json.dump(SPACE, open(SP, "w"), indent=1)


def load(m, part):
    ps = [pd.read_csv(RUNS / m / f"seed{s}" / f"pred_{part}.csv").set_index("seqn") for s in SEEDS]
    return ps[0]["stage"].values, ps[0].index, np.stack([p[[f"p{k}" for k in range(K)]].values for p in ps])


def cum(P):
    return P[..., ::-1].cumsum(-1)[..., ::-1][..., 1:]


def macro(y, yp):
    return np.mean([np.abs(yp[y == k] - k).mean() for k in range(K)])


def decode_thr(C, t):
    return (C >= np.asarray(t)).sum(-1)


def fit_thr(C, y):
    w = 1.0 / (K * np.bincount(y, minlength=K)[y])
    ts = np.array(SPACE["thresholds"])
    out = []
    for k in range(K - 1):
        tgt = (y >= k + 1)
        err = np.array([sum(((C[s][:, k] >= t) != tgt) @ w for s in range(len(C))) for t in ts])
        best = np.flatnonzero(np.isclose(err, err.min()))
        out.append(float(ts[best[np.argmin(np.abs(ts[best] - 0.5))]]))
    return out


methods = SPACE["tree_models"] + SPACE["linear_models"]
PARTS = [p for p in ["val_tune", "test", "extended"] if (RUNS / methods[0] / "seed0" / f"pred_{p}.csv").exists()]
DATA = {p: {m: load(m, p) for m in methods} for p in PARTS}
yv = DATA["val_tune"][methods[0]][0]
CV = {m: cum(DATA["val_tune"][m][2]) for m in methods}

grid = []
for tm, lm in itertools.product(SPACE["tree_models"], SPACE["linear_models"]):
    for w in SPACE["weight_on_tree"]:
        C = w * CV[tm] + (1 - w) * CV[lm]
        t = fit_thr(C, yv)
        mm = [macro(yv, decode_thr(C[s], t)) for s in range(len(SEEDS))]
        grid.append({"tree": tm, "linear": lm, "w": w, "t": t, "macro_mae_mean": float(np.mean(mm)), "macro_mae_sd": float(np.std(mm, ddof=1))})
g = pd.DataFrame(grid)
g["t"] = g["t"].astype(str)
g.to_csv(OUT / "search_results_val_tune.csv", index=False)
best_val = g["macro_mae_mean"].min()
cand = g[np.isclose(g["macro_mae_mean"], best_val)].copy()
cand["ext"] = np.minimum(cand["w"], 1 - cand["w"])
sel = grid[cand.sort_values("ext", kind="stable").index[0]]
FROZEN = OUT / "frozen_config.json"
if FROZEN.exists():
    fz = json.load(open(FROZEN))
    assert fz["tree"] == sel["tree"] and fz["linear"] == sel["linear"] and fz["w"] == sel["w"] and fz["t"] == sel["t"], "selection changed"
else:
    fz = {k: sel[k] for k in ["tree", "linear", "w", "t", "macro_mae_mean", "macro_mae_sd"]}
    fz["base_run_fingerprints"] = {m: json.load(open(RUNS / m / "seed0" / "done.json"))["fingerprint"] for m in methods}
    json.dump(fz, open(FROZEN, "w"), indent=1)
tm, lm, w, t = fz["tree"], fz["linear"], fz["w"], fz["t"]
t_tree = fit_thr(CV[tm], yv)
t_lin = fit_thr(CV[lm], yv)
json.dump({"t_tree_only": t_tree, "t_linear_only": t_lin}, open(OUT / "ablation_thresholds.json", "w"), indent=1)

sens = []
Cb = w * CV[tm] + (1 - w) * CV[lm]
for k in range(K - 1):
    for d in [-0.10, -0.05, 0.0, 0.05, 0.10]:
        tt = list(t)
        tt[k] = round(tt[k] + d, 2)
        mm = [macro(yv, decode_thr(Cb[s], tt)) for s in range(len(SEEDS))]
        sens.append({"param": f"t{k + 1}", "delta": d, "value": tt[k], "macro_mae_mean": np.mean(mm), "macro_mae_sd": np.std(mm, ddof=1)})
for d in [-0.2, -0.1, 0.0, 0.1, 0.2]:
    ww = round(min(1, max(0, w + d)), 1)
    C = ww * CV[tm] + (1 - ww) * CV[lm]
    mm = [macro(yv, decode_thr(C[s], t)) for s in range(len(SEEDS))]
    sens.append({"param": "w", "delta": d, "value": ww, "macro_mae_mean": np.mean(mm), "macro_mae_sd": np.std(mm, ddof=1)})
pd.DataFrame(sens).to_csv(OUT / "sensitivity_val_tune.csv", index=False)


def median_dec(C):
    return (C >= 0.5).sum(-1)


def argmax_from_cum(C):
    full = np.concatenate([np.ones(C.shape[:-1] + (1,)), C, np.zeros(C.shape[:-1] + (1,))], -1)
    return np.clip(-np.diff(full, axis=-1), 0, None)


VARIANTS = {
    "proposed": lambda D: (w * cum(D[tm][2]) + (1 - w) * cum(D[lm][2]), lambda C: decode_thr(C, t)),
    "avg_argmax": lambda D: (0.5 * cum(D[tm][2]) + 0.5 * cum(D[lm][2]), lambda C: argmax_from_cum(C).argmax(-1)),
    "comb_argmax": lambda D: (w * cum(D[tm][2]) + (1 - w) * cum(D[lm][2]), lambda C: argmax_from_cum(C).argmax(-1)),
    "comb_median": lambda D: (w * cum(D[tm][2]) + (1 - w) * cum(D[lm][2]), median_dec),
    "tree_thr": lambda D: (cum(D[tm][2]), lambda C: decode_thr(C, t_tree)),
    "linear_thr": lambda D: (cum(D[lm][2]), lambda C: decode_thr(C, t_lin)),
    "tree_median": lambda D: (cum(D[tm][2]), median_dec),
    "linear_median": lambda D: (cum(D[lm][2]), median_dec),
}
for name, fn in VARIANTS.items():
    for part in PARTS:
        D = DATA[part]
        y, idx, _ = D[tm]
        C, dec = fn(D)
        P = argmax_from_cum(C)
        yp = dec(C)
        for s in range(len(SEEDS)):
            d = RUNS / name / f"seed{s}"
            d.mkdir(parents=True, exist_ok=True)
            o = pd.DataFrame(P[s], columns=[f"p{k}" for k in range(K)])
            o.insert(0, "seqn", idx.values)
            o.insert(1, "stage", y)
            o["pred"] = yp[s]
            o.to_csv(d / f"pred_{part}.csv", index=False, float_format="%.6g")
            json.dump({"method": name, "seed": s, "derived_from": [tm, lm], "frozen_config": fz}, open(d / "derived.json", "w"), indent=1)
print(json.dumps(fz, indent=1))
print(g.sort_values("macro_mae_mean").head(10).to_string())
print(pd.DataFrame(sens).round(4).to_string())
