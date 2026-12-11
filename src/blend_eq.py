import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path

RUNS = Path(sys.argv[1])
P3 = Path(sys.argv[2])
SEEDS = [0, 1, 2, 3, 4]
K = 5
VS = [round(x, 1) for x in np.arange(0, 1.01, 0.1)]
TS = np.round(np.arange(0.10, 0.901, 0.05), 2)
EQ = sys.argv[3] if len(sys.argv) > 3 else "e_eq_thr"
NAME = sys.argv[4] if len(sys.argv) > 4 else "f_blend"
PFX = sys.argv[5] if len(sys.argv) > 5 else "blend"
fz = json.load(open(P3 / "frozen_config.json"))


def load(m, part):
    ps = [pd.read_csv(RUNS / m / f"seed{s}" / f"pred_{part}.csv").set_index("seqn") for s in SEEDS]
    return ps[0]["stage"].values, ps[0].index, np.stack([p[[f"p{k}" for k in range(K)]].values for p in ps])


def cum(P):
    return P[..., ::-1].cumsum(-1)[..., ::-1][..., 1:]


def macro(y, yp):
    return np.mean([np.abs(yp[y == k] - k).mean() for k in range(K)])


def fit_thr(C, y):
    w = 1.0 / (K * np.bincount(y, minlength=K)[y])
    out = []
    for k in range(K - 1):
        tgt = y >= k + 1
        err = np.array([sum(((C[s][:, k] >= t) != tgt) @ w for s in range(len(C))) for t in TS])
        b = np.flatnonzero(np.isclose(err, err.min()))
        out.append(float(TS[b[np.argmin(np.abs(TS[b] - 0.5))]]))
    return out


def comb(part):
    yt, it, Pt = load(fz["tree"], part)
    _, il, Pl = load(fz["linear"], part)
    _, ie, Pe = load(EQ, part)
    assert (it == il).all() and (it == ie).all()
    return yt, it, fz["w"] * cum(Pt) + (1 - fz["w"]) * cum(Pl), cum(Pe)


yv, _, Dv, Ev = comb("val_tune")
assert fit_thr(Dv, yv) == fz["t"]
grid = []
for v in VS:
    C = (1 - v) * Dv + v * Ev
    t = fit_thr(C, yv)
    mm = [macro(yv, (C[s] >= np.array(t)).sum(-1)) for s in range(len(SEEDS))]
    grid.append({"v": v, "t": t, "macro_mae_mean": float(np.mean(mm)), "macro_mae_sd": float(np.std(mm, ddof=1))})
g = pd.DataFrame(grid)
g.assign(t=g["t"].astype(str)).to_csv(P3 / f"{PFX}_search_val_tune.csv", index=False)
best = g["macro_mae_mean"].min()
sel = grid[int(np.flatnonzero(np.abs(g["macro_mae_mean"].values - best) < 1e-9)[0])]
json.dump(sel, open(P3 / f"{PFX}_frozen.json", "w"), indent=1)
for part in ["val_tune", "test"]:
    y, idx, D, E = comb(part)
    C = (1 - sel["v"]) * D + sel["v"] * E
    full = np.concatenate([np.ones(C.shape[:-1] + (1,)), C, np.zeros(C.shape[:-1] + (1,))], -1)
    P = np.clip(-np.diff(full, axis=-1), 0, None)
    for s in range(len(SEEDS)):
        d = RUNS / NAME / f"seed{s}"
        d.mkdir(parents=True, exist_ok=True)
        o = pd.DataFrame(P[s], columns=[f"p{k}" for k in range(K)])
        o.insert(0, "seqn", idx.values)
        o.insert(1, "stage", y)
        o["pred"] = (C[s] >= np.array(sel["t"])).sum(-1)
        o.to_csv(d / f"pred_{part}.csv", index=False, float_format="%.6g")
print(sel)
