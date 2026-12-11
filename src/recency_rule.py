import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path

RUNS = Path(sys.argv[1])
P3 = Path(sys.argv[2])
D = Path(sys.argv[3])
TARGET = sys.argv[4]
ORDER = {"2011-2012": 0, "2013-2014": 1, "2015-2016": 2, "2017-2020": 3, "2021-2023": 4}
SEEDS = [0, 1, 2, 3, 4]
K = 5
TS = np.round(np.arange(0.10, 0.901, 0.05), 2)
fz = json.load(open(P3 / "frozen_config.json"))
cyc = pd.read_csv(D / "cohort.csv").set_index("seqn")["cycle"]


def load(m, part):
    ps = [pd.read_csv(RUNS / m / f"seed{s}" / f"pred_{part}.csv").set_index("seqn") for s in SEEDS]
    return ps[0]["stage"].values, ps[0].index, np.stack([p[[f"p{k}" for k in range(K)]].values for p in ps])


def cum(P):
    return P[..., ::-1].cumsum(-1)[..., ::-1][..., 1:]


def macro(y, yp):
    return np.mean([np.abs(yp[y == k] - k).mean() for k in range(K)])


def comb(part):
    y, i, Pt = load(fz["tree"] + "_rw", part)
    _, il, Pl = load(fz["linear"] + "_rw", part)
    assert (i == il).all()
    return y, i, fz["w"] * cum(Pt) + (1 - fz["w"]) * cum(Pl)


y, idx, C = comb("val_tune")
r = 0.5 ** (np.abs(cyc.loc[idx].map(ORDER).values - ORDER[TARGET]) - 1.0)
w = r / (K * np.bincount(y, minlength=K)[y])
thr = []
for k in range(K - 1):
    tgt = y >= k + 1
    err = np.array([sum(((C[s][:, k] >= t) != tgt) @ w for s in range(len(SEEDS))) for t in TS])
    b = np.flatnonzero(np.isclose(err, err.min()))
    thr.append(float(TS[b[np.argmin(np.abs(TS[b] - 0.5))]]))
vt = [macro(y, (C[s] >= np.array(thr)).sum(-1)) for s in range(len(SEEDS))]
json.dump({"target": TARGET, "tree": fz["tree"], "linear": fz["linear"], "w": fz["w"], "t": thr, "val_tune_macro_mae_unweighted": float(np.mean(vt))}, open(P3 / "recency_frozen.json", "w"), indent=1)
for part in ["val_tune", "test"]:
    y, idx, C = comb(part)
    full = np.concatenate([np.ones(C.shape[:-1] + (1,)), C, np.zeros(C.shape[:-1] + (1,))], -1)
    P = np.clip(-np.diff(full, axis=-1), 0, None)
    for s in range(len(SEEDS)):
        d = RUNS / "i_recency" / f"seed{s}"
        d.mkdir(parents=True, exist_ok=True)
        o = pd.DataFrame(P[s], columns=[f"p{k}" for k in range(K)])
        o.insert(0, "seqn", idx.values)
        o.insert(1, "stage", y)
        o["pred"] = (C[s] >= np.array(thr)).sum(-1)
        o.to_csv(d / f"pred_{part}.csv", index=False, float_format="%.6g")
print(json.load(open(P3 / "recency_frozen.json")))
