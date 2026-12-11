import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path

RUNS = Path(sys.argv[1])
P3 = Path(sys.argv[2])
D = Path(sys.argv[3])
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


def comb(part):
    y, i, Pt = load(fz["tree"], part)
    _, il, Pl = load(fz["linear"], part)
    assert (i == il).all()
    return y, i, fz["w"] * cum(Pt) + (1 - fz["w"]) * cum(Pl)


y, idx, C = comb("val_tune")
c = cyc.loc[idx].values
cycles = sorted(set(c))
thr, table = [], []
for k in range(K - 1):
    tgt = y >= k + 1
    worst = []
    for t in TS:
        per = []
        for cy in cycles:
            m = c == cy
            n = np.maximum(np.bincount(y[m], minlength=K), 1)
            w = 1.0 / (K * n[y[m]])
            per.append(sum(((C[s][m, k] >= t) != tgt[m]) @ w for s in range(len(SEEDS))))
        worst.append(max(per))
        table.append({"cut": k + 1, "t": float(t), "worst": max(per), **{f"err_{cy}": e for cy, e in zip(cycles, per)}})
    worst = np.array(worst)
    b = np.flatnonzero(np.isclose(worst, worst.min()))
    thr.append(float(TS[b[np.argmin(np.abs(TS[b] - 0.5))]]))
pd.DataFrame(table).to_csv(P3 / "robust_search_val_tune.csv", index=False)
json.dump({"t_robust": thr, "t_decision_rule": fz["t"], "cycles": cycles}, open(P3 / "robust_frozen.json", "w"), indent=1)
for part in ["val_tune", "test"]:
    y, idx, C = comb(part)
    full = np.concatenate([np.ones(C.shape[:-1] + (1,)), C, np.zeros(C.shape[:-1] + (1,))], -1)
    P = np.clip(-np.diff(full, axis=-1), 0, None)
    for s in range(len(SEEDS)):
        d = RUNS / "g_robust" / f"seed{s}"
        d.mkdir(parents=True, exist_ok=True)
        o = pd.DataFrame(P[s], columns=[f"p{k}" for k in range(K)])
        o.insert(0, "seqn", idx.values)
        o.insert(1, "stage", y)
        o["pred"] = (C[s] >= np.array(thr)).sum(-1)
        o.to_csv(d / f"pred_{part}.csv", index=False, float_format="%.6g")
print(json.load(open(P3 / "robust_frozen.json")))
