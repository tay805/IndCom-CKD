import sys
import json
import time
import hashlib
import numpy as np
import pandas as pd
from pathlib import Path
from catboost import CatBoostRegressor, CatBoostClassifier, Pool

METHOD = sys.argv[1]
SEED = int(sys.argv[2])
D = Path(sys.argv[3])
OUT = Path(sys.argv[4]) / f"raw_{METHOD}" / f"seed{SEED}"
CFG = {"lr": 0.05, "max_rounds": 2000, "patience": 100, "threads": 4, "classes": 5, "class_weight": "balanced", "impute": "median+indicator", "scale": "standard"}
K = CFG["classes"]
df = pd.read_csv(D / "cohort.csv").set_index("seqn")
sp = pd.read_csv(D / "split.csv").set_index("seqn")
feats = json.load(open(D / "features.json"))["features"]
parts = {p: sp.index[sp["partition"] == p] for p in ["train", "val_select", "val_tune", "test", "extended"]}
parts = {p: i for p, i in parts.items() if len(i)}


def dh(idx):
    return hashlib.sha256(pd.util.hash_pandas_object(df.loc[idx, feats + ["stage", "egfr", "serum_creatinine_mg_dl"]], index=True).values.tobytes()).hexdigest()


h = hashlib.sha256()
for p in parts:
    h.update(dh(parts[p]).encode())
h.update(Path(__file__).read_bytes())
h.update(json.dumps(CFG, sort_keys=True).encode())
FP = h.hexdigest()
if (OUT / "done.json").exists() and json.load(open(OUT / "done.json"))["fingerprint"] == FP:
    print("skip", METHOD, SEED)
    sys.exit(0)
OUT.mkdir(parents=True, exist_ok=True)
Xr = {p: df.loc[i, feats].astype(float) for p, i in parts.items()}
Y = {p: df.loc[i, "stage"].values.astype(int) for p, i in parts.items()}
E = {p: np.log(df.loc[i, "egfr"].values) for p, i in parts.items()}
S = {p: np.log(df.loc[i, "serum_creatinine_mg_dl"].values) for p, i in parts.items()}
med = Xr["train"].median()
miss = [c for c in feats if Xr["train"][c].isna().any()]
Xi = {p: pd.concat([x.fillna(med), x[miss].isna().astype(float).add_suffix("_missing")], axis=1) for p, x in Xr.items()}
mu, sd = Xi["train"].mean(), Xi["train"].std().replace(0, 1)
X = {p: ((x - mu) / sd).values.astype(np.float32) for p, x in Xi.items()}
cnt = np.bincount(Y["train"], minlength=K)
cw = len(Y["train"]) / (K * cnt)
W = {p: cw[y] for p, y in Y.items()}
info = {"method": METHOD, "seed": SEED, "fingerprint": FP, "config": CFG}
t0 = time.perf_counter()
common = dict(iterations=CFG["max_rounds"], learning_rate=CFG["lr"], thread_count=CFG["threads"], random_seed=SEED, od_type="Iter",
              od_wait=CFG["patience"], use_best_model=True, verbose=False, allow_writing_files=False)
out = {}
m = CatBoostRegressor(loss_function="RMSEWithUncertainty", **common)
m.fit(Pool(X["train"], S["train"], weight=W["train"]), eval_set=Pool(X["val_select"], S["val_select"], weight=W["val_select"]))
rv = m.predict(X["val_select"], prediction_type="RawFormulaVal")
z = (S["val_select"] - rv[:, 0]) / np.exp(rv[:, 1])
info.update({"best_iteration": int(m.get_best_iteration()), "val_select_z_sd": float(np.sqrt(np.average(z ** 2, weights=W["val_select"]))), "val_select_median_sigma": float(np.median(np.exp(rv[:, 1]))), "params": int(m.tree_count_ * (2 ** (m.get_all_params()["depth"] + 1) - 1))})
for p in parts:
    rp = m.predict(X[p], prediction_type="RawFormulaVal")
    out[p] = pd.DataFrame({"mu": rp[:, 0], "sigma": np.exp(rp[:, 1]), "age": df.loc[parts[p], "age"].values, "female": df.loc[parts[p], "female"].values, "log_scr": S[p]})
info["train_seconds"] = time.perf_counter() - t0
for p, o in out.items():
    o.insert(0, "seqn", parts[p].values)
    o.insert(1, "stage", Y[p])
    o.insert(2, "log_egfr", E[p])
    o.to_csv(OUT / f"raw_{p}.csv", index=False, float_format="%.6g")
json.dump(info, open(OUT / "done.json", "w"), indent=1)
print(METHOD, SEED, {k: v for k, v in info.items() if k not in ("config", "fingerprint")})
