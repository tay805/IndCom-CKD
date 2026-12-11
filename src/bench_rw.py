import sys
import os
import json
import time
import hashlib
import resource
import numpy as np
import pandas as pd
from pathlib import Path

METHOD = sys.argv[1]
SEED = int(sys.argv[2])
D = Path(sys.argv[3])
TARGET = sys.argv[5]
ORDER = {"2011-2012": 0, "2013-2014": 1, "2015-2016": 2, "2017-2020": 3, "2021-2023": 4}
OUT = Path(sys.argv[4]) / f"{METHOD}_rw" / f"seed{SEED}"
THREADS = 4
os.environ["OMP_NUM_THREADS"] = str(THREADS)

CFG = {
    "classes": 5,
    "class_weight": "balanced",
    "impute": "median+indicator",
    "scale": "standard",
    "decision": "argmax",
    "threads": THREADS,
    "boost_lr": 0.05,
    "boost_max_rounds": 2000,
    "boost_patience": 100,
    "rf_trees": 500,
    "linear_C": 1.0,
    "nn_lr": 1e-4,
    "nn_wd": 1e-5,
    "nn_batch": 256,
    "nn_max_epochs": 200,
    "nn_patience": 20,
    "mlp_hidden": [256, 256, 256],
    "mlp_dropout": 0.1,
    "ftt_d": 96,
    "ftt_blocks": 3,
    "ftt_heads": 8,
    "ftt_dropout": 0.1,
    "proximity_base": 0.5,
}


OUT.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(D / "cohort.csv").set_index("seqn")
sp = pd.read_csv(D / "split.csv").set_index("seqn")
feats = json.load(open(D / "features.json"))["features"]
parts = {p: sp.index[sp["partition"] == p] for p in ["train", "val_select", "val_tune", "test", "extended"]}
parts = {p: i for p, i in parts.items() if len(i)}


def data_hash(idx):
    h = hashlib.sha256()
    h.update(pd.util.hash_pandas_object(df.loc[idx, feats + ["stage"]], index=True).values.tobytes())
    return h.hexdigest()


def train_fingerprint():
    h = hashlib.sha256()
    for p in ["train", "val_select"]:
        h.update(data_hash(parts[p]).encode())
    h.update(json.dumps(feats).encode())
    h.update(Path(__file__).read_bytes())
    h.update(json.dumps(CFG, sort_keys=True).encode())
    h.update(TARGET.encode())
    return h.hexdigest()


FP = train_fingerprint()
MODEL = OUT / "model.pt"
trained = MODEL.exists() and (OUT / "done.json").exists() and json.load(open(OUT / "done.json"))["fingerprint"] == FP
HASH = {p: data_hash(i) for p, i in parts.items()}
todo = [p for p in parts if not (trained and (OUT / f"pred_{p}.json").exists() and json.load(open(OUT / f"pred_{p}.json")) == {"fingerprint": FP, "data": HASH[p]})]
if not todo:
    print("skip", METHOD, SEED)
    sys.exit(0)
Xr = {p: df.loc[i, feats].astype(float) for p, i in parts.items()}
Y = {p: df.loc[i, "stage"].values.astype(int) for p, i in parts.items()}
med = Xr["train"].median()
miss_cols = [c for c in feats if Xr["train"][c].isna().any()]


def prep(x):
    ind = x[miss_cols].isna().astype(float).add_suffix("_missing")
    return pd.concat([x.fillna(med), ind], axis=1)


Xi = {p: prep(x) for p, x in Xr.items()}
mu = Xi["train"].mean()
sd = Xi["train"].std().replace(0, 1)
X = {p: ((x - mu) / sd).values.astype(np.float32) for p, x in Xi.items()}
K = CFG["classes"]
cnt = np.bincount(Y["train"], minlength=K)
cw = len(Y["train"]) / (K * cnt)
R = {p: CFG["proximity_base"] ** (np.abs(df.loc[i, "cycle"].map(ORDER).values - ORDER[TARGET]) - 1.0) for p, i in parts.items()}
SW = {p: cw[y] * R[p] for p, y in Y.items()}
info_r = {p: sorted(set(np.round(r, 4).tolist())) for p, r in R.items()}
np.random.seed(SEED)
rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
info = {}


def ordinal_fit(x, y, w, C):
    from scipy.optimize import minimize
    from scipy.special import expit
    n, p = x.shape

    def unpack(z):
        b = z[:p]
        t = np.cumsum(np.concatenate([[z[p]], np.exp(z[p + 1:])]))
        return b, t

    def f(z):
        b, t = unpack(z)
        eta = x @ b
        tt = np.concatenate([[-np.inf], t, [np.inf]])
        up = tt[y + 1] - eta
        lo = tt[y] - eta
        Fu, Fl = expit(up), expit(lo)
        pr = np.clip(Fu - Fl, 1e-12, None)
        fu = np.where(np.isfinite(up), Fu * (1 - Fu), 0.0)
        fl = np.where(np.isfinite(lo), Fl * (1 - Fl), 0.0)
        loss = -(w * np.log(pr)).sum() + 0.5 / C * (b @ b)
        g_eta = w * (fu - fl) / pr
        gb = x.T @ g_eta + b / C
        gt = np.zeros(K - 1)
        for k in range(K - 1):
            gt[k] = -(w * (fu * (y == k) - fl * (y == k + 1)) / pr).sum()
        J = np.zeros((K - 1, K - 1))
        J[:, 0] = 1
        for m in range(1, K - 1):
            J[m:, m] = np.exp(z[p + m])
        return loss, np.concatenate([gb, gt @ J])

    z0 = np.concatenate([np.zeros(p), [-1.0], np.zeros(K - 2)])
    r = minimize(f, z0, jac=True, method="L-BFGS-B", options={"maxiter": 5000})
    return unpack(r.x), r.nit


def ordinal_proba(model, x):
    from scipy.special import expit
    b, t = model
    c = expit(t[None, :] - (x @ b)[:, None])
    c = np.concatenate([np.zeros((len(x), 1)), c, np.ones((len(x), 1))], axis=1)
    return np.diff(c, axis=1)


def torch_train(make, xtr, ytr, xva, yva):
    import torch
    torch.manual_seed(SEED)
    torch.set_num_threads(THREADS)
    net = make()
    opt = torch.optim.AdamW(net.parameters(), lr=CFG["nn_lr"], weight_decay=CFG["nn_wd"])
    ce = torch.nn.CrossEntropyLoss(reduction="none")
    xt, yt = torch.tensor(xtr), torch.tensor(ytr)
    xv, yv = torch.tensor(xva), torch.tensor(yva)
    wtr = torch.tensor(SW["train"], dtype=torch.float32)
    wva = torch.tensor(SW["val_select"], dtype=torch.float32)

    def lossf(out, y, w):
        return (ce(out, y) * w).sum() / w.sum()
    g = torch.Generator().manual_seed(SEED)
    best, bad, state, ep_best = np.inf, 0, None, 0
    for ep in range(CFG["nn_max_epochs"]):
        net.train()
        perm = torch.randperm(len(xt), generator=g)
        for i in range(0, len(xt), CFG["nn_batch"]):
            idx = perm[i:i + CFG["nn_batch"]]
            opt.zero_grad()
            l = lossf(net(xt[idx]), yt[idx], wtr[idx])
            l.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            vl = lossf(net(xv), yv, wva).item()
        if vl < best - 1e-6:
            best, bad, ep_best = vl, 0, ep + 1
            state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= CFG["nn_patience"]:
                break
    net.load_state_dict(state)
    net.eval()
    info["best_epoch"] = ep_best
    info["epochs_run"] = ep + 1
    info["params"] = int(sum(p.numel() for p in net.parameters()))
    return net


def make_mlp(p):
    import torch.nn as nn
    layers, d = [], p
    for h in CFG["mlp_hidden"]:
        layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(CFG["mlp_dropout"])]
        d = h
    layers.append(nn.Linear(d, K))
    return nn.Sequential(*layers)


def make_ftt(p):
    import torch
    import torch.nn as nn

    class FTT(nn.Module):
        def __init__(self):
            super().__init__()
            d = CFG["ftt_d"]
            self.w = nn.Parameter(torch.randn(p, d) * 0.02)
            self.b = nn.Parameter(torch.zeros(p, d))
            self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.02)
            layer = nn.TransformerEncoderLayer(d, CFG["ftt_heads"], 4 * d // 3 * 2, CFG["ftt_dropout"], batch_first=True, norm_first=True, activation="gelu")
            self.enc = nn.TransformerEncoder(layer, CFG["ftt_blocks"], enable_nested_tensor=False)
            self.head = nn.Sequential(nn.LayerNorm(d), nn.ReLU(), nn.Linear(d, K))

        def forward(self, x):
            t = x[:, :, None] * self.w[None] + self.b[None]
            t = torch.cat([self.cls.expand(len(x), -1, -1), t], 1)
            return self.head(self.enc(t)[:, 0])
    return FTT()


xtr, ytr, xva, yva = X["train"], Y["train"], X["val_select"], Y["val_select"]
if trained:
    import torch
    if METHOD in ("mlp", "ftt"):
        obj = (make_mlp if METHOD == "mlp" else make_ftt)(X["train"].shape[1])
        obj.load_state_dict(torch.load(MODEL))
        obj.eval()
    else:
        obj = torch.load(MODEL, weights_only=False)
    info = json.load(open(OUT / "done.json"))
else:
    t0 = time.perf_counter()
    if METHOD == "logreg":
        from sklearn.linear_model import LogisticRegression
        m = LogisticRegression(C=CFG["linear_C"], max_iter=5000)
        m.fit(xtr, ytr, sample_weight=SW["train"])
        obj = m
        info["params"] = int(m.coef_.size + m.intercept_.size)
    elif METHOD == "ordinal":
        obj, nit = ordinal_fit(xtr.astype(np.float64), ytr, SW["train"], CFG["linear_C"])
        info["params"] = int(xtr.shape[1] + K - 1)
        info["iterations"] = int(nit)
    elif METHOD == "rf":
        from sklearn.ensemble import RandomForestClassifier
        m = RandomForestClassifier(n_estimators=CFG["rf_trees"], n_jobs=THREADS, random_state=SEED)
        m.fit(xtr, ytr, sample_weight=SW["train"])
        obj = m
        info["params"] = int(sum(e.tree_.node_count for e in m.estimators_))
    elif METHOD == "xgboost":
        import xgboost as xgb
        m = xgb.XGBClassifier(n_estimators=CFG["boost_max_rounds"], learning_rate=CFG["boost_lr"], early_stopping_rounds=CFG["boost_patience"],
                              objective="multi:softprob", eval_metric="mlogloss", n_jobs=THREADS, random_state=SEED, tree_method="hist")
        m.fit(xtr, ytr, sample_weight=SW["train"], eval_set=[(xva, yva)], sample_weight_eval_set=[SW["val_select"]], verbose=False)
        obj = m
        info["best_iteration"] = int(m.best_iteration)
        info["params"] = int(m.get_booster().trees_to_dataframe().shape[0])
    elif METHOD == "lightgbm":
        import lightgbm as lgb
        m = lgb.LGBMClassifier(n_estimators=CFG["boost_max_rounds"], learning_rate=CFG["boost_lr"], n_jobs=THREADS, random_state=SEED, verbose=-1)
        m.fit(xtr, ytr, sample_weight=SW["train"], eval_set=[(xva, yva)], eval_sample_weight=[SW["val_select"]],
              callbacks=[lgb.early_stopping(CFG["boost_patience"], verbose=False)])
        obj = m
        info["best_iteration"] = int(m.best_iteration_)
        info["params"] = int(m.booster_.trees_to_dataframe().shape[0])
    elif METHOD == "catboost":
        from catboost import CatBoostClassifier, Pool
        m = CatBoostClassifier(iterations=CFG["boost_max_rounds"], learning_rate=CFG["boost_lr"], loss_function="MultiClass", thread_count=THREADS,
                               random_seed=SEED, od_type="Iter", od_wait=CFG["boost_patience"], use_best_model=True, verbose=False, allow_writing_files=False)
        m.fit(Pool(xtr, ytr, weight=SW["train"]), eval_set=Pool(xva, yva, weight=SW["val_select"]))
        obj = m
        info["best_iteration"] = int(m.get_best_iteration())
        info["params"] = int(m.tree_count_ * (2 ** (m.get_all_params()["depth"] + 1) - 1))
    elif METHOD == "mlp":
        obj = torch_train(lambda: make_mlp(xtr.shape[1]), xtr, ytr, xva, yva)
    elif METHOD == "ftt":
        obj = torch_train(lambda: make_ftt(xtr.shape[1]), xtr, ytr, xva, yva)
    else:
        raise ValueError(METHOD)
    info["train_seconds"] = time.perf_counter() - t0
    info["peak_rss_train_mb"] = (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - rss0) / 1024
    import torch
    torch.save(obj.state_dict() if METHOD in ("mlp", "ftt") else obj, MODEL)


def predict(x):
    if METHOD == "ordinal":
        return ordinal_proba(obj, x.astype(np.float64))
    if METHOD in ("mlp", "ftt"):
        import torch
        with torch.no_grad():
            return torch.softmax(obj(torch.tensor(x)), 1).numpy()
    return obj.predict_proba(x)


for p in todo:
    t1 = time.perf_counter()
    pr = predict(X[p])
    if p == "val_tune" and not trained:
        info["infer_seconds_val_tune"] = time.perf_counter() - t1
        info["infer_ms_per_1000"] = info["infer_seconds_val_tune"] / len(X[p]) * 1e6
    o = pd.DataFrame(pr, columns=[f"p{k}" for k in range(K)])
    o.insert(0, "seqn", parts[p].values)
    o.insert(1, "stage", Y[p])
    o.to_csv(OUT / f"pred_{p}.csv", index=False, float_format="%.6g")
    json.dump({"fingerprint": FP, "data": HASH[p]}, open(OUT / f"pred_{p}.json", "w"))
if not trained:
    info["peak_rss_total_mb"] = (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - rss0) / 1024
    info["rss_baseline_mb"] = rss0 / 1024
    info["n_inputs"] = int(xtr.shape[1])
    info.update({"method": METHOD, "seed": SEED, "fingerprint": FP, "config": CFG, "target": TARGET, "proximity_weights": info_r})
    json.dump(info, open(OUT / "done.json", "w"), indent=1)
print(METHOD, SEED, "retrained" if not trained else "reused model", "predicted:", ",".join(todo))
