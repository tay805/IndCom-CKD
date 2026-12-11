import sys
import numpy as np
import pandas as pd
from pathlib import Path

OUT = Path(sys.argv[1])
INS = sys.argv[2:]
REF = "cc_lac_hull"
K = 5
rng = np.random.default_rng(20261211)
R = pd.concat([pd.read_csv(Path(d) / "per_person_seed.csv.gz").assign(src=d) for d in INS])
OUT.mkdir(parents=True, exist_ok=True)


def wilson(p, n, z=1.959964):
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def perm(d, B=10000):
    f = rng.choice([-1, 1], size=(B, len(d)))
    return float((np.abs((f * d).mean(1)) >= abs(d.mean()) - 1e-12).mean())


def holm(p):
    p = np.asarray(p)
    o = np.argsort(p)
    adj, run = np.empty(len(p)), 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (len(p) - r) * p[i]))
        adj[i] = run
    return adj


cs, ts = [], []
for a, ga in R.groupby("alpha"):
    pp = ga.groupby(["method", "src", "seqn", "stage"])[["covered", "size", "noncontig"]].mean().reset_index()
    for m, g in pp.groupby("method"):
        r = {"alpha": a, "method": m, "coverage": g["covered"].mean(), "size": g["size"].mean(), "noncontig_share": g["noncontig"].mean()}
        for k in range(K):
            gk = g[g.stage == k]
            lo, hi = wilson(gk["covered"].mean(), len(gk))
            r.update({f"cov_G{k}": gk["covered"].mean(), f"cov_G{k}_lo": lo, f"cov_G{k}_hi": hi, f"n_G{k}": len(gk), f"size_G{k}": gk["size"].mean()})
        r["worst_stage_cov"] = min(r[f"cov_G{k}"] for k in range(K))
        r["stages_ci_below_target"] = sum(r[f"cov_G{k}_hi"] < 1 - a for k in range(K))
        cs.append(r)
    ref = pp[pp.method == REF].set_index(["src", "seqn"]).sort_index()
    tr = []
    for m in [x for x in pp.method.unique() if x != REF]:
        o = pp[pp.method == m].set_index(["src", "seqn"]).loc[ref.index]
        sev = (ref.stage == K - 1).values
        dc = ref["covered"].values[sev] - o["covered"].values[sev]
        ds = ref["size"].values - o["size"].values
        bc = np.percentile([rng.choice(dc, len(dc)).mean() for _ in range(2000)], [2.5, 97.5])
        st = ref.stage.values
        idx = [np.flatnonzero(st == k) for k in range(K)]
        bs = np.percentile([np.concatenate([ds[rng.choice(i, len(i))] for i in idx]).mean() for _ in range(2000)], [2.5, 97.5])
        tr.append({"alpha": a, "other": m, "g45_cov_diff_ours_minus_other": dc.mean(), "g45_ci_lo": bc[0], "g45_ci_hi": bc[1], "g45_p": perm(dc),
                   "size_diff_ours_minus_other": ds.mean(), "size_ci_lo": bs[0], "size_ci_hi": bs[1], "size_p": perm(ds)})
    t = pd.DataFrame(tr)
    t["g45_p_holm"] = holm(t["g45_p"])
    t["size_p_holm"] = holm(t["size_p"])
    ts.append(t)
C, T = pd.DataFrame(cs), pd.concat(ts)
C.to_csv(OUT / "coverage_summary.csv", index=False)
T.to_csv(OUT / "paired_tests_ours_vs_sota.csv", index=False)
pd.set_option("display.width", 250)
for a in [0.10, 0.05]:
    print("alpha", a)
    print(C[C.alpha == a][["method", "coverage", "size", "noncontig_share", "worst_stage_cov", "stages_ci_below_target"] + [f"cov_G{k}" for k in range(K)]].round(3).to_string(index=False))
    print(T[T.alpha == a].drop(columns="alpha").round(4).to_string(index=False))
