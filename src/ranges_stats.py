import sys
import numpy as np
import pandas as pd
from pathlib import Path

OUT = Path(sys.argv[1])
INS = sys.argv[2:] or [str(OUT)]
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
    obs = d.mean()
    f = rng.choice([-1, 1], size=(B, len(d)))
    return float((np.abs((f * d).mean(1)) >= abs(obs) - 1e-12).mean())


def boot(d, st, B=2000):
    idx = [np.flatnonzero(st == k) for k in range(K)]
    out = []
    for _ in range(B):
        out.append(np.concatenate([d[rng.choice(i, len(i))] for i in idx if len(i)]).mean())
    return np.percentile(out, [2.5, 97.5])


def holm(p):
    p = np.asarray(p)
    o = np.argsort(p)
    adj, run = np.empty(len(p)), 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (len(p) - r) * p[i]))
        adj[i] = run
    return adj


cov_rows, test_rows = [], []
for a, ga in R.groupby("alpha"):
    pp = ga.groupby(["method", "src", "seqn", "stage"])[["covered", "size"]].mean().reset_index()
    for m, g in pp.groupby("method"):
        r = {"alpha": a, "method": m, "coverage": g["covered"].mean(), "size": g["size"].mean()}
        for k in range(K):
            gk = g[g.stage == k]
            lo, hi = wilson(gk["covered"].mean(), len(gk))
            r.update({f"cov_G{k}": gk["covered"].mean(), f"cov_G{k}_lo": lo, f"cov_G{k}_hi": hi, f"n_G{k}": len(gk), f"size_G{k}": gk["size"].mean()})
        r["all_stages_ci_reach_target"] = all(r[f"cov_G{k}_hi"] >= 1 - a for k in range(K))
        cov_rows.append(r)
    ref = pp[pp.method == REF].set_index(["src", "seqn"]).sort_index()
    tr = []
    for m in [x for x in pp.method.unique() if x != REF]:
        o = pp[pp.method == m].set_index(["src", "seqn"]).loc[ref.index]
        sev = (ref.stage == K - 1).values
        dc = ref["covered"].values[sev] - o["covered"].values[sev]
        ds = ref["size"].values - o["size"].values
        ci_c = np.percentile([rng.choice(dc, len(dc)).mean() for _ in range(2000)], [2.5, 97.5])
        ci_s = boot(ds, ref.stage.values)
        tr.append({"alpha": a, "other": m, "g45_cov_diff": dc.mean(), "g45_ci_lo": ci_c[0], "g45_ci_hi": ci_c[1], "g45_p": perm(dc),
                   "size_diff": ds.mean(), "size_ci_lo": ci_s[0], "size_ci_hi": ci_s[1], "size_p": perm(ds)})
    t = pd.DataFrame(tr)
    t["g45_p_holm"] = holm(t["g45_p"])
    t["size_p_holm"] = holm(t["size_p"])
    test_rows.append(t)
C = pd.DataFrame(cov_rows)
T = pd.concat(test_rows)
C.to_csv(OUT / "coverage_summary.csv", index=False)
T.to_csv(OUT / "paired_tests_vs_cc_lac_hull.csv", index=False)
pd.set_option("display.width", 250)
print(C[C.alpha == 0.10][["method", "coverage", "size"] + [f"cov_G{k}" for k in range(K)] + ["cov_G4_lo", "all_stages_ci_reach_target"]].round(3).to_string(index=False))
print(T[T.alpha == 0.10].round(4).to_string(index=False))
print(C[C.method == REF][["alpha", "coverage", "size"] + [f"cov_G{k}" for k in range(K)] + ["all_stages_ci_reach_target"]].round(3).to_string(index=False))
