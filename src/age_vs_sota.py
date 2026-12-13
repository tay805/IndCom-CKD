import sys
import numpy as np
import pandas as pd
from pathlib import Path
SOTA = Path(sys.argv[1])
OURS = Path(sys.argv[2])
AGE = Path(sys.argv[3])
OUT = Path(sys.argv[4])
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(20261213)
ST = {0: "G1", 1: "G2", 2: "G3a", 3: "G3b", 4: "G4-5"}
age = pd.read_csv(AGE).set_index("seqn")["age"]
s = pd.read_csv(SOTA)
o = pd.read_csv(OURS)
o = o[o.method == "prob_age"][["seqn", "stage", "seed", "alpha", "method", "covered", "size"]].assign(noncontig=0)
D = pd.concat([s[s.method != "cc_lac_hull"], o])
D["ageb"] = pd.cut(age.loc[D.seqn].values, [17, 39, 59, 200], labels=["18-39", "40-59", "60+"]).astype(str)


def wilson(p, n, z=1.959964):
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def perm(d, B=10000):
    f = rng.choice([-1, 1], size=(B, len(d)))
    return float((np.abs((f * d).mean(1)) >= abs(d.mean()) - 1e-12).mean())


def holm(p):
    p = np.asarray(p)
    adj, run = np.empty(len(p)), 0.0
    for r, i in enumerate(np.argsort(p)):
        run = max(run, min(1.0, (len(p) - r) * p[i]))
        adj[i] = run
    return adj


cells, summ, tests = [], [], []
for a, ga in D[D.alpha.isin([0.05, 0.1])].groupby("alpha"):
    pp = ga.groupby(["method", "seqn", "stage", "ageb"])[["covered", "size", "noncontig"]].mean().reset_index()
    for m, g in pp.groupby("method"):
        cs = []
        for (y, b), gc in g.groupby(["stage", "ageb"]):
            lo, hi = wilson(gc.covered.mean(), len(gc))
            cells.append({"alpha": a, "method": m, "stage": ST[y], "age": b, "n": len(gc), "coverage": gc.covered.mean(), "lo": lo, "hi": hi})
            if len(gc) >= 30:
                cs.append(gc.covered.mean())
        r = {"alpha": a, "method": m, "coverage": g.covered.mean(), "width": g["size"].mean(), "noncontig": g.noncontig.mean(), "worst_cell_n30": min(cs)}
        for y in range(5):
            r[f"cov_{ST[y]}"] = g[g.stage == y].covered.mean()
        r["cov_G1_60plus"] = g[(g.stage == 0) & (g.ageb == "60+")].covered.mean()
        summ.append(r)
    ref = pp[pp.method == "prob_age"].set_index("seqn").sort_index()
    rows = []
    for m in [x for x in pp.method.unique() if x != "prob_age"]:
        e = pp[pp.method == m].set_index("seqn").loc[ref.index]
        sel = ((ref.stage == 0) & (ref.ageb == "60+")).values
        sev = (ref.stage == 4).values
        for name, d in [("G1 60+ coverage", ref.covered.values[sel] - e.covered.values[sel]), ("G4-5 coverage", ref.covered.values[sev] - e.covered.values[sev]), ("width", ref["size"].values - e["size"].values)]:
            ci = np.percentile([rng.choice(d, len(d)).mean() for _ in range(2000)], [2.5, 97.5])
            rows.append({"alpha": a, "other": m, "endpoint": name, "diff_ours_minus_other": d.mean(), "ci_lo": ci[0], "ci_hi": ci[1], "p": perm(d)})
    t = pd.DataFrame(rows)
    t["p_holm_over_comparators"] = t.groupby("endpoint")["p"].transform(lambda x: holm(x.values))
    tests.append(t)
pd.DataFrame(cells).to_csv(OUT / "coverage_stage_age.csv", index=False)
S = pd.DataFrame(summ)
S.to_csv(OUT / "summary.csv", index=False)
T = pd.concat(tests)
T.to_csv(OUT / "tests_prob_age_vs_others.csv", index=False)
pd.set_option("display.width", 250)
print(S[S.alpha == 0.1].round(3).to_string(index=False))
print(T[T.alpha == 0.1].round(4).to_string(index=False))
