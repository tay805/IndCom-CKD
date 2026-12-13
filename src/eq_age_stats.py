import sys
import numpy as np
import pandas as pd
from pathlib import Path
I = Path(sys.argv[1])
rng = np.random.default_rng(20261213)
D = pd.read_csv(I / "per_person_seed.csv.gz")
D["ageb"] = pd.cut(D.age, [17, 39, 59, 200], labels=["18-39", "40-59", "60+"]).astype(str)
ST = {0: "G1", 1: "G2", 2: "G3a", 3: "G3b", 4: "G4-5"}


def wilson(p, n, z=1.959964):
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def perm(d, B=10000):
    f = rng.choice([-1, 1], size=(B, len(d)))
    return float((np.abs((f * d).mean(1)) >= abs(d.mean()) - 1e-12).mean())


cells, stages, tests = [], [], []
for a, ga in D.groupby("alpha"):
    pp = ga.groupby(["method", "fold", "seqn", "stage", "ageb"])[["covered", "size"]].mean().reset_index()
    for m, g in pp.groupby("method"):
        for (y, b), gc in g.groupby(["stage", "ageb"]):
            lo, hi = wilson(gc.covered.mean(), len(gc))
            cells.append({"alpha": a, "method": m, "stage": ST[y], "age": b, "n": len(gc), "coverage": gc.covered.mean(), "lo": lo, "hi": hi, "width": gc["size"].mean()})
        for y, gs in g.groupby("stage"):
            lo, hi = wilson(gs.covered.mean(), len(gs))
            stages.append({"alpha": a, "method": m, "stage": ST[y], "n": len(gs), "coverage": gs.covered.mean(), "lo": lo, "hi": hi, "width": gs["size"].mean()})
        stages.append({"alpha": a, "method": m, "stage": "all", "n": len(g), "coverage": g.covered.mean(), "lo": np.nan, "hi": np.nan, "width": g["size"].mean()})
    for NEW, REF in [(sys.argv[2], "opi_cond"), (sys.argv[2], sys.argv[3])]:
        ref = pp[pp.method == REF].set_index(["fold", "seqn"]).sort_index()
        e = pp[pp.method == NEW].set_index(["fold", "seqn"]).loc[ref.index]
        sel = ((ref.stage == 0) & (ref.ageb == "60+")).values
        dc = e.covered.values[sel] - ref.covered.values[sel]
        ds = e["size"].values - ref["size"].values
        bc = np.percentile([rng.choice(dc, len(dc)).mean() for _ in range(2000)], [2.5, 97.5])
        bs = np.percentile([rng.choice(ds, len(ds)).mean() for _ in range(2000)], [2.5, 97.5])
        p1, p2 = perm(dc), perm(ds)
        o = np.argsort([p1, p2])
        ps = [p1, p2]
        adj = [0, 0]
        run = 0
        for r, i in enumerate(o):
            run = max(run, min(1, (2 - r) * ps[i]))
            adj[i] = run
        tests.append({"alpha": a, "new": NEW, "ref": REF, "endpoint": "G1 age 60+ coverage", "diff_new_minus_ref": dc.mean(), "ci_lo": bc[0], "ci_hi": bc[1], "p": p1, "p_holm": adj[0]})
        tests.append({"alpha": a, "new": NEW, "ref": REF, "endpoint": "overall width", "diff_new_minus_ref": ds.mean(), "ci_lo": bs[0], "ci_hi": bs[1], "p": p2, "p_holm": adj[1]})
C, S, T = pd.DataFrame(cells), pd.DataFrame(stages), pd.DataFrame(tests)
C.to_csv(I / "coverage_stage_age.csv", index=False)
S.to_csv(I / "coverage_stage.csv", index=False)
T.to_csv(I / "tests.csv", index=False)
pd.set_option("display.width", 200)
for a in [0.1]:
    c = C[(C.alpha == a) & (C.n >= 30)]
    print(c.pivot_table(index=["stage", "age"], columns="method", values="coverage").round(3).join(c[c.method == sys.argv[2]].set_index(["stage", "age"])["n"]).to_string())
    print(c.groupby("method").coverage.min().round(3).to_string())
    print(S[S.alpha == a].pivot_table(index="stage", columns="method", values=["coverage", "hi", "width"]).round(3).to_string())
print(T.round(4).to_string())
