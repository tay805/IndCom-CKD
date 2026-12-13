import sys
import pandas as pd
from pathlib import Path
SETS, COHORT, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)
d = pd.read_csv(SETS)
c = pd.read_csv(COHORT, usecols=["seqn", "age"])
d = d[(d.alpha == 0.1) & d.method.isin(["sc_shift", "w_oaps"])].merge(c, on="seqn")
rows = []
for m, g in d.groupby("method"):
    sel = (g.stage == 0) & (g.age >= 60)
    rows.append({"alpha": 0.1, "method": m, "coverage": g.covered.mean(), "width": g["size"].mean(), "cov_G4-5": g[g.stage == 4].covered.mean(),
                 "cov_G1_60plus": g[sel].covered.mean(), "n_G1_60plus": g[sel].seqn.nunique()})
r = pd.DataFrame(rows)
r.to_csv(OUT / "shift_weighted_g1_60plus.csv", index=False)
print(r.round(3).to_string(index=False))
