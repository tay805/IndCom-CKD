import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path

D = Path(sys.argv[1])
OUT = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(D / "cohort.csv").set_index("seqn")
sp = pd.read_csv(D / "split.csv").set_index("seqn")
feats = json.load(open(D / "features.json"))["features"]
a = df.loc[sp.index[sp["partition"] == "train"], feats]
rows = []
for cyc in ["2011-2012", "2013-2014", "2015-2016", "2017-2020"]:
    b = df.loc[sp.index[(sp["cycle"] == cyc) & (sp["partition"].isin(["val_tune", "test"]))], feats]
    for f in feats:
        sd = np.sqrt((a[f].var() + b[f].var()) / 2)
        rows.append({"cycle": cyc, "feature": f, "smd_vs_train": (b[f].mean() - a[f].mean()) / sd if sd > 0 else 0.0,
                     "missing_train": a[f].isna().mean(), "missing_cycle": b[f].isna().mean()})
r = pd.DataFrame(rows)
r.to_csv(OUT / "input_shift_smd.csv", index=False)
pv = r.pivot(index="feature", columns="cycle", values="smd_vs_train")
pv = pv.reindex(pv["2017-2020"].abs().sort_values(ascending=False).index)
print(pv.head(15).round(3).to_string())
