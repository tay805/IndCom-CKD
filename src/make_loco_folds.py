import sys
import json
import shutil
import pandas as pd
from pathlib import Path

SRC = Path(sys.argv[1])
OUT = Path(sys.argv[2])
sp = pd.read_csv(SRC / "split.csv")
cycles = ["2011-2012", "2013-2014", "2015-2016", "2017-2020"]
checks = {}
for c in cycles:
    d = OUT / f"fold_{c}" / "data"
    d.mkdir(parents=True, exist_ok=True)
    for f in ["cohort.csv", "features.json"]:
        shutil.copy(SRC / f, d / f)
    s = sp[sp["cycle"].isin(cycles)].copy()
    s.loc[s["cycle"] == c, "partition"] = "test"
    s.to_csv(d / "split.csv", index=False)
    a = set(s.loc[s["partition"] != "test", "seqn"])
    b = set(s.loc[s["partition"] == "test", "seqn"])
    ca = set(s.loc[s["partition"] != "test", "cluster_id"])
    cb = set(s.loc[s["partition"] == "test", "cluster_id"])
    checks[c] = {"n_heldout": len(b), "n_fit": len(a), "seqn_overlap": len(a & b), "cluster_overlap": len(ca & cb),
                 "heldout_stage_counts": s.loc[s["partition"] == "test", "stage"].value_counts().sort_index().to_dict()}
json.dump(checks, open(OUT / "fold_checks.json", "w"), indent=1, default=int)
print(json.dumps(checks, indent=1, default=int))
