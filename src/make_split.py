import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

D = Path(sys.argv[1])
DEV = sys.argv[2].split(",")
TEST = sys.argv[3].split(",")
EXT = sys.argv[4].split(",") if len(sys.argv) > 4 and sys.argv[4] else []
SEED = 20261210
df = pd.read_csv(D / "cohort.csv")
dev = df[df["cycle"].isin(DEV)]
strat = dev["cycle"] + "_" + dev["stage"].astype(str)
tr, rest = train_test_split(dev["seqn"], test_size=0.4, stratify=strat, random_state=SEED)
rs = strat.loc[rest.index]
vs, vt = train_test_split(rest, test_size=0.5, stratify=rs, random_state=SEED)
part = pd.Series("", index=df.index)
part[df["seqn"].isin(tr)] = "train"
part[df["seqn"].isin(vs)] = "val_select"
part[df["seqn"].isin(vt)] = "val_tune"
part[df["cycle"].isin(TEST)] = "test"
part[df["cycle"].isin(EXT)] = "extended"
split = pd.DataFrame({"seqn": df["seqn"], "cluster_id": df["cluster_id"], "cycle": df["cycle"], "partition": part, "stage": df["stage"]})
split.to_csv(D / "split.csv", index=False)

checks = {}
names = ["train", "val_select", "val_tune", "test", "extended"]
sets = {n: set(split.loc[split["partition"] == n, "seqn"]) for n in names}
cl = {n: set(split.loc[split["partition"] == n, "cluster_id"]) for n in names}
cy = {n: set(split.loc[split["partition"] == n, "cycle"]) for n in names}
for i, a in enumerate(names):
    for b in names[i + 1:]:
        checks[f"seqn_overlap_{a}_{b}"] = len(sets[a] & sets[b])
        checks[f"cluster_overlap_{a}_{b}"] = len(cl[a] & cl[b])
        checks[f"cycle_overlap_{a}_{b}"] = len(cy[a] & cy[b])
checks["unassigned"] = int((split["partition"] == "").sum())
checks["seqn_unique"] = bool(split["seqn"].is_unique)
checks["seed"] = SEED
checks["rule"] = f"development = {DEV} split 60/20/20 stratified by cycle x stage; test = {TEST}; extended = {EXT}"
json.dump(checks, open(D / "split_checks.json", "w"), indent=1)
print(json.dumps(checks, indent=1))
print(pd.crosstab(split["partition"], split["stage"], margins=True).to_string())
