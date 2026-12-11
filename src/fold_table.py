import sys
import pandas as pd
from pathlib import Path

R = Path(sys.argv[1])
SUB = sys.argv[2]
OUT = Path(sys.argv[3])
rows = {}
for f in sorted(R.glob("fold_*")):
    p = f / SUB / "metrics_summary.csv"
    if p.exists():
        rows[f.name.replace("fold_", "")] = pd.read_csv(p).set_index("method")["macro_mae_mean"]
t = pd.DataFrame(rows)
t["mean"] = t.mean(axis=1)
t["worst"] = t.drop(columns="mean").max(axis=1)
OUT.parent.mkdir(parents=True, exist_ok=True)
t.sort_values("mean").to_csv(OUT)
print(t.sort_values("mean").round(4).to_string())
