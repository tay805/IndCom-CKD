import sys
import json
import pandas as pd
from pathlib import Path

RUNS = Path(sys.argv[1])
OUT = Path(sys.argv[2])
rows = []
for f in sorted(RUNS.glob("*/seed*/done.json")):
    d = json.load(open(f))
    d.pop("config")
    d.pop("fingerprint")
    rows.append(d)
df = pd.DataFrame(rows)
cols = ["params", "train_seconds", "peak_rss_train_mb", "peak_rss_total_mb", "infer_ms_per_1000", "best_iteration", "best_epoch", "epochs_run"]
cols = [c for c in cols if c in df]
s = df.groupby("method")[cols].agg(["mean", "std"])
s.columns = [f"{a}_{b}" for a, b in s.columns]
OUT.mkdir(parents=True, exist_ok=True)
df.to_csv(OUT / "compute_per_seed.csv", index=False)
s.to_csv(OUT / "compute_summary.csv")
print(s.round(2).to_string())
