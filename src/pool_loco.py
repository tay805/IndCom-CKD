import sys
import pandas as pd
from pathlib import Path

R = Path(sys.argv[1])
OUT = Path(sys.argv[2])
METHODS = sys.argv[3].split(",")
folds = [f for f in sorted(R.glob("fold_*")) if (f / "runs").is_dir()]
for m in METHODS:
    seeds = sorted({d.name for f in folds for d in (f / "runs" / m).glob("seed*")})
    for s in seeds:
        parts = [pd.read_csv(f / "runs" / m / s / "pred_test.csv") for f in folds if (f / "runs" / m / s / "pred_test.csv").exists()]
        if len(parts) != len(folds):
            continue
        d = OUT / m / s
        d.mkdir(parents=True, exist_ok=True)
        pd.concat(parts).to_csv(d / "pred_test.csv", index=False)
print("pooled", len(folds), "folds")
