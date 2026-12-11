import sys
import numpy as np
import pandas as pd
from pathlib import Path

D = Path(sys.argv[1])
OUT = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(D / "cohort.csv")


def egfr(scr, age, female):
    k = np.where(female, 0.7, 0.9)
    a = np.where(female, -0.241, -0.302)
    r = scr / k
    return 142 * np.minimum(r, 1) ** a * np.maximum(r, 1) ** -1.200 * 0.9938 ** age * np.where(female, 1.012, 1.0)


def stage(e):
    return (e[:, None] < np.array([90.0, 60.0, 45.0, 30.0])[None, :]).sum(1)


fem = df["female"].values > 0.5
raw_stage = stage(egfr(df["serum_creatinine_raw_mg_dl"].values, df["age"].values, fem))
rows = []
for c, g in df.assign(raw_stage=raw_stage).groupby("cycle"):
    d = g["serum_creatinine_mg_dl"] - g["serum_creatinine_raw_mg_dl"]
    rows.append({"cycle": c, "n": len(g), "labels_changed": int((g["stage"] != g["raw_stage"]).sum()),
                 "share_changed": float((g["stage"] != g["raw_stage"]).mean()), "mean_creatinine_change_mg_dl": float(d.mean()),
                 "stage_counts_harmonised": g["stage"].value_counts().sort_index().to_dict(), "stage_counts_raw": g["raw_stage"].value_counts().sort_index().to_dict()})
pd.DataFrame(rows).to_csv(OUT / "harmonisation_label_changes.csv", index=False)
print(pd.DataFrame(rows)[["cycle", "n", "labels_changed", "mean_creatinine_change_mg_dl"]].to_string(index=False))
