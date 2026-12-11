import sys
import numpy as np
import pandas as pd
from pathlib import Path

E = Path(sys.argv[1])
OUT = Path(sys.argv[2])
CANDS = sys.argv[3].split(",")
REF = "proposed"
t = pd.read_csv(E / "paired_tests.csv")
s = pd.read_csv(E / "metrics_summary.csv").set_index("method")
rows = []
for m in CANDS:
    r = t[((t.a == m) & (t.b == REF)) | ((t.a == REF) & (t.b == m))].iloc[0]
    sg = 1 if r.a == m else -1
    lo, hi = (r.macro_mae_diff_ci_lo, r.macro_mae_diff_ci_hi) if sg == 1 else (-r.macro_mae_diff_ci_hi, -r.macro_mae_diff_ci_lo)
    rows.append({"candidate": m, "macro_mae": s.loc[m, "macro_mae_mean"], "decision_rule": s.loc[REF, "macro_mae_mean"],
                 "diff_vs_decision_rule": sg * r.macro_mae_diff, "ci_lo": lo, "ci_hi": hi, "perm_p": r.perm_p})
d = pd.DataFrame(rows)
p = d.perm_p.values
o = np.argsort(p)
adj, run = np.empty(len(p)), 0.0
for k, i in enumerate(o):
    run = max(run, min(1.0, (len(p) - k) * p[i]))
    adj[i] = run
d["perm_p_holm_over_attempts"] = adj
OUT.parent.mkdir(parents=True, exist_ok=True)
d.to_csv(OUT, index=False)
print(d.round(4).to_string(index=False))
