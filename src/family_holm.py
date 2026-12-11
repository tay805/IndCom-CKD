import sys
import numpy as np
import pandas as pd
t = pd.read_csv(sys.argv[1])
ref = sys.argv[2]
f = t[(t["a"] == ref) | (t["b"] == ref)].copy()
flip = f["b"] == ref
for c in ["perm_macro_mae_diff", "macro_mae_diff", "mean_diff_ae", "median_diff_ae", "rank_biserial", "cluster_mean_diff"]:
    f.loc[flip, c] = -f.loc[flip, c]
lo, hi = f["macro_mae_diff_ci_lo"].copy(), f["macro_mae_diff_ci_hi"].copy()
f.loc[flip, "macro_mae_diff_ci_lo"] = -hi[flip]
f.loc[flip, "macro_mae_diff_ci_hi"] = -lo[flip]
f["other"] = np.where(flip, f["a"], f["b"])
for col in ["perm_p", "cluster_perm_p", "wilcoxon_p", "cluster_wilcoxon_p"]:
    v = f[col].values
    o = np.argsort(v)
    adj = np.empty(len(v))
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (len(v) - r) * v[i]))
        adj[i] = run
    f[col + "_holm_family"] = adj
cols = ["other", "macro_mae_diff", "macro_mae_diff_ci_lo", "macro_mae_diff_ci_hi", "perm_p_holm_family", "cluster_perm_p_holm_family", "mean_diff_ae", "median_diff_ae", "wilcoxon_p_holm_family", "rank_biserial", "cluster_wilcoxon_p_holm_family"]
f[cols].to_csv(sys.argv[3], index=False)
pd.set_option("display.width", 250)
print(f[cols].round(4).to_string(index=False))
