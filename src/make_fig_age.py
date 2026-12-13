import sys
import pandas as pd
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
SOTA, CONF, O = sys.argv[1], sys.argv[2], sys.argv[3]
a = pd.read_csv(SOTA)
b = pd.read_csv(CONF)
d = pd.concat([a[a.method.isin(["oaps", "rc3p", "prob_age"])], b[b.method == "opi_cond"]])
d = d[(d.alpha == 0.1) & (d.n >= 30)]
ORDER = ["G1", "G2", "G3a", "G3b", "G4-5"]
cells = d[d.method == "prob_age"][["stage", "age"]].drop_duplicates()
cells["k"] = cells.stage.map(ORDER.index)
cells = cells.sort_values(["k", "age"])[["stage", "age"]].values.tolist()
SER = [("opi_cond", "Stage-cond.", "257de0", "*", "o"), ("oaps", "Ordinal APS", "f47230", "square*", "s"), ("rc3p", "RC3P", "8e44ad", "diamond*", "D"), ("prob_age", "Stage-by-age (ours)", "00b894", "triangle*", "^")]
n = len(cells)
Path(O).mkdir(parents=True, exist_ok=True)
d.to_csv(f"{O}/fig_stage_age_coverage_data.csv", index=False)
labels = ["%s\\\\%s" % (s.replace("-", "--"), g.replace("-", "--")) for s, g in cells]
L = ["\\definecolor{c%d}{HTML}{%s}" % (i, s[2]) for i, s in enumerate(SER)] + ["\\begin{tikzpicture}", "\\begin{axis}[width=\\columnwidth, height=0.7\\columnwidth, xmin=-0.5, xmax=%.1f, ymin=0.10, ymax=1.03," % (n - 0.5),
     "xtick={%s}, xticklabels={%s}, xticklabel style={align=center, font=\\tiny}, ylabel={Coverage within cell}," % (",".join(str(i) for i in range(n)), ",".join("{%s}" % x for x in labels)),
     "ymajorgrids, grid style={draw=black!12, line width=0.3pt}, axis lines*=left, tick style={draw=black!60}, axis line style={draw=black!60},",
     "label style={font=\\footnotesize}, yticklabel style={font=\\footnotesize}, legend style={font=\\scriptsize, draw=none, fill=none, at={(0.5,1.02)}, anchor=south, legend columns=2}, legend cell align=left]",
     "\\addplot[draw=black!60, dashed, line width=0.6pt, forget plot] coordinates {(-0.5,0.90) (%.1f,0.90)};" % (n - 0.5)]
fig, ax = plt.subplots(figsize=(3.5, 2.6))
for i, (m, lab, col, mk, pm) in enumerate(SER):
    g = d[d.method == m].set_index(["stage", "age"])
    xs, ys, lo, hi = [], [], [], []
    for k, c in enumerate(cells):
        r = g.loc[tuple(c)]
        xs.append(k + (i - 1.5) * 0.17)
        ys.append(r.coverage)
        lo.append(r.coverage - r.lo)
        hi.append(r.hi - r.coverage)
    pts = " ".join("(%.2f,%.4f) +- (0,%.4f) -= (0,%.4f)" % (x, y, h, l) for x, y, l, h in zip(xs, ys, lo, hi))
    L.append("\\addplot[only marks, mark=%s, mark size=1.5pt, color=c%d, error bars/.cd, y dir=both, y explicit, error bar style={line width=0.5pt}, error mark=none] coordinates {%s};" % (mk, i, pts))
    L.append("\\addlegendentry{%s}" % lab)
    ax.errorbar(xs, ys, yerr=[lo, hi], fmt=pm, ms=3, color="#" + col, elinewidth=0.6, label=lab)
L += ["\\end{axis}", "\\end{tikzpicture}"]
open(f"{O}/fig_stage_age_coverage.tex", "w").write("\n".join(L) + "\n")
ax.axhline(0.9, ls="--", lw=0.6, color="0.4")
ax.set_xticks(range(n))
ax.set_xticklabels(["%s\n%s" % (s, g) for s, g in cells], fontsize=5.5)
ax.set_ylabel("Coverage within cell", fontsize=7)
ax.tick_params(axis="y", labelsize=6.5)
ax.set_ylim(0.10, 1.03)
ax.grid(axis="y", color="0.9", lw=0.4)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
ax.legend(fontsize=5.5, ncol=2, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0))
fig.tight_layout()
fig.savefig(f"{O}/fig_stage_age_coverage.pdf")
print(cells)
