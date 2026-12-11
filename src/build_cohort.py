import sys
import json
import hashlib
import numpy as np
import pandas as pd
from pathlib import Path

RAW = Path(sys.argv[1])
OUT = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)

CYCLES = {
    "2011-2012": ("G", lambda f: f"{f}_G.xpt", "BPX"),
    "2013-2014": ("H", lambda f: f"{f}_H.xpt", "BPX"),
    "2015-2016": ("I", lambda f: f"{f}_I.xpt", "BPX"),
    "2017-2020": ("P", lambda f: f"P_{f}.xpt", "BPXO"),
    "2021-2023": ("L", lambda f: f"{f}_L.xpt", "BPXO"),
}
ROLE = {"2011-2012": "development", "2013-2014": "development", "2015-2016": "development",
        "2017-2020": "test", "2021-2023": "extended"}

LAB = {
    "LBXSAL": "albumin", "LBXSAPSI": "alp", "LBXSASSI": "ast", "LBXSATSI": "alt", "LBXSCA": "calcium",
    "LBXSC3SI": "bicarbonate", "LBXSCK": "cpk", "LBXSGL": "glucose", "LBXSGTSI": "ggt", "LBXSIR": "iron",
    "LBXSLDSI": "ldh", "LBXSPH": "phosphorus", "LBXSTB": "bilirubin", "LBXSTP": "total_protein",
    "LBXSUA": "uric_acid", "LBXSNASI": "sodium", "LBXSKSI": "potassium", "LBXSCLSI": "chloride",
    "LBXSGB": "globulin", "LBXSTR": "triglycerides",
}
CBC = {"LBXWBCSI": "wbc", "LBXHGB": "hemoglobin", "LBXMCVSI": "mcv", "LBXRDW": "rdw", "LBXPLTSI": "platelets",
       "LBXLYPCT": "lymph_pct", "LBXNEPCT": "neut_pct"}
YESNO = {"DIQ010": "diabetes_dx", "BPQ020": "hypertension_dx", "BPQ080": "hypercholesterolemia_dx",
         "MCQ160B": "heart_failure_dx", "MCQ160C": "chd_dx", "MCQ160E": "mi_dx", "MCQ160F": "stroke_dx",
         "SMQ020": "smoked_100"}


def read(cyc, name):
    p = RAW / CYCLES[cyc][1](name)
    return pd.read_sas(p).set_index("SEQN")


def yesno(s, borderline_yes=False):
    out = pd.Series(np.nan, index=s.index)
    out[s == 1] = 1.0
    out[s == 2] = 0.0
    if borderline_yes:
        out[s == 3] = 1.0
    return out


LIN_8000_TO_6000 = {"LBXSAPSI": (0.6098, 0.9041), "LBXSATSI": (-1.529, 1.035), "LBXSC3SI": (1.37, 1.022), "LBXSCK": (0.522, 0.9836),
                    "LBXSCLSI": (9.137, 0.919), "LBXSGL": (-0.7821, 0.9669), "LBXSGTSI": (0.9735, 0.9444), "LBXSIR": (-1.679, 0.9918),
                    "LBXSKSI": (0.2108, 0.923), "LBXSLDSI": (2.46, 0.979), "LBXSNASI": (41.95, 0.6983), "LBXSTB": (0.01793, 1.012),
                    "LBXSTR": (-0.8463, 0.9879)}
LIN_6000_TO_DXC = {"LBXSAL": (0.01128, 1.044), "LBXSASSI": (3.762, 1.018), "LBXSATSI": (2.688, 1.013), "LBXSCK": (1.059, 0.9360),
                   "LBXSCR": (-0.06945, 1.051), "LBXSGTSI": (2.363, 0.8042), "LBXSIR": (-4.494, 0.9776), "LBXSLDSI": (2.062, 0.8568),
                   "LBXSTR": (-7.020, 0.9655), "LBXSUA": (0.2326, 0.9323)}
LOG_6000_TO_DXC = {"LBXSAPSI": (-0.04294, 1.001)}


def harmonize(d, code):
    d = d.copy()
    if code == "L":
        for c, (a, b) in LIN_8000_TO_6000.items():
            d[c] = a + b * d[c]
    if code in ("P", "L"):
        for c, (a, b) in LIN_6000_TO_DXC.items():
            d[c] = a + b * d[c]
        for c, (a, b) in LOG_6000_TO_DXC.items():
            d[c] = 10 ** (a + b * np.log10(d[c]))
        d["LBXSGB"] = d["LBXSTP"] - d["LBXSAL"]
    return d


def egfr_ckdepi2021(scr, age, female):
    k = np.where(female, 0.7, 0.9)
    a = np.where(female, -0.241, -0.302)
    r = scr / k
    return 142 * np.minimum(r, 1) ** a * np.maximum(r, 1) ** -1.200 * 0.9938 ** age * np.where(female, 1.012, 1.0)


def stage(e):
    return np.select([e >= 90, e >= 60, e >= 45, e >= 30], [0, 1, 2, 3], default=4)


frames = []
flow = []
for cyc, (code, _, bpname) in CYCLES.items():
    demo = read(cyc, "DEMO")
    bio = read(cyc, "BIOPRO")
    n0 = len(demo)
    d = demo[["RIAGENDR", "RIDAGEYR", "RIDRETH3", "DMDEDUC2", "INDFMPIR", "RIDEXPRG", "RIDSTATR", "SDMVSTRA", "SDMVPSU"]].copy()
    d = d.join(bio[["LBXSCR"] + list(LAB) + (["LBXSTP"] if "LBXSTP" not in LAB else [])])
    d["LBXSCR_RAW"] = d["LBXSCR"]
    d = harmonize(d, code)
    adult = d["RIDAGEYR"] >= 18
    examined = d["RIDSTATR"] == 2
    notpreg = d["RIDEXPRG"] != 1
    hascr = d["LBXSCR"].notna() & (d["LBXSCR"] > 0)
    flow.append({"cycle": cyc, "screened": int(n0), "adults_examined": int((adult & examined).sum()),
                 "not_pregnant": int((adult & examined & notpreg).sum()),
                 "with_creatinine": int((adult & examined & notpreg & hascr).sum())})
    d = d[adult & examined & notpreg & hascr]
    f = pd.DataFrame(index=d.index)
    f["age"] = d["RIDAGEYR"]
    f["female"] = (d["RIAGENDR"] == 2).astype(float)
    for v, nm in [(1, "race_mexican"), (2, "race_other_hispanic"), (3, "race_nh_white"), (4, "race_nh_black"),
                  (6, "race_nh_asian"), (7, "race_other")]:
        f[nm] = (d["RIDRETH3"] == v).astype(float)
    f["education"] = d["DMDEDUC2"].where(d["DMDEDUC2"].isin([1, 2, 3, 4, 5]))
    f["income_poverty_ratio"] = d["INDFMPIR"]
    for c, nm in LAB.items():
        f[nm] = d[c]
    cbc = read(cyc, "CBC").reindex(d.index)
    for c, nm in CBC.items():
        f[nm] = cbc[c]
    f["hba1c"] = read(cyc, "GHB").reindex(d.index)["LBXGH"]
    f["hdl"] = read(cyc, "HDL").reindex(d.index)["LBDHDD"]
    f["total_cholesterol"] = read(cyc, "TCHOL").reindex(d.index)["LBXTC"]
    bmx = read(cyc, "BMX").reindex(d.index)
    f["bmi"] = bmx["BMXBMI"]
    f["waist"] = bmx["BMXWAIST"]
    f["height"] = bmx["BMXHT"]
    bp = read(cyc, bpname).reindex(d.index)
    if bpname == "BPX":
        sy = bp[["BPXSY1", "BPXSY2", "BPXSY3", "BPXSY4"]]
        di = bp[["BPXDI1", "BPXDI2", "BPXDI3", "BPXDI4"]].where(lambda x: x > 0)
        f["pulse"] = bp["BPXPLS"]
    else:
        sy = bp[["BPXOSY1", "BPXOSY2", "BPXOSY3"]]
        di = bp[["BPXODI1", "BPXODI2", "BPXODI3"]].where(lambda x: x > 0)
        f["pulse"] = bp[["BPXOPLS1", "BPXOPLS2", "BPXOPLS3"]].mean(axis=1)
    f["sbp"] = sy.mean(axis=1)
    f["dbp"] = di.mean(axis=1)
    q = read(cyc, "DIQ").join(read(cyc, "BPQ"), how="outer").join(read(cyc, "MCQ"), how="outer").join(read(cyc, "SMQ"), how="outer")
    q = q.reindex(d.index)
    for c, nm in YESNO.items():
        f[nm] = yesno(q[c], borderline_yes=(c == "DIQ010")) if c in q else np.nan
    f["current_smoker"] = np.where(q["SMQ040"].isin([1, 2]), 1.0, np.where(q["SMQ040"] == 3, 0.0, np.where(q["SMQ020"] == 2, 0.0, np.nan)))
    female = f["female"].values == 1
    e = egfr_ckdepi2021(d["LBXSCR"].values, d["RIDAGEYR"].values, female)
    alb = read(cyc, "ALB_CR").reindex(d.index)
    meta = pd.DataFrame({"seqn": d.index.astype(int), "cycle": cyc, "role": ROLE[cyc],
                         "cluster_id": [f"{code}_{int(s)}_{int(p)}" for s, p in zip(d["SDMVSTRA"], d["SDMVPSU"])],
                         "serum_creatinine_mg_dl": d["LBXSCR"].values, "serum_creatinine_raw_mg_dl": d["LBXSCR_RAW"].values, "egfr": e, "stage": stage(e),
                         "uacr_mg_g": (alb["URXUMA"] / alb["URXUCR"] * 100).values}, index=d.index)
    frames.append(meta.join(f))

df = pd.concat(frames)
df.index.name = None
assert df["seqn"].is_unique
df.to_csv(OUT / "cohort.csv", index=False)
pd.DataFrame(flow).to_csv(OUT / "cohort_flow.csv", index=False)
feat = [c for c in df.columns if c not in ["seqn", "cycle", "role", "cluster_id", "serum_creatinine_mg_dl", "serum_creatinine_raw_mg_dl", "egfr", "stage", "uacr_mg_g"]]
json.dump({"features": feat, "harmonization": "2017-2020 Cobas 6000 and 2021-2023 Cobas 8000 biochemistry mapped to the 2011-2016 Beckman DxC scale with the NHANES bridging-study backward equations (P_BIOPRO and BIOPRO_L documentation); globulin recomputed as total protein minus albumin",
           "excluded_label_derivatives": ["LBXSCR", "LBXSBU", "LBXSOSSI", "URXUMA", "URXUCR", "KIQ022", "KIQ025"],
           "stage_codes": {"0": "G1 >=90", "1": "G2 60-89", "2": "G3a 45-59", "3": "G3b 30-44", "4": "G4-G5 <30"}},
          open(OUT / "features.json", "w"), indent=1)
print(pd.DataFrame(flow).to_string())
print(pd.crosstab(df["cycle"], df["stage"], margins=True).to_string())
print(df[feat].isna().mean().sort_values(ascending=False).head(12).round(3).to_string())
print(hashlib.sha256((OUT / "cohort.csv").read_bytes()).hexdigest())
