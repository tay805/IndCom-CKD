import sys
import json
import shutil
import hashlib
import subprocess
from pathlib import Path

BASE = Path(sys.argv[1]).expanduser().resolve()
ONLY = sys.argv[2].split(",") if len(sys.argv) > 2 else None
SRC = Path(__file__).resolve().parent / "src"
STATE = BASE / "_state"
TMP = BASE / "_tmp"
STATE.mkdir(parents=True, exist_ok=True)
TMP.mkdir(parents=True, exist_ok=True)
RAW, MAIN, LOCO, RANGES, FINAL = BASE / "raw", BASE / "main", BASE / "loco", BASE / "ranges", BASE / "final_results"
AGE = BASE / "age_ranges"
DEV = ["2011-2012", "2013-2014", "2015-2016", "2017-2020"]
BASELINES = ["logreg", "ordinal", "rf", "xgboost", "lightgbm", "catboost", "mlp", "ftt"]
SEEDS = [0, 1, 2, 3, 4]
VARIANTS = ["proposed", "avg_argmax", "comb_argmax", "comb_median", "tree_thr", "linear_thr", "tree_median", "linear_median"]
ATTEMPTS = ["a_reg_fixed", "b_reg_tuned", "c_cumulative", "d_eq_fixed", "e_eq_thr", "f_blend", "g_robust", "hd_eq_fixed", "h_eq_thr", "h_blend", "i_recency"]
SELECTED = ["c_cumulative", "e_eq_thr", "f_blend", "g_robust", "h_blend", "i_recency"]
RANGE_METHODS = ["cc_lac_hull", "oaps", "cc_oaps", "min_cps", "rps", "rc3p", "pas"]


def fold(c):
    return LOCO / f"fold_{c}"


def frozen(c):
    f = json.load(open(fold(c) / "phase3" / "frozen_config.json"))
    return [f["tree"], f["linear"]]


def py(script, *args):
    return [script] + [str(a) for a in args]


def stage_download():
    return [py("download_nhanes.py", RAW)]


def stage_cohort():
    return [py("build_cohort.py", RAW, MAIN / "data"),
            py("make_split.py", MAIN / "data", ",".join(DEV), "2021-2023", ""),
            py("harmonisation_effect.py", MAIN / "data", MAIN / "harmonisation")]


def stage_benchmark():
    return [py("bench.py", m, s, MAIN / "data", MAIN / "runs") for m in BASELINES for s in SEEDS]


def stage_decision_rule():
    m = ",".join(BASELINES + VARIANTS)
    return [py("phase3.py", MAIN / "runs", MAIN / "phase3"),
            py("evaluate.py", MAIN / "runs", MAIN / "data", "val_tune", MAIN / "eval_val_tune", m),
            py("evaluate.py", MAIN / "runs", MAIN / "data", "test", MAIN / "eval_test", m),
            py("family_holm.py", MAIN / "eval_test" / "paired_tests.csv", "proposed", MAIN / "eval_test" / "proposed_vs_all.csv"),
            py("phase2.py", MAIN / "runs", MAIN / "data", "val_tune", MAIN / "phase2_val_tune", ",".join(BASELINES)),
            py("compute_table.py", MAIN / "runs", MAIN / "tables"),
            py("settings_table.py", MAIN / "runs", MAIN / "tables")]


def stage_loco_runs():
    cmds = [py("make_loco_folds.py", MAIN / "data", LOCO)]
    for c in DEV:
        cmds += [py("bench.py", m, s, fold(c) / "data", fold(c) / "runs") for m in BASELINES[:-1] for s in SEEDS]
        cmds += [py("phase3.py", fold(c) / "runs", fold(c) / "phase3")]
    cmds += [py("bench.py", "ftt", 0, fold(c) / "data", fold(c) / "runs") for c in DEV]
    return cmds


def stage_loco_eval():
    m = BASELINES + ["proposed", "tree_thr", "avg_argmax"]
    cmds = [py("evaluate.py", fold(c) / "runs", fold(c) / "data", "test", fold(c) / "eval", ",".join(m)) for c in DEV]
    cmds += [py("family_holm.py", fold(c) / "eval" / "paired_tests.csv", "proposed", fold(c) / "eval" / "proposed_vs_all.csv") for c in DEV]
    cmds += [py("fold_table.py", LOCO, "eval", LOCO / "fold_macro_mae_seedmean.csv"),
             py("pool_loco.py", LOCO, LOCO / "pooled" / "runs", ",".join(m)),
             py("evaluate.py", LOCO / "pooled" / "runs", fold(DEV[0]) / "data", "test", LOCO / "pooled" / "eval", ",".join(m)),
             py("family_holm.py", LOCO / "pooled" / "eval" / "paired_tests.csv", "proposed", LOCO / "pooled" / "eval" / "proposed_vs_all.csv")]
    return cmds


def stage_robustness():
    m = "proposed,tree_thr,catboost,avg_argmax,logreg,mlp,ftt"
    return [py("phase4.py", MAIN / "runs", MAIN / "data", "test", MAIN / "phase4_test", m),
            py("phase4.py", LOCO / "pooled" / "runs", fold(DEV[0]) / "data", "test", LOCO / "pooled" / "phase4", m),
            py("input_shift.py", MAIN / "data", MAIN / "input_shift")]


def stage_attempts():
    cmds = []
    for c in DEV:
        F, R = fold(c), fold(c) / "runs"
        cmds += [py("train_candidates.py", k, s, F / "data", R) for k in ["reg", "cum"] for s in SEEDS]
        cmds += [py("decode_candidates.py", R)]
        cmds += [py("train_eq.py", "creg", s, F / "data", R) for s in SEEDS]
        cmds += [py("decode_eq.py", R), py("blend_eq.py", R, F / "phase3"), py("robust_thr.py", R, F / "phase3", F / "data")]
        cmds += [py("train_eq_hetero.py", "cregh", s, F / "data", R) for s in SEEDS]
        cmds += [py("decode_eq.py", R, "raw_cregh", "hd_eq_fixed,h_eq_thr", "eqh_tuning.json"),
                 py("blend_eq.py", R, F / "phase3", "h_eq_thr", "h_blend", "hblend")]
        cmds += [lambda c=c: [py("bench_rw.py", m, s, fold(c) / "data", fold(c) / "runs", c) for m in frozen(c) for s in SEEDS]]
        cmds += [py("recency_rule.py", R, F / "phase3", F / "data", c)]
    m = ",".join(["proposed", "catboost"] + ATTEMPTS)
    cmds += [py("evaluate.py", fold(c) / "runs", fold(c) / "data", "test", fold(c) / "eval_attempts", m) for c in DEV]
    cmds += [py("fold_table.py", LOCO, "eval_attempts", LOCO / "attempts_fold_macro_mae_seedmean.csv"),
             py("pool_loco.py", LOCO, LOCO / "pooled" / "runs", ",".join(ATTEMPTS)),
             py("evaluate.py", LOCO / "pooled" / "runs", fold(DEV[0]) / "data", "test", LOCO / "pooled" / "eval_attempts", m),
             py("attempts_summary.py", LOCO / "pooled" / "eval_attempts", LOCO / "pooled" / "all_attempts_vs_decision_rule.csv", ",".join(SELECTED))]
    return cmds


def stage_ranges():
    cmds = [py("ranges.py", fold(c) / "runs", fold(c) / "data", RANGES / f"dev_{c}") for c in DEV]
    cmds += [py("ranges.py", MAIN / "runs", MAIN / "data", RANGES / "confirm_2021_2023"),
             py("ranges_stats.py", RANGES / "dev_pooled_stats", *[RANGES / f"dev_{c}" for c in DEV]),
             py("ranges_stats.py", RANGES / "confirm_2021_2023")]
    cmds += [py("sota_cp.py", fold(c) / "runs", RANGES / f"sota_dev_{c}") for c in DEV]
    cmds += [py("sota_cp.py", MAIN / "runs", RANGES / "sota_2021_2023"),
             py("sota_stats.py", RANGES / "sota_dev_pooled_stats", *[RANGES / f"sota_dev_{c}" for c in DEV]),
             py("sota_stats.py", RANGES / "sota_2021_2023_stats", RANGES / "sota_2021_2023")]
    return cmds


def stage_age_ranges():
    return [py("eq_range.py", LOCO, AGE / "loco_eqrange"),
            py("eq_range_stats.py", AGE / "loco_eqrange"),
            py("eq_age.py", LOCO, AGE / "loco_age"),
            py("eq_age_stats.py", AGE / "loco_age", "eq_age", "prob_age"),
            py("age_confirm.py", MAIN / "runs", MAIN / "data", AGE / "confirm_2021_2023"),
            py("eq_age_stats.py", AGE / "confirm_2021_2023", "prob_age", "oaps"),
            py("age_vs_sota.py", RANGES / "sota_2021_2023" / "per_person_seed.csv.gz", AGE / "confirm_2021_2023" / "per_person_seed.csv.gz",
               MAIN / "data" / "cohort.csv", AGE / "vs_sota_2021_2023"),
            py("shift_weighted_age.py", RANGES / "confirm_2021_2023" / "per_person_seed.csv.gz", MAIN / "data" / "cohort.csv", AGE / "vs_sota_2021_2023"),
            py("make_fig_age.py", AGE / "vs_sota_2021_2023" / "coverage_stage_age.csv", AGE / "confirm_2021_2023" / "coverage_stage_age.csv", AGE / "figures")]


FINAL_FILES = [
    "main/data/cohort_flow.csv", "main/data/split_checks.json", "main/harmonisation/harmonisation_label_changes.csv",
    "main/phase3/search_space.json", "main/phase3/frozen_config.json", "main/phase3/sensitivity_val_tune.csv", "main/phase3/ablation_thresholds.json",
    "main/eval_val_tune/metrics_summary.csv", "main/eval_test/metrics_summary.csv", "main/eval_test/paired_tests.csv", "main/eval_test/proposed_vs_all.csv",
    "main/tables", "main/phase2_val_tune", "main/phase4_test/subgroups.csv", "main/phase4_test/error_correlations.csv", "main/phase4_test/failure_types.csv",
    "main/input_shift", "loco/fold_checks.json", "loco/fold_macro_mae_seedmean.csv", "loco/pooled/eval/metrics_summary.csv", "loco/pooled/eval/proposed_vs_all.csv",
    "loco/pooled/phase4/subgroups.csv", "loco/pooled/phase4/error_correlations.csv", "loco/attempts_fold_macro_mae_seedmean.csv",
    "loco/pooled/all_attempts_vs_decision_rule.csv", "ranges/dev_pooled_stats", "ranges/confirm_2021_2023/coverage_summary.csv",
    "ranges/confirm_2021_2023/paired_tests_vs_cc_lac_hull.csv", "ranges/confirm_2021_2023/density_ratio_meta.json",
    "ranges/sota_dev_pooled_stats", "ranges/sota_2021_2023_stats",
    "age_ranges/loco_eqrange/coverage_stage.csv", "age_ranges/loco_eqrange/coverage_stage_age.csv", "age_ranges/loco_eqrange/tests_eq_vs_opi.csv",
    "age_ranges/loco_age/coverage_stage.csv", "age_ranges/loco_age/coverage_stage_age.csv", "age_ranges/loco_age/tests.csv",
    "age_ranges/confirm_2021_2023/coverage_stage.csv", "age_ranges/confirm_2021_2023/coverage_stage_age.csv", "age_ranges/confirm_2021_2023/tests.csv",
    "age_ranges/vs_sota_2021_2023", "age_ranges/figures"]


def stage_collect():
    return [["__collect__"]]


STAGES = [("download", stage_download), ("cohort", stage_cohort), ("benchmark", stage_benchmark), ("decision_rule", stage_decision_rule),
          ("loco_runs", stage_loco_runs), ("loco_eval", stage_loco_eval), ("robustness", stage_robustness), ("attempts", stage_attempts),
          ("ranges", stage_ranges), ("age_ranges", stage_age_ranges), ("collect", stage_collect)]


def key(cmd):
    h = hashlib.sha256(json.dumps(cmd).encode())
    if cmd[0].endswith(".py"):
        h.update((SRC / cmd[0]).read_bytes())
    return h.hexdigest()[:20]


def collect():
    for rel in FINAL_FILES:
        s, d = BASE / rel, FINAL / rel
        d.parent.mkdir(parents=True, exist_ok=True)
        if s.is_dir():
            shutil.copytree(s, d, dirs_exist_ok=True)
        elif s.exists():
            shutil.copy2(s, d)
        else:
            print("missing", rel)
    for c in DEV:
        for f in ["data/split.csv", "phase3/frozen_config.json"]:
            s = fold(c) / f
            if s.exists():
                d = FINAL / "loco" / f"fold_{c}" / f
                d.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(s, d)
    shutil.copy2(MAIN / "data" / "split.csv", FINAL / "main" / "data" / "split.csv")


def run(cmd):
    if cmd == ["__collect__"]:
        collect()
        return
    r = subprocess.run([sys.executable, str(SRC / cmd[0])] + cmd[1:], cwd=TMP, capture_output=True, text=True)
    log = STATE / "log.txt"
    with open(log, "a") as f:
        f.write(" ".join(cmd) + "\n" + r.stdout[-4000:] + r.stderr[-4000:] + "\n")
    if r.returncode != 0:
        raise SystemExit(f"failed: {' '.join(cmd)}\n{r.stderr[-3000:]}")


dirty = False
for name, fn in STAGES:
    if ONLY and name not in ONLY:
        continue
    todo = list(fn())
    n_run = 0
    while todo:
        cmd = todo.pop(0)
        if callable(cmd):
            todo = cmd() + todo
            continue
        mark = STATE / f"{name}_{key(cmd)}.done"
        if mark.exists() and not dirty and cmd != ["__collect__"]:
            continue
        print(name, " ".join(Path(c).name if "/" in c else c for c in cmd), flush=True)
        run(cmd)
        mark.write_text(" ".join(cmd))
        n_run += 1
        if name not in ("download", "collect"):
            dirty = True
    print(f"stage {name}: {n_run} step(s) run", flush=True)
print("pipeline complete:", FINAL)
