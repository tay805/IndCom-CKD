import sys
import json
import pandas as pd
from pathlib import Path

RUNS = Path(sys.argv[1])
OUT = Path(sys.argv[2])
cfg = json.load(open(next(RUNS.glob("*/seed0/done.json"))))["config"]
rows = [
    ("all", "data split", "train/val_select/val_tune = 60/20/20 of NHANES 2011-2016, stratified by cycle x stage, seed 20261210; test = 2017-Mar 2020; extended = 2021-2023", "set"),
    ("all", "preprocessing", "median imputation fitted on train + missing indicators + standardisation fitted on train", "set"),
    ("all", "augmentation", "none", "set"),
    ("all", "class weighting", "inverse class frequency on train (balanced), applied to training loss and early-stopping loss", "set"),
    ("all", "objective", "weighted multiclass cross-entropy (ordinal: weighted cumulative-logit likelihood)", "set"),
    ("all", "model selection", "val_select only (early stopping on weighted log loss)", "set"),
    ("all", "decision rule", "argmax of predicted probabilities", "set"),
    ("all", "seeds", "0,1,2,3,4", "set"),
    ("all", "precision", "float32 inputs (ordinal: float64)", "set"),
    ("all", "threads", str(cfg["threads"]), "set"),
    ("logreg", "C / solver / max_iter", f"{cfg['linear_C']} / lbfgs / 5000", "C and solver default"),
    ("ordinal", "L2 strength C / optimiser", f"{cfg['linear_C']} / L-BFGS-B", "set to match logreg"),
    ("rf", "trees", str(cfg["rf_trees"]), "other sklearn defaults unchanged"),
    ("xgboost, lightgbm, catboost", "learning rate / max rounds / patience", f"{cfg['boost_lr']} / {cfg['boost_max_rounds']} / {cfg['boost_patience']}", "other library defaults unchanged"),
    ("mlp, ftt", "optimiser / lr / weight decay / batch / max epochs / patience", f"AdamW / {cfg['nn_lr']} / {cfg['nn_wd']} / {cfg['nn_batch']} / {cfg['nn_max_epochs']} / {cfg['nn_patience']}", "set"),
    ("mlp", "architecture", f"hidden {cfg['mlp_hidden']}, ReLU, dropout {cfg['mlp_dropout']}", "set"),
    ("ftt", "architecture", f"token dim {cfg['ftt_d']}, {cfg['ftt_blocks']} blocks, {cfg['ftt_heads']} heads, dropout {cfg['ftt_dropout']}, pre-norm", "set"),
]
OUT.mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows, columns=["methods", "setting", "value", "status"]).to_csv(OUT / "settings.csv", index=False)
