# CKD severity staging without creatinine: benchmark, decision rule and stage-by-age prediction ranges

This repository reproduces every result of the study from the public NHANES files. One resumable pipeline (`run_pipeline.py`) runs all steps; the notebook `notebooks/ckd_pipeline.ipynb` runs the same pipeline on Google Colab and keeps every output on Google Drive.

## Task

- Population: adults (age 18 or over) examined in the NHANES mobile examination centre, not pregnant, with a serum creatinine value; cycles 2011-2012, 2013-2014, 2015-2016, 2017-March 2020 and August 2021-2023.
- Label: KDIGO glomerular filtration rate category from the CKD-EPI 2021 creatinine equation, five classes: G1 (eGFR 90 or more), G2 (60-89), G3a (45-59), G3b (30-44), G4-5 (below 30).
- Inputs: 55 routinely available variables (demographics, anthropometry, blood pressure, biochemistry, blood count, HbA1c, lipids, self-reported conditions, smoking) plus missing-value indicators. Serum creatinine, blood urea nitrogen, osmolality, urine albumin-to-creatinine ratio and kidney-disease self-report are excluded.
- Laboratory harmonisation: 2017-2020 (Roche Cobas 6000) and 2021-2023 (Roche Cobas 8000) biochemistry values are mapped to the 2011-2016 Beckman DxC scale with the NHANES bridging-study backward equations before labels and inputs are formed.
- Unit of analysis: participant (SEQN). Clusters for group-level tests: cycle x stratum x primary sampling unit. Analyses are unweighted.

## Requirements

Python 3.13 was used. Install the pinned packages:

```
pip install -r requirements.txt
```

All models run on CPU. The study runs used a 4-vCPU machine; per-method training and inference times are written to `main/tables` by the pipeline.

## Running

Local:

```
python run_pipeline.py USE_YOUR_PATH
```

`USE_YOUR_PATH` is the folder where data, models and results are written. To run selected stages only, pass a comma-separated list as the second argument, for example `python run_pipeline.py USE_YOUR_PATH download,cohort`.

Google Colab:

1. Copy this repository to Google Drive.
2. Open `notebooks/ckd_pipeline.ipynb` in Colab.
3. In the second cell, set `REPO` to the repository folder on Drive and `BASE` to an output folder on Drive (both are `USE_YOUR_PATH` in the file).
4. Run all cells. After a disconnection or runtime reset, run all cells again: completed steps are skipped and the run continues from the first unfinished step.

## Resumability and data safety

- Every output is written directly under the output folder. On Colab this folder is on Google Drive, so a lost runtime loses nothing that was already written.
- Each step writes a marker in `_state/` only after it has finished successfully. A step whose marker exists is skipped. If any step is run again, every later step is re-run so that results always match their inputs; steps whose saved models or outputs are still valid skip their own work.
- Each trained model is saved with a fingerprint of its training data, code and settings. A model is retrained only if one of these changes; predictions are recomputed only for data partitions whose content changed.
- Downloads are written to a temporary file and renamed only after the file has been checked as a valid NHANES transport file.
- A full log of every step is appended to `_state/log.txt`.

## Pipeline stages

| Stage | What it does | Main outputs |
|---|---|---|
| `download` | Downloads 65 NHANES transport files from the CDC website | `raw/` |
| `cohort` | Builds the cohort, harmonises laboratory values, forms labels and inputs; splits the data; counts label changes caused by harmonisation | `main/data/cohort.csv`, `cohort_flow.csv`, `split.csv`, `split_checks.json`, `main/harmonisation/` |
| `benchmark` | Trains eight methods with five seeds each under identical settings: logistic regression, proportional-odds ordinal regression, random forest, XGBoost, LightGBM, CatBoost, multilayer perceptron, FT-Transformer | `main/runs/` |
| `decision_rule` | Searches the predefined space on validation data only and freezes the decision rule (convex combination of cumulative probabilities from one tree model and one linear or neural model, with per-cut-off thresholds); evaluates all methods and ablations on validation and test data; gap analysis; compute and settings tables | `main/phase3/`, `main/eval_val_tune/`, `main/eval_test/`, `main/phase2_val_tune/`, `main/tables/` |
| `loco_runs` | Leave-one-cycle-out folds over the four development cycles; retrains the baselines and refits the decision rule inside each fold | `loco/fold_*/` |
| `loco_eval` | Evaluates each held-out cycle and the pooled held-out predictions | `loco/fold_*/eval/`, `loco/fold_macro_mae_seedmean.csv`, `loco/pooled/eval/` |
| `robustness` | Subgroup, difficulty and failure analysis on the 2021-2023 test set and on the pooled held-out cycles; input shift between periods | `main/phase4_test/`, `loco/pooled/phase4/`, `main/input_shift/` |
| `attempts` | All further point-prediction methods that were tried on the leave-one-cycle-out folds, each under a protocol fixed before it was run (eGFR regression, cumulative CatBoost, equation-informed creatinine model, blending, cycle-robust thresholds, per-person uncertainty, temporal-proximity weighting), and their comparison with the decision rule with Holm correction over all attempts | `loco/attempts_fold_macro_mae_seedmean.csv`, `loco/pooled/all_attempts_vs_decision_rule.csv` |
| `ranges` | Stage prediction ranges: stage-conditional contiguous ranges (equivalent to the conditional ordinal prediction interval of Chakraborty et al., 2024) and conformal baselines on the development folds and once on 2021-2023; comparison with published ordinal and class-wise conformal methods | `ranges/` |
| `age_ranges` | Stage-by-age prediction ranges: thresholds set within stage-by-age-band cells (18-39, 40-59, 60+; cells under 30 reference cases merged). The equation-based variants (`protocol_eqrange.json`, `protocol_eqage.json`) on the development folds, the frozen stage-by-age ranges once on 2021-2023 (`protocol_age_confirm.json`), the comparison with published methods, and Fig. 2 of the paper | `age_ranges/` |
| `collect` | Copies the final result files to `final_results/` | `final_results/` |

## Data partitions

- Development: 2011-2012, 2013-2014, 2015-2016 and 2017-March 2020, split 60/20/20 into `train`, `val_select` (early stopping) and `val_tune` (decision-rule tuning and conformal calibration), stratified by cycle and stage, seed 20261210.
- Test: August 2021-2023, used for the frozen decision rule and, separately, for the frozen prediction-range method.
- Leave-one-cycle-out: in each fold one development cycle is held out and the other three keep their partitions.

## Pre-registered protocols

`protocols/` holds the protocol of each method study, written to file before the study was run: search spaces, selection rules, endpoints, statistical tests, claim rules and stop rules. `protocol.json` covers the leave-one-cycle-out design and the first point-prediction candidates; the other files cover the later attempts (`protocol_eq`, `protocol_blend`, `protocol_robust`, `protocol_hetero`, `protocol_recency`), the prediction-range study (`protocol_conformal`), its confirmatory test on 2021-2023 (`protocol_confirm`) and the comparison with published methods (`protocol_sota`).

## Split and ID files

- `splits/main_split.csv`: SEQN, cluster, cycle, partition and stage for every participant.
- `splits/loco_fold_<cycle>_split.csv`: the same for each leave-one-cycle-out fold.
- `splits/cohort_flow.csv`: number of participants after each inclusion step.

The pipeline recreates these files from the raw data; the copies here allow the partitions to be checked without running it.

## Results

`results/` holds the final result files of the study, in the same layout as `final_results/`:

- `main/`: benchmark, decision rule, ablations, sensitivity, paired tests, robustness, harmonisation effect, input shift, compute and settings tables.
- `loco/`: leave-one-cycle-out results per fold and pooled, and all further attempts.
- `ranges/`: prediction-range results on the development folds and on 2021-2023, including the comparison with published conformal methods.

Paired comparisons use a sign-flip permutation test on the stage-weighted macro-averaged mean absolute error (10,000 permutations) with Holm correction and stage-stratified bootstrap confidence intervals (2,000 resamples). Prediction-range comparisons use paired permutation tests on severe-stage coverage and set size with Holm correction, and Wilson intervals for coverage.

## Data source

NHANES data are public and are downloaded from the CDC National Center for Health Statistics website by the pipeline. No data files are stored in this repository other than the split and ID files.
