# XAI-NIDS: Explainable Machine Learning-Based Network Intrusion Detection System

A B.Tech major project that classifies network connections as **Normal** or
**Attack** with a Random Forest trained on the **NSL-KDD** dataset, and explains
**why** each prediction was made using **SHAP** (Explainable AI). Results are
shown in an interactive **Streamlit** dashboard.

> **Status (last updated 3 Dec 2026):** Baseline model, model selection
> (Phase 2), SHAP explanations, history logging and the dashboard are working.
> 32/32 tests pass. Phase 3 (`src/evaluate_plus.py`, evaluation on KDDTest+)
> is **unfinished**. `docs/architecture.md`, `docs/project_report.md` and
> `src/data_analysis.py` are still empty. See [Project status](#project-status).

---

## Table of contents

1. [Project overview](#project-overview)
2. [Tech stack](#tech-stack)
3. [Project structure](#project-structure)
4. [Dataset](#dataset)
5. [Pipeline](#pipeline)
6. [Module reference](#module-reference)
7. [Streamlit dashboard](#streamlit-dashboard)
8. [Results so far](#results-so-far)
9. [Setup (Windows / PowerShell)](#setup-windows--powershell)
10. [How to run](#how-to-run)
11. [Tests](#tests)
12. [Generated artifacts](#generated-artifacts)
13. [Project status](#project-status)
14. [Known limitations and notes](#known-limitations-and-notes)

---

## Project overview

Traditional intrusion detection models often act as "black boxes". XAI-NIDS
aims to be both accurate and transparent:

- **Detect:** binary classification of NSL-KDD connection records
  (`normal` = 0, any attack name = 1).
- **Explain:** SHAP TreeExplainer gives global feature importance and a
  per-record explanation (which features pushed the score toward Attack or
  Normal).
- **Evaluate honestly:** the test file is KDDTest-21 (the hard subset of
  NSL-KDD with many attack types never seen in training). Model selection uses
  *grouped* cross-validation on train data only, so the test set is used once.
- **Present:** a Streamlit dashboard for detection, explanations, performance
  reports and history.

## Tech stack

| Area | Libraries |
|---|---|
| Language | Python 3.13.1 (3.10+ should work) |
| Data | pandas, numpy |
| ML | scikit-learn (RandomForestClassifier, OneHotEncoder, ColumnTransformer, GroupKFold), joblib |
| XAI | SHAP (TreeExplainer) |
| Visualisation | Matplotlib (saved PNGs), Plotly (dashboard charts) |
| Web UI | Streamlit |
| Testing | pytest |

Installed versions recorded on Day 1: pandas 3.1.1, numpy 2.5.4,
scikit-learn 1.9.1, shap 0.54.1, streamlit 1.67.0, plotly 7.1.0,
matplotlib 3.11.2, pytest 9.2.0.

## Project structure

The real project root is the **inner** folder `XAI-NIDS/XAI-NIDS/`. Always run
commands from there with `.venv` active (the outer folder only contains this
one).

```text
XAI-NIDS/                      <- project root (inner folder)
├── app.py                     # Streamlit dashboard (streamlit run app.py)
├── requirements.txt
├── .gitignore                 # ignores .venv, data/, artifacts/, *.joblib ...
├── README.md
├── src/
│   ├── __init__.py            # package docstring, __version__ = "0.1.0"
│   ├── config.py              # ALL paths, NSL-KDD column names, constants
│   ├── data_loader.py         # load_csv / validate / load_train_test / summary
│   ├── preprocessing.py       # drop difficulty, binary target, one-hot encoder
│   ├── train.py               # baseline Random Forest: train / save / load
│   ├── evaluate.py            # metrics, confusion matrix PNG, recall by attack
│   ├── experiments.py         # Phase 2: grouped CV, threshold + model selection
│   ├── evaluate_plus.py       # Phase 3: KDDTest+ evaluation (UNFINISHED)
│   ├── explain.py             # SHAP global + single-prediction explanations
│   ├── predict.py             # predict_dataframe / predict_one
│   ├── history.py             # prediction + training-run CSV logs
│   └── data_analysis.py       # empty placeholder
├── tests/                     # 32 pytest tests (see Tests section)
├── data/
│   ├── raw/                   # train.csv, test.csv, test_plus.csv (not in Git)
│   └── processed/             # small t_*.csv files for manually testing CSV upload
├── artifacts/
│   ├── models/                # *.joblib model + preprocessor files
│   ├── reports/               # metrics JSON, CSV reports, histories
│   └── figures/               # confusion matrices, SHAP charts (PNG)
├── docs/
│   ├── daily_log.md           # detailed day-by-day progress log
│   ├── architecture.md        # empty (to do)
│   └── project_report.md      # empty (to do)
└── .venv/                     # virtual environment (not in Git)
```

## Dataset

**NSL-KDD** (improved version of KDD Cup 99). Files have **no header row**, so
column names come from `config.COLUMN_NAMES` (`HAS_HEADER = False`).

| File in `data/raw/` | Original file | Rows | Notes |
|---|---|---|---|
| `train.csv` | KDDTrain+ | 125,973 | attack ratio 0.465 |
| `test.csv` | **KDDTest-21** | 11,850 | hard subset (difficulty <= 20), attack ratio 0.818 |
| `test_plus.csv` | KDDTest+ | 22,544 | used only by `evaluate_plus.py` (Phase 3) |

Each row has 43 columns: 41 features + `label` (attack name or `normal`) +
`difficulty` (dropped before training; only used for reporting in Phase 3).

- Categorical features: `protocol_type`, `service`, `flag` (one-hot encoded).
- The other 38 features are numeric and passed through unchanged.
- After preprocessing there are **122 feature columns**.
- No missing values in any file.
- 17 attack types appear **only in the test set** (e.g. `apache2`, `mscan`,
  `processtable`, `snmpguess`, `mailbomb`, ...).

`data/processed/` holds tiny hand-made files for testing the dashboard's upload
validation: `t_header.csv` (valid), `t_noheader.csv` (raw NSL-KDD format),
`t_nolabel.csv`, `t_missing_col.csv`, `t_nonnumeric.csv`, `t_empty.csv`.

## Pipeline

```text
data/raw/*.csv
   │  data_loader.load_train_test()       -> add column names, validate label
   ▼
preprocessing.preprocess_train_test()     -> drop 'difficulty', label -> 0/1,
   │                                         OneHotEncoder(handle_unknown="ignore")
   │                                         fitted on TRAIN only
   ▼
train.train_model()  (baseline)           RandomForest(n_estimators=100, random_state=42)
experiments.main()   (Phase 2)            grouped 5-fold CV -> choose model + threshold
   ▼
evaluate / experiments                    metrics JSON, confusion matrix PNG,
   │                                       detection rate per attack type
   ▼
explain.py                                 SHAP TreeExplainer (attack-class values)
   ▼
predict.py + app.py                        predictions, explanations, history
```

### Phase 2 model selection (`src/experiments.py`)

1. **Grouped 5-fold CV on train data only** (`GroupKFold`). Every attack type
   is kept together in one fold, so each fold scores the model on attack types
   it has not seen (mimicking the unseen attacks in the test set). Normal rows
   are spread over 50 random groups. The preprocessor is refitted per fold.
2. Grid: `rf_baseline` (no class weight) and `rf_balanced`
   (`class_weight="balanced"`) × thresholds 0.3 / 0.4 / 0.5.
3. Objective: **maximise attack recall subject to validation FPR <= 10 %**
   (`MAX_FPR = 0.10`). If no setting meets the cap, the lowest-FPR row is used.
4. Only the chosen setting is retrained on the full train set and evaluated
   **once** on the test set. Baseline files are **not** overwritten; results
   are saved with the `_selected` suffix.

**Selected:** `rf_baseline` at threshold **0.3** (`artifacts/reports/selected_config.json`).

### Phase 3 plan (`src/evaluate_plus.py`, unfinished)

Evaluate the saved baseline and selected models on KDDTest+ (no retraining)
on three slices: `full` (22,544 rows), `hard` (difficulty <= 20, the same rows
as KDDTest-21) and `easy` (difficulty == 21). Attack types are tagged
`unseen` (0 train samples), `rare` (< 100) or `seen`. The pure helpers
(`attack_status`, `difficulty_slices`, `build_attack_table`, `status_summary`)
are done and tested; `main()` stops after the file-existence check and there is
no `if __name__ == "__main__"` block yet.

## Module reference

| Module | Key functions / constants | Run directly |
|---|---|---|
| `config.py` | `PROJECT_ROOT`, `RAW_DATA_DIR`, `MODELS_DIR`, `REPORTS_DIR`, `FIGURES_DIR`, `TRAIN_FILE`, `TEST_FILE`, `FEATURE_COLUMNS` (41), `COLUMN_NAMES` (43), `CATEGORICAL_COLUMNS`, `LABEL_COLUMN="label"`, `NORMAL_LABEL="normal"`, `RANDOM_STATE=42`, `ensure_directories()` | – |
| `data_loader.py` | `load_csv(path, column_names)`, `validate_label_column(df)`, `load_train_test()`, `summarize_dataframe(df)` | `python -m src.data_loader` (prints summaries) |
| `preprocessing.py` | `NUMERIC_COLUMNS`, `drop_unused_columns`, `make_binary_target`, `build_preprocessor`, `preprocess_train_test`, `save_preprocessor`, `load_preprocessor` | `python -m src.preprocessing` |
| `train.py` | `train_model`, `save_model`, `load_model`, `DEFAULT_MODEL_PATH` | `python -m src.train` (baseline train + evaluate + log run) |
| `evaluate.py` | `compute_metrics`, `plot_confusion_matrix`, `save_metrics`, `evaluate_and_save`, `recall_by_attack_type` | `python -m src.evaluate` (writes `recall_by_attack_test.csv`) |
| `experiments.py` | `THRESHOLDS`, `MAX_FPR`, `N_FOLDS`, `MODEL_SETTINGS`, `make_groups`, `metrics_at_threshold`, `select_best`, `detection_by_attack`, `make_model`, `out_of_fold_probabilities`, `run_validation_grid`, `main` | `python -m src.experiments` (several minutes) |
| `evaluate_plus.py` | `attack_status`, `difficulty_slices`, `build_attack_table`, `status_summary`, `main` (incomplete) | not runnable yet |
| `explain.py` | `build_explainer`, `compute_shap_values`, `global_importance`, `explain_single`, `plot_global_importance`, `plot_single_explanation` | `python -m src.explain` (500-row global SHAP + `neptune` / `guess_passwd` examples) |
| `predict.py` | `predict_dataframe(df, model, preprocessor, threshold=0.5)`, `predict_one(record)` | `python -m src.predict` (10 random test rows) |
| `history.py` | `append_predictions`, `load_history`, `clear_history`, `log_run`, `load_run_history` | `python -m src.history` |

SHAP convention: all SHAP values are for the **attack class**. Positive =
pushes toward Attack (red in charts), negative = toward Normal (blue).

## Streamlit dashboard

`streamlit run app.py` (opens on `http://localhost:8501`). It loads the
**baseline** model (`random_forest.joblib` + `preprocessor.joblib`), not the
Phase 2 selected model. If those files are missing it tells you to run
`python -m src.train`.

- **Sidebar:** attack threshold slider (0.05–0.95, default 0.50). Phase 2
  found 0.3 to be the best threshold.
- **Detect and Explain tab**
  - *Sample from test set:* pick a row (or a random one), see prediction,
    attack probability, actual label, a SHAP bar chart of the top 10 features
    and the raw record; save it to history.
  - *Upload CSV:* CSV/TXT with all 41 feature columns (label optional);
    tick "no header row" for raw NSL-KDD files. The file is validated
    (missing columns, non-numeric values, empty cells), predictions are
    shown (first 500 rows), downloadable as CSV, can be saved to history, and
    any row can be explained.
- **Model Performance tab:** saved train/test metrics (threshold 0.5),
  confusion matrices, detection rate by attack type, global SHAP chart.
- **History tab:** saved predictions (with a clear button) and the training
  run log.

## Results so far

Test set = **KDDTest-21**.

| Metric | Baseline train (thr 0.5) | Baseline test (thr 0.5) | Selected test (thr 0.3) |
|---|---|---|---|
| Accuracy | 0.9999 | 0.5784 | 0.6730 |
| Precision | 0.9999 | 0.9504 | 0.9537 |
| Recall | 0.9999 | 0.5115 | **0.6311** |
| F1 | 0.9999 | 0.6651 | 0.7595 |
| ROC-AUC | 1.0000 | 0.8149 | 0.8149 |
| FP / FN | 4 / 3 | 259 / 4,737 | 297 / 3,578 |
| False-positive rate | – | 0.120 | 0.138 |

Validation (grouped CV) for the selected setting: recall 0.925, FPR 0.0016.
Note the test FPR (0.138) is above the 10 % cap that was met on validation.

**Detection by attack type (test):**
- Near 100 %: `neptune`, `smurf`, `satan`, `ipsweep`, `portsweep`, `nmap`,
  `back`, `saint`, `pod`.
- Weak: `guess_passwd` (0 % → 0.2 %; only 53 train vs 1,231 test samples),
  `warezmaster` (17 % → 52 %), `processtable`, `snmpguess`, `mailbomb`,
  `snmpgetattack`, `httptunnel` (mostly unseen in training).
- Causes: distribution shift (unseen attacks) and class imbalance (rare R2L/U2R).

**Top SHAP features (global, 500 test rows):** `src_bytes`, `dst_bytes`,
`count`, `flag_SF`, `dst_host_same_srv_rate`. A `guess_passwd` record looks
like an ordinary successful login (`logged_in=1`, `flag_SF=1`), which explains
why the model misses it.

## Setup (Windows / PowerShell)

1. Install Python 3.10+ (tick **Add Python to PATH**).
2. Open the **inner** `XAI-NIDS` folder in VS Code and a PowerShell terminal.
3. Create and activate the virtual environment:

   ```powershell
   python -m venv .venv
   ```

   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

   If PowerShell blocks the script:

   ```powershell
   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
   ```

4. Install dependencies:

   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

5. Verify:

   ```powershell
   python -c "import pandas, numpy, sklearn, shap, streamlit, plotly, matplotlib, joblib, pytest; print('All imports OK')"
   ```

6. Put the NSL-KDD files in `data/raw/` as `train.csv` (KDDTrain+),
   `test.csv` (KDDTest-21) and `test_plus.csv` (KDDTest+).

## How to run

Run from the project root with `.venv` active, in this order:

```powershell
python -m src.train
```

```powershell
python -m src.evaluate
```

```powershell
python -m src.explain
```

```powershell
python -m src.experiments
```

```powershell
streamlit run app.py
```

Optional checks: `python -m src.data_loader`, `python -m src.preprocessing`,
`python -m src.predict`, `python -m src.history`.

Note: every `src.train` and `src.experiments` run **appends** a row to
`artifacts/reports/training_history.csv` and overwrites the matching
model/report files.

## Tests

```powershell
pytest -v
```

32 tests, all passing (checked 3 Dec 2026). They use small synthetic data or
temp folders, so no real dataset or saved model is needed.

| File | Tests | Covers |
|---|---|---|
| `test_data_loader.py` | 5 | loading, header stripping, missing file, label check |
| `test_preprocessing.py` | 5 | drop difficulty, binary target, one-hot, unseen categories, missing label |
| `test_predict.py` | 4 | output format, threshold 0, `predict_one`, missing columns |
| `test_explain.py` | 4 | SHAP shape, sorted importance, top-N, one-row check |
| `test_history.py` | 5 | prediction + run history CSV logs |
| `test_experiments.py` | 6 | grouping, threshold metrics, `select_best`, per-attack detection |
| `test_evaluate.py` | 3 | `evaluate_plus` helpers (status, slices, attack table) |

## Generated artifacts

| Path | Produced by |
|---|---|
| `models/preprocessor.joblib`, `models/random_forest.joblib` | `src.train` (used by the app) |
| `models/preprocessor_selected.joblib`, `models/random_forest_selected.joblib` | `src.experiments` |
| `reports/metrics_train.json`, `metrics_test.json` | `src.train` |
| `reports/metrics_train_selected.json`, `metrics_test_selected.json`, `selected_config.json`, `experiment_validation.csv`, `recall_by_attack_test_selected.csv` | `src.experiments` |
| `reports/recall_by_attack_test.csv` | `src.evaluate` |
| `reports/shap_global_importance.csv` | `src.explain` |
| `reports/training_history.csv` | `src.train`, `src.experiments` |
| `reports/prediction_history.csv` | dashboard "save" buttons (created on first save) |
| `figures/confusion_matrix_{train,test,test_selected}.png` | `src.train`, `src.experiments` |
| `figures/shap_global_importance.png`, `shap_single_neptune.png`, `shap_single_guess_passwd.png` | `src.explain` |

(All paths above are under `artifacts/`.)

## Project status

| Stage | Status |
|---|---|
| Environment setup | Done |
| Data loading + preprocessing | Done, tested |
| Baseline Random Forest + evaluation | Done |
| Prediction (`predict.py`) | Done, tested |
| SHAP explanations (`explain.py`) | Done, tested |
| History (`history.py`) | Done, tested |
| Streamlit dashboard (`app.py`) | Working (uses baseline model) |
| Phase 2: grouped CV model/threshold selection | Done |
| Phase 3: KDDTest+ evaluation (`evaluate_plus.py`) | Helpers done + tested, `main()` unfinished |
| `src/data_analysis.py` | Empty placeholder |
| `docs/architecture.md`, `docs/project_report.md` | Empty |
| Git repository | Not initialised |

Detailed day-by-day notes are in [docs/daily_log.md](docs/daily_log.md).
A plain-language presentation/viva guide is in
[docs/PRESENTATION_GUIDE.md](docs/PRESENTATION_GUIDE.md).

## Known limitations and notes

- Low test recall is a genuine NSL-KDD limitation (unseen and rare attacks),
  not a bug. Report it as such.
- Train metrics ≈ 1.0 show the forest fits the training data almost perfectly;
  test performance is the meaningful number.
- SHAP explains the **model's** behaviour, not the real cause of an attack.
- The dashboard's Model Performance tab shows baseline metrics at threshold
  0.5; moving the slider does not change them.
- Always save files before running tests (a past 10-vs-14 test count issue was
  caused by unsaved files).
