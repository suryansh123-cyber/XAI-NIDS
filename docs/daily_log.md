# XAI-NIDS: Daily Progress Log

**Project:** XAI-NIDS (Explainable Machine Learning-Based Network Intrusion Detection System)
**Type:** B.Tech Major Project
**Dataset:** NSL-KDD
**Tech stack:** Python 3.13.1, pandas, numpy, scikit-learn, SHAP, Streamlit, Plotly, Matplotlib, joblib, pytest

---

## Day 1: Tuesday, 10 November 2026

### Work done today

**1. Project structure**
- Created the full folder structure (`data/`, `artifacts/`, `src/`, `tests/`, `docs/`) with empty files.
- Fixed a nested-folder issue: project files were inside `XAI-NIDS/XAI-NIDS/`, so I opened the inner folder in VS Code and recreated `.venv` there.

**2. Environment setup**
- Created the virtual environment (`.venv`) and activated it in PowerShell.
- Installed all dependencies from `requirements.txt`.
- Verified that all imports work (`All imports OK`).
- Versions installed: pandas 3.1.1, numpy 2.5.4, scikit-learn 1.9.1, shap 0.54.1, streamlit 1.67.0, plotly 7.1.0, matplotlib 3.11.2, pytest 9.2.0.

**3. Files written**
- `requirements.txt`, `.gitignore`, `README.md`, `src/__init__.py`, `tests/__init__.py`
- `src/config.py`: paths, NSL-KDD column names, label settings
- `src/data_loader.py`: CSV loading, validation, summary
- `src/preprocessing.py`: drop `difficulty`, binary target (normal = 0, attack = 1), one-hot encoding fitted on train only, saved preprocessor
- `src/train.py`: Random Forest (100 trees), save/load model
- `src/evaluate.py`: metrics, confusion matrix plots, JSON reports, recall by attack type
- `src/predict.py` and `tests/test_predict.py`: written, **not yet verified**
- `tests/test_data_loader.py`, `tests/test_preprocessing.py`

**4. Dataset**
- Downloaded NSL-KDD and renamed the files to `data/raw/train.csv` and `data/raw/test.csv`.
- Train: 125,973 rows x 43 columns. Test: 11,850 rows x 43 columns.
- The test file is **KDDTest-21** (not the standard KDDTest+, which has 22,544 rows). It is a harder subset, so accuracy will be lower.
- No missing values in either file.
- After preprocessing there are 122 feature columns, identical in train and test.
- Attack ratio: train 0.465, test 0.818.

**5. Bugs and issues fixed**
- `requirements.txt` not found: caused by the nested folder.
- Indentation bug in `data_loader.py`: the `try/except` block was inside the `if` block.
- Pandas `EmptyDataError`: replaced with a clean custom error message.

### Results

| Metric | Train | Test |
|---|---|---|
| Accuracy | 0.9999 | 0.5784 |
| Precision | 0.9999 | 0.9504 |
| Recall | 0.9999 | 0.5115 |
| F1 score | 0.9999 | 0.6651 |
| ROC-AUC | 1.0000 | 0.8149 |

Test confusion matrix: TN = 1893, FP = 259, FN = 4737, TP = 4961.

### Key findings

- **Strong detection (about 100%):** DoS and Probe attacks such as `neptune`, `smurf`, `satan`, `ipsweep`, `portsweep`, `nmap`, `back`, `teardrop`, `saint`.
- **Weak detection:** R2L/U2R attacks and novel attacks.
  - 17 attack types appear only in the test set (`apache2`, `httptunnel`, `mailbomb`, `mscan`, `named`, `processtable`, `ps`, `saint`, `sendmail`, `snmpgetattack`, `snmpguess`, `sqlattack`, `udpstorm`, `worm`, `xlock`, `xsnoop`, `xterm`). They are about 3,740 test samples, and about 2,650 of them were missed.
  - Rare seen attacks: `guess_passwd` has only 53 train samples against 1,231 test samples (0% detected). `warezmaster` has 20 train samples against 944 test samples (about 17% detected).
- **Two causes of the low test recall:** distribution shift (unseen attacks) and class imbalance (rare R2L attacks).
- This is a genuine, reportable limitation of NSL-KDD, not a bug.

### Generated files
- `artifacts/models/preprocessor.joblib`
- `artifacts/models/random_forest.joblib`
- `artifacts/reports/metrics_train.json`, `metrics_test.json`, `recall_by_attack_test.csv`
- `artifacts/figures/confusion_matrix_train.png`, `confusion_matrix_test.png`

### Tests
- 10 tests passed (`test_data_loader` + `test_preprocessing`).
- 4 new tests for `predict.py` written: **pending run**, expected total 14.

### Current project stage

| Stage | Status |
|---|---|
| Environment setup | Done |
| Data loading | Done |
| Preprocessing | Done |
| Model training | Done (baseline Random Forest) |
| Evaluation | Done (baseline) |
| Prediction (`predict.py`) | Code written, verification pending |
| SHAP explanations (`explain.py`) | Not started |
| Training history (`history.py`) | Not started |
| Streamlit app (`app.py`) | Not started |
| Model improvement | Not started |
| Documentation and final report | Not started |

### To do tomorrow (Day 2)
1. Run `pytest -v` (expect 14 passed) and `python -m src.predict`, then confirm the output.
2. Write `src/explain.py`: SHAP global feature importance and a single-prediction explanation.
3. Write `tests/test_explain.py`.
4. Analyze why `neptune`/`smurf` are detected and why `guess_passwd` is missed, using SHAP.
5. Write `src/history.py` (save prediction/training history).
6. Start `app.py` (Streamlit dashboard).

### Later improvements (planned)
- Try `class_weight="balanced"` and a lower decision threshold, then compare results.
- Download KDDTest+ and compare results on both test sets.
- Fill in `docs/architecture.md` and `docs/project_report.md`.

### Notes
- Always run commands from `...\XAI-NIDS\XAI-NIDS>` with `(.venv)` active.
- Always save files (`Ctrl + S`) before running tests.
- Report the test set as KDDTest-21 and discuss the low recall honestly in the limitations section.

---
### Update (evening): SHAP, history and Streamlit app

**Files written and verified**
- `src/predict.py` and `tests/test_predict.py`: first run showed 10 tests collected instead of 14, so both files had not been saved. Pasted and saved again, then 14 tests passed.
- `src/explain.py` and `tests/test_explain.py`: SHAP TreeExplainer, global importance, single-prediction explanation.
- `src/history.py`: CSV logs for predictions and training runs. `src/train.py` now logs every run automatically.
- `app.py`: Streamlit dashboard with 3 tabs (Detect and Explain, Model Performance, History) and a sidebar threshold slider.

**Tests:** 18 passed (5 data_loader, 4 explain, 4 predict, 5 preprocessing).

**Prediction check (10 random test rows)**
- Flagged as attack: 2 `neptune` (probability 1.00) and 1 `mscan` (0.79).
- Missed: `ps` (0.21), `warezmaster` x3 (0.10, 0.40, 0.07), `guess_passwd` (0.07), `processtable` x2 (0.30, 0.24).
- Matches the earlier recall-by-attack table.

**SHAP results** (global importance on 500 random test rows)

| Rank | Feature | Mean abs SHAP |
|---|---|---|
| 1 | src_bytes | 0.0876 |
| 2 | dst_bytes | 0.0599 |
| 3 | count | 0.0407 |
| 4 | flag_SF | 0.0299 |
| 5 | dst_host_same_srv_rate | 0.0272 |

- `neptune` example (probability 1.00): `src_bytes = 0`, `count = 228`, `flag_SF = 0`, `dst_bytes = 0`, `rerror_rate = 1` all push toward Attack. This looks like a flood of failed connections.
- `guess_passwd` example (probability 0.00): `logged_in = 1`, `flag_SF = 1`, `same_srv_rate = 1`, `count = 1` and normal-sized `src_bytes` / `dst_bytes` push toward Normal. The record looks like an ordinary successful login, which would explain the miss.
- Caution: this is based on a single example per attack type, so it is an observation, not proof. The explanation is for the model's behavior, not for the attack itself.

**Dashboard check**
- `python -m py_compile app.py` passed and `streamlit run app.py` started on `localhost:8501`.
- "Detect and Explain" tab verified: random row (smurf, row 2582) gave Attack at 1.00 with a SHAP bar chart, with threshold set to 0.30.
- Not yet verified: Upload CSV mode, saving to history, Model Performance tab, History tab.
- Terminal warnings (harmless): `use_container_width` is deprecated, and an Arrow warning for the raw-record table because of mixed text and numbers.

**Generated files (new today)**
- `artifacts/reports/shap_global_importance.csv`, `training_history.csv`
- `artifacts/figures/shap_global_importance.png`, `shap_single_neptune.png`, `shap_single_guess_passwd.png`

### Current project stage (end of Day 1)

| Stage | Status |
|---|---|
| Environment setup | Done |
| Data loading | Done |
| Preprocessing | Done |
| Model training (baseline Random Forest) | Done |
| Evaluation (baseline) | Done |
| Prediction (`predict.py`) | Done, tested |
| SHAP explanations (`explain.py`) | Done, tested |
| Training and prediction history (`history.py`) | Done (prediction history not yet tested from the app) |
| Streamlit app (`app.py`) | Working, partly verified |
| Model improvement | Not started |
| Documentation and final report | Not started |

### To do tomorrow (Day 2)
1. Fix the two Streamlit warnings (`width="stretch"` and `row.T.astype(str)`).
2. Test the remaining app features: Upload CSV, save to history, Model Performance tab, History tab.
3. Model improvement: try `class_weight="balanced"` and lower thresholds (0.3, 0.4), then compare recall and false alarms against the baseline. Log each run in `training_history.csv`.
4. Download KDDTest+ and evaluate on it too, to compare with KDDTest-21.
5. Look at the saved SHAP images and write short notes for the report.
6. Fill in `README.md` (features, screenshots, run instructions), `docs/architecture.md` and `docs/project_report.md`.
7. Optional: initialize Git and make the first commit.

### Notes
- Always save files (`Ctrl + S`) before running tests. Today's 10 vs 14 tests issue happened because `predict.py` was not saved.
- Test set is KDDTest-21. Report test recall (0.51) as a limitation, not a bug.
- Screenshot of the dashboard saved for the final report.