"""Phase 2: model comparison with grouped validation, then one final test evaluation.

Method
------
1. Grouped 5-fold validation on TRAIN data only. Every attack type is kept
   together in one fold, so each model is scored on attack types it has not
   seen. Normal rows are split randomly. The test files are never used here.
2. Two models x three thresholds (0.3, 0.4, 0.5) are compared:
   - rf_baseline: Random Forest, 100 trees
   - rf_balanced: Random Forest, 100 trees, class_weight="balanced"
3. Selection objective: maximize attack recall, subject to a false-positive
   rate (FP / (FP + TN)) of at most MAX_FPR on the validation folds.
4. Only the selected setting is trained on the full training set and
   evaluated ONCE on the test set (KDDTest-21).

Run with:  python -m src.experiments
"""

import json
from typing import Dict, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from src import config, evaluate, history, preprocessing

THRESHOLDS = [0.3, 0.4, 0.5]
MAX_FPR = 0.10
N_FOLDS = 5
N_NORMAL_GROUPS = 50
MODEL_SETTINGS = {"rf_baseline": None, "rf_balanced": "balanced"}

SELECTED_MODEL_PATH = config.MODELS_DIR / "random_forest_selected.joblib"


# ---------------------------------------------------------------------------
# Pure helper functions (unit-tested)
# ---------------------------------------------------------------------------
def make_groups(raw_labels: pd.Series, random_state: int = config.RANDOM_STATE) -> np.ndarray:
    """Group id per row: the attack name for attacks, a random bucket for normal rows."""
    labels = raw_labels.astype(str).str.strip().str.lower().to_numpy()
    groups = labels.astype(object)
    is_normal = labels == config.NORMAL_LABEL
    rng = np.random.default_rng(random_state)
    buckets = rng.integers(0, N_NORMAL_GROUPS, size=int(is_normal.sum()))
    groups[is_normal] = [f"normal_{b}" for b in buckets]
    return groups


def metrics_at_threshold(y_true, proba, threshold: float) -> Dict[str, float]:
    """Classification metrics when 'attack' means probability >= threshold."""
    y_true = np.asarray(y_true).astype(int)
    pred = (np.asarray(proba) >= threshold).astype(int)

    tp = int(((pred == 1) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    tn = int(((pred == 0) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())

    def ratio(a: float, b: float) -> float:
        return float(a / b) if b > 0 else 0.0

    precision = ratio(tp, tp + fp)
    recall = ratio(tp, tp + fn)
    try:
        auc = float(roc_auc_score(y_true, proba))
    except ValueError:  # only one class present
        auc = float("nan")

    return {
        "threshold": float(threshold),
        "accuracy": ratio(tp + tn, len(y_true)),
        "precision": precision,
        "recall": recall,
        "f1_score": ratio(2 * precision * recall, precision + recall),
        "roc_auc": auc,
        "false_positive_rate": ratio(fp, fp + tn),
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "true_positive": tp,
    }


def select_best(results: pd.DataFrame, max_fpr: float = MAX_FPR) -> Tuple[pd.Series, bool]:
    """Pick the row with the highest recall among rows with FPR <= max_fpr.

    Returns (row, cap_was_met). If no row meets the cap, the lowest-FPR row is
    returned and cap_was_met is False.
    """
    allowed = results[results["false_positive_rate"] <= max_fpr]
    if allowed.empty:
        best = results.sort_values(["false_positive_rate", "recall"], ascending=[True, False]).iloc[0]
        return best, False
    best = allowed.sort_values(["recall", "precision"], ascending=False).iloc[0]
    return best, True


def detection_by_attack(raw_labels: pd.Series, proba, threshold: float) -> pd.DataFrame:
    """Per attack type: number of samples and fraction detected at the given threshold."""
    df = pd.DataFrame(
        {
            "attack": raw_labels.astype(str).str.strip().str.lower().to_numpy(),
            "detected": (np.asarray(proba) >= threshold).astype(int),
        }
    )
    df = df[df["attack"] != config.NORMAL_LABEL]
    return (
        df.groupby("attack")["detected"]
        .agg(samples="count", detected_ratio="mean")
        .sort_values("samples", ascending=False)
    )


# ---------------------------------------------------------------------------
# Model training helpers
# ---------------------------------------------------------------------------
def make_model(class_weight: Optional[str]) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=100,
        class_weight=class_weight,
        random_state=config.RANDOM_STATE,
        n_jobs=-1,
    )


def out_of_fold_probabilities(train_raw: pd.DataFrame) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """Grouped cross-validation on train data. Returns ({model: probabilities}, y)."""
    df = preprocessing.drop_unused_columns(train_raw)
    y = preprocessing.make_binary_target(df[config.LABEL_COLUMN]).to_numpy()
    X_raw = df[config.FEATURE_COLUMNS]
    groups = make_groups(train_raw[config.LABEL_COLUMN])

    oof = {name: np.zeros(len(df)) for name in MODEL_SETTINGS}
    folds = GroupKFold(n_splits=N_FOLDS).split(X_raw, y, groups)

    for fold, (tr_idx, va_idx) in enumerate(folds, start=1):
        held_out = sorted(set(groups[va_idx]) - {g for g in groups[va_idx] if g.startswith("normal_")})
        print(f"Fold {fold}/{N_FOLDS}: held-out attack types = {held_out}")

        prep = preprocessing.build_preprocessor()  # fitted on the training part of this fold only
        X_tr = prep.fit_transform(X_raw.iloc[tr_idx])
        X_va = prep.transform(X_raw.iloc[va_idx])

        for name, class_weight in MODEL_SETTINGS.items():
            model = make_model(class_weight)
            model.fit(X_tr, y[tr_idx])
            oof[name][va_idx] = model.predict_proba(X_va)[:, 1]

    return oof, y


def run_validation_grid(train_raw: pd.DataFrame) -> pd.DataFrame:
    """Score every (model, threshold) pair on the out-of-fold predictions."""
    oof, y = out_of_fold_probabilities(train_raw)
    rows = []
    for name, proba in oof.items():
        for threshold in THRESHOLDS:
            m = metrics_at_threshold(y, proba, threshold)
            m["model"] = name
            rows.append(m)
    columns = ["model", "threshold", "precision", "recall", "f1_score", "roc_auc",
               "false_positive_rate", "false_positive", "false_negative",
               "true_positive", "true_negative", "accuracy"]
    return pd.DataFrame(rows)[columns]


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------
def main() -> None:
    from src.data_loader import load_train_test

    config.ensure_directories()
    train_raw, test_raw = load_train_test()

    # ---- Step 1: grouped validation on TRAIN only ----
    print(f"Grouped {N_FOLDS}-fold validation (2 models x {N_FOLDS} folds, this takes several minutes)...")
    grid = run_validation_grid(train_raw)
    grid.to_csv(config.REPORTS_DIR / "experiment_validation.csv", index=False)

    print("\n=== VALIDATION RESULTS (unseen attack types, train data only) ===")
    print(grid.round(4).to_string(index=False))

    # ---- Step 2: select by the stated objective ----
    best, cap_met = select_best(grid)
    chosen_model, chosen_threshold = best["model"], float(best["threshold"])
    print(f"\nObjective: maximize recall subject to false-positive rate <= {MAX_FPR:.0%}")
    if not cap_met:
        print("WARNING: no setting met the cap. The lowest false-positive-rate setting was chosen.")
    print(f"Selected: {chosen_model} at threshold {chosen_threshold}")

    # ---- Step 3: train the selected model on full train, evaluate on test ONCE ----
    X_train, y_train, X_test, y_test, preprocessor = preprocessing.preprocess_train_test(
        train_raw, test_raw
    )
    model = make_model(MODEL_SETTINGS[chosen_model])
    model.fit(X_train, y_train)

    train_metrics = metrics_at_threshold(y_train, model.predict_proba(X_train)[:, 1], chosen_threshold)
    test_proba = model.predict_proba(X_test)[:, 1]
    test_metrics = metrics_at_threshold(y_test, test_proba, chosen_threshold)

    print("\n=== SELECTED MODEL ON KDDTest-21 (evaluated once) ===")
    for key in ("accuracy", "precision", "recall", "f1_score", "roc_auc", "false_positive_rate"):
        print(f"{key:>20}: {test_metrics[key]:.4f}")
    print(f"Confusion matrix -> TN={test_metrics['true_negative']}, FP={test_metrics['false_positive']}, "
          f"FN={test_metrics['false_negative']}, TP={test_metrics['true_positive']}")
    print("Baseline reference (threshold 0.5): recall 0.5115, precision 0.9504, FP 259, FN 4737")

    # ---- Step 4: save everything (baseline files are not overwritten) ----
    joblib.dump(model, SELECTED_MODEL_PATH)
    preprocessing.save_preprocessor(preprocessor, config.MODELS_DIR / "preprocessor_selected.joblib")
    evaluate.save_metrics(test_metrics, config.REPORTS_DIR / "metrics_test_selected.json")
    evaluate.save_metrics(train_metrics, config.REPORTS_DIR / "metrics_train_selected.json")
    evaluate.plot_confusion_matrix(
        test_metrics,
        title=f"Confusion Matrix (test, {chosen_model}, threshold {chosen_threshold})",
        save_path=config.FIGURES_DIR / "confusion_matrix_test_selected.png",
    )
    detection_by_attack(test_raw[config.LABEL_COLUMN], test_proba, chosen_threshold).to_csv(
        config.REPORTS_DIR / "recall_by_attack_test_selected.csv"
    )
    with open(config.REPORTS_DIR / "selected_config.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "model": chosen_model,
                "class_weight": MODEL_SETTINGS[chosen_model],
                "threshold": chosen_threshold,
                "objective": f"max recall subject to validation FPR <= {MAX_FPR}",
                "cap_met": bool(cap_met),
                "validation": "grouped by attack type, train data only",
            },
            f,
            indent=4,
        )

    history.log_run(
        model_name=f"{chosen_model}(threshold={chosen_threshold})",
        train_metrics=train_metrics,
        test_metrics=test_metrics,
        notes=f"Phase 2 selected by grouped validation (FPR cap {MAX_FPR})",
    )
    print(f"\nSaved reports in: {config.REPORTS_DIR}")
    print(f"Saved model in:   {SELECTED_MODEL_PATH}")


if __name__ == "__main__":
    main()