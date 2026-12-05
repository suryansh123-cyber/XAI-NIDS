"""Phase 3: evaluate saved models on KDDTest+ (no retraining, no tuning).

KDDTest-21 is the subset of KDDTest+ with difficulty <= 20, so the two test sets
are NOT independent. Results are reported on three slices of KDDTest+:
  - full : all 22,544 rows
  - hard : difficulty <= 20 (the same 11,850 rows as KDDTest-21)
  - easy : difficulty == 21
The 'difficulty' column is used for reporting only, never for model selection.

Run with:  python -m src.evaluate_plus
Needs:     data/raw/test_plus.csv  and the outputs of  python -m src.experiments
"""

import json
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd

from src import config, evaluate, experiments, preprocessing
from src.data_loader import load_csv, load_train_test

TEST_PLUS_FILE = config.RAW_DATA_DIR / "test_plus.csv"
RARE_BELOW = 100  # an attack with fewer than this many TRAIN samples is called "rare"

BASELINE_MODEL = config.MODELS_DIR / "random_forest.joblib"
BASELINE_PREPROCESSOR = config.MODELS_DIR / "preprocessor.joblib"
SELECTED_MODEL = config.MODELS_DIR / "random_forest_selected.joblib"
SELECTED_PREPROCESSOR = config.MODELS_DIR / "preprocessor_selected.joblib"
SELECTED_CONFIG = config.REPORTS_DIR / "selected_config.json"


# ---------------------------------------------------------------------------
# Pure helpers (unit-tested)
# ---------------------------------------------------------------------------
def attack_status(train_count: int) -> str:
    """'unseen' (0 train samples), 'rare' (< RARE_BELOW) or 'seen'."""
    if train_count <= 0:
        return "unseen"
    if train_count < RARE_BELOW:
        return "rare"
    return "seen"


def difficulty_slices(difficulty: pd.Series) -> Dict[str, np.ndarray]:
    """Boolean masks for the full, hard (<= 20) and easy (== 21) slices."""
    d = pd.to_numeric(difficulty).to_numpy()
    return {"full": np.ones(len(d), dtype=bool), "hard": d <= 20, "easy": d == 21}


def build_attack_table(
    raw_labels: pd.Series,
    probas: Dict[str, Tuple[np.ndarray, float]],
    train_counts: pd.Series,
) -> pd.DataFrame:
    """Per attack type: test samples, train samples, status, detection ratio per model.

    probas maps a model name to (attack probabilities, threshold).
    """
    table = None
    for name, (proba, threshold) in probas.items():
        t = experiments.detection_by_attack(raw_labels, proba, threshold)
        t = t.rename(columns={"detected_ratio": f"detected_{name}"})
        table = t if table is None else table.join(t[[f"detected_{name}"]])

    table.insert(1, "train_samples", [int(train_counts.get(a, 0)) for a in table.index])
    table.insert(2, "status", [attack_status(n) for n in table["train_samples"]])
    return table


def status_summary(table: pd.DataFrame, detected_column: str) -> pd.DataFrame:
    """Detection rate grouped by seen / rare / unseen (weighted by samples)."""
    rows = []
    for status, group in table.groupby("status"):
        samples = int(group["samples"].sum())
        detected = float((group["samples"] * group[detected_column]).sum() / samples)
        rows.append(
            {
                "status": status,
                "attack_types": len(group),
                "samples": samples,
                "detected_ratio": round(detected, 4),
            }
        )
    return pd.DataFrame(rows).sort_values("samples", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def _load_threshold() -> float:
    if not SELECTED_CONFIG.exists():
        raise FileNotFoundError(f"{SELECTED_CONFIG} not found. Run: python -m src.experiments")
    with open(SELECTED_CONFIG, encoding="utf-8") as f:
        return float(json.load(f)["threshold"])


def _attack_probability(model, preprocessor, raw: pd.DataFrame) -> np.ndarray:
    X = preprocessor.transform(raw[config.FEATURE_COLUMNS])
    return model.predict_proba(X)[:, 1]


def main() -> None:
    config.ensure_directories()

    if not TEST_PLUS_FILE.exists():
        raise FileNotFoundError(
    f"{TEST_PLUS_FILE} not found. Copy KDDTest+.txt to the data directory."
)