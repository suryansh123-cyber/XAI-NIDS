"""Save prediction history and training-run history as CSV files."""

from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Union

import pandas as pd

from src import config

PathLike = Union[str, Path]

PREDICTION_HISTORY_FILE = config.REPORTS_DIR / "prediction_history.csv"
RUN_HISTORY_FILE = config.REPORTS_DIR / "training_history.csv"


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def append_predictions(
    results: pd.DataFrame,
    source: str = "manual",
    path: PathLike = PREDICTION_HISTORY_FILE,
) -> Path:
    """Append prediction results (output of predict_dataframe) to the history file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    rows = results.copy()
    rows.insert(0, "record_id", results.index)
    rows.insert(0, "source", source)
    rows.insert(0, "timestamp", _now())

    rows.to_csv(path, mode="a", header=not path.exists(), index=False)
    return path


def load_history(path: PathLike = PREDICTION_HISTORY_FILE) -> pd.DataFrame:
    """Load the prediction history (empty table if nothing has been saved yet)."""
    path = Path(path)
    if not path.exists():
        return pd.DataFrame(
            columns=["timestamp", "source", "record_id", "prediction", "label", "attack_probability"]
        )
    return pd.read_csv(path)


def clear_history(path: PathLike = PREDICTION_HISTORY_FILE) -> bool:
    """Delete the history file. Returns True if something was deleted."""
    path = Path(path)
    if path.exists():
        path.unlink()
        return True
    return False


def log_run(
    model_name: str,
    train_metrics: Dict[str, float],
    test_metrics: Dict[str, float],
    notes: str = "",
    path: PathLike = RUN_HISTORY_FILE,
) -> Path:
    """Append one training run (key metrics) to the training history file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    row = {
        "timestamp": _now(),
        "model": model_name,
        "train_accuracy": round(train_metrics["accuracy"], 4),
        "test_accuracy": round(test_metrics["accuracy"], 4),
        "test_precision": round(test_metrics["precision"], 4),
        "test_recall": round(test_metrics["recall"], 4),
        "test_f1": round(test_metrics["f1_score"], 4),
        "test_roc_auc": round(test_metrics["roc_auc"], 4),
        "notes": notes,
    }
    pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False)
    return path


def load_run_history(path: PathLike = RUN_HISTORY_FILE) -> pd.DataFrame:
    """Load the training-run history (empty table if none yet)."""
    path = Path(path)
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


if __name__ == "__main__":
    # Run with: python -m src.history
    print("Prediction history:")
    print(load_history().tail(10).to_string())
    print("\nTraining history:")
    print(load_run_history().to_string())