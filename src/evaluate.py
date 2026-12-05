"""Evaluation helpers: metrics, confusion matrix plot, and report saving."""

import json
from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")  # no pop-up windows, just save images
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src import config


def compute_metrics(model, X, y) -> Dict[str, float]:
    """Compute classification metrics. Attack (1) is the positive class."""
    y_pred = model.predict(X)
    y_proba = model.predict_proba(X)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y, y_pred, labels=[0, 1]).ravel()

    return {
        "accuracy": float(accuracy_score(y, y_pred)),
        "precision": float(precision_score(y, y_pred, zero_division=0)),
        "recall": float(recall_score(y, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, y_proba)),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }


def plot_confusion_matrix(metrics: Dict[str, float], title: str, save_path: Path) -> Path:
    """Draw a confusion matrix from the metrics dictionary and save it as PNG."""
    cm = np.array(
        [
            [metrics["true_negative"], metrics["false_positive"]],
            [metrics["false_negative"], metrics["true_positive"]],
        ]
    )
    labels = ["Normal", "Attack"]

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], labels=labels)
    ax.set_yticks([0, 1], labels=labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)

    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > cm.max() / 2 else "black"
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", color=color)

    fig.tight_layout()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


def save_metrics(metrics: Dict[str, float], path: Path) -> Path:
    """Save metrics as a JSON report."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)
    return path


def evaluate_and_save(model, X, y, split_name: str = "test") -> Dict[str, float]:
    """Compute metrics, print them, and save JSON + confusion matrix image."""
    metrics = compute_metrics(model, X, y)

    print(f"\n=== {split_name.upper()} RESULTS ===")
    for name in ("accuracy", "precision", "recall", "f1_score", "roc_auc"):
        print(f"{name:>10}: {metrics[name]:.4f}")
    print(
        f"Confusion matrix -> TN={metrics['true_negative']}, FP={metrics['false_positive']}, "
        f"FN={metrics['false_negative']}, TP={metrics['true_positive']}"
    )

    save_metrics(metrics, config.REPORTS_DIR / f"metrics_{split_name}.json")
    plot_confusion_matrix(
        metrics,
        title=f"Confusion Matrix ({split_name})",
        save_path=config.FIGURES_DIR / f"confusion_matrix_{split_name}.png",
    )
    return metrics
def recall_by_attack_type(model, X, raw_labels) -> pd.DataFrame:
    """For each attack type, show how many samples exist and what fraction was detected."""
    y_pred = model.predict(X)
    df = pd.DataFrame(
        {
            "attack": raw_labels.astype(str).str.strip().str.lower().values,
            "predicted_attack": y_pred,
        }
    )
    df = df[df["attack"] != config.NORMAL_LABEL]
    result = (
        df.groupby("attack")["predicted_attack"]
        .agg(samples="count", detected_ratio="mean")
        .sort_values("samples", ascending=False)
    )
    return result


if __name__ == "__main__":
    # Run with: python -m src.evaluate
    from src import preprocessing
    from src.data_loader import load_train_test
    from src.train import load_model

    _, test_raw = load_train_test()
    preprocessor = preprocessing.load_preprocessor()
    model = load_model()

    test_clean = preprocessing.drop_unused_columns(test_raw)
    X_test = preprocessor.transform(test_clean[config.FEATURE_COLUMNS])

    table = recall_by_attack_type(model, X_test, test_raw[config.LABEL_COLUMN])
    print(table.to_string())

    out_path = config.REPORTS_DIR / "recall_by_attack_test.csv"
    table.to_csv(out_path)
    print(f"\nSaved to: {out_path}")