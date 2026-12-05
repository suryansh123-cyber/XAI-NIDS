"""SHAP explanations for the XAI-NIDS Random Forest model.

All SHAP values here are for the ATTACK class:
  positive value -> pushes the prediction toward "Attack"
  negative value -> pushes the prediction toward "Normal"
"""

from pathlib import Path
from typing import List, Optional

import matplotlib

matplotlib.use("Agg")  # save images only, no pop-up windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src import config


def build_explainer(model) -> shap.TreeExplainer:
    """Create a SHAP TreeExplainer for a tree-based model."""
    return shap.TreeExplainer(model)


def _attack_class_values(raw_values) -> np.ndarray:
    """Return SHAP values of the attack class as a 2D array (rows x features).

    Different SHAP versions return a list or a 3D array for classifiers,
    so this handles both.
    """
    if isinstance(raw_values, list):
        return np.asarray(raw_values[1])
    values = np.asarray(raw_values)
    if values.ndim == 3:
        return values[:, :, 1]
    return values


def _attack_base_value(explainer) -> float:
    """Return the average model output (attack probability) before any feature is known."""
    base = np.asarray(explainer.expected_value)
    if base.ndim > 0 and base.size > 1:
        return float(base.ravel()[1])
    return float(base.ravel()[0])


def compute_shap_values(model, X: pd.DataFrame, explainer=None) -> np.ndarray:
    """Compute SHAP values (attack class) for every row of X."""
    explainer = explainer or build_explainer(model)
    raw = explainer.shap_values(X, check_additivity=False)
    return _attack_class_values(raw)


def global_importance(shap_values: np.ndarray, feature_names: List[str]) -> pd.DataFrame:
    """Rank features by mean absolute SHAP value (overall importance)."""
    importance = pd.DataFrame(
        {
            "feature": feature_names,
            "mean_abs_shap": np.abs(shap_values).mean(axis=0),
        }
    )
    return importance.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)


def explain_single(model, X_row: pd.DataFrame, explainer=None, top_n: int = 10) -> pd.DataFrame:
    """Explain one prediction.

    Args:
        X_row: a PREPROCESSED DataFrame with exactly one row.
        top_n: how many of the most influential features to return.

    Returns:
        DataFrame with columns: feature, value, shap_value, effect.
    """
    if len(X_row) != 1:
        raise ValueError("explain_single needs exactly one row.")

    values = compute_shap_values(model, X_row, explainer)[0]
    result = pd.DataFrame(
        {
            "feature": X_row.columns,
            "value": X_row.iloc[0].values,
            "shap_value": values,
        }
    )
    result["effect"] = np.where(result["shap_value"] >= 0, "toward Attack", "toward Normal")
    result["abs_shap"] = result["shap_value"].abs()
    result = result.sort_values("abs_shap", ascending=False).drop(columns="abs_shap")
    return result.head(top_n).reset_index(drop=True)


def plot_global_importance(importance: pd.DataFrame, save_path: Path, top_n: int = 15) -> Path:
    """Save a bar chart of the most important features."""
    top = importance.head(top_n).iloc[::-1]  # reverse so the biggest is on top

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top["feature"], top["mean_abs_shap"], color="#1f77b4")
    ax.set_xlabel("Mean |SHAP value| (average impact on attack prediction)")
    ax.set_title("Global Feature Importance")
    fig.tight_layout()

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


def plot_single_explanation(explanation: pd.DataFrame, title: str, save_path: Path) -> Path:
    """Save a bar chart for one prediction (red = toward Attack, blue = toward Normal)."""
    data = explanation.iloc[::-1]
    colors = ["#d62728" if v >= 0 else "#1f77b4" for v in data["shap_value"]]
    labels = [f"{f} = {v:g}" for f, v in zip(data["feature"], data["value"])]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(labels, data["shap_value"], color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("SHAP value (red -> Attack, blue -> Normal)")
    ax.set_title(title)
    fig.tight_layout()

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


if __name__ == "__main__":
    # Run with: python -m src.explain
    from src import preprocessing
    from src.data_loader import load_train_test
    from src.train import load_model

    config.ensure_directories()

    _, test_raw = load_train_test()
    model = load_model()
    preprocessor = preprocessing.load_preprocessor()
    explainer = build_explainer(model)

    test_clean = preprocessing.drop_unused_columns(test_raw)
    X_test = preprocessor.transform(test_clean[config.FEATURE_COLUMNS])
    labels = test_raw[config.LABEL_COLUMN].astype(str).str.strip().str.lower().values

    # ---- Global explanation (500 random test rows to keep it fast) ----
    print("Computing global SHAP values (may take 1-2 minutes)...")
    sample = X_test.sample(500, random_state=config.RANDOM_STATE)
    shap_values = compute_shap_values(model, sample, explainer)
    importance = global_importance(shap_values, list(sample.columns))

    print("\nTop 10 most important features:")
    print(importance.head(10).to_string(index=False))

    importance.to_csv(config.REPORTS_DIR / "shap_global_importance.csv", index=False)
    plot_global_importance(importance, config.FIGURES_DIR / "shap_global_importance.png")

    # ---- Single explanations: one detected attack and one missed attack ----
    for attack_name in ("neptune", "guess_passwd"):
        positions = np.where(labels == attack_name)[0]
        if len(positions) == 0:
            continue
        row = X_test.iloc[[positions[0]]]
        probability = float(model.predict_proba(row)[0, 1])
        explanation = explain_single(model, row, explainer, top_n=10)

        print(f"\n--- {attack_name} (attack probability = {probability:.2f}) ---")
        print(explanation.to_string(index=False))

        plot_single_explanation(
            explanation,
            title=f"{attack_name}: attack probability {probability:.2f}",
            save_path=config.FIGURES_DIR / f"shap_single_{attack_name}.png",
        )

    print(f"\nFigures saved in: {config.FIGURES_DIR}")