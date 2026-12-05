"""Train the Random Forest model for XAI-NIDS."""

from pathlib import Path
from typing import Union

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from src import config

PathLike = Union[str, Path]

DEFAULT_MODEL_PATH = config.MODELS_DIR / "random_forest.joblib"


def train_model(X_train: pd.DataFrame, y_train: pd.Series) -> RandomForestClassifier:
    """Fit a Random Forest on the preprocessed training data."""
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=config.RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model


def save_model(model: RandomForestClassifier, path: PathLike = DEFAULT_MODEL_PATH) -> Path:
    """Save the trained model to disk with joblib."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return path


def load_model(path: PathLike = DEFAULT_MODEL_PATH) -> RandomForestClassifier:
    """Load a previously saved model."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model not found: {path}. Run: python -m src.train")
    return joblib.load(path)


if __name__ == "__main__":
    # Run with: python -m src.train
    from src import evaluate, history, preprocessing
    from src.data_loader import load_train_test

    config.ensure_directories()

    print("Loading data...")
    train_raw, test_raw = load_train_test()

    print("Preprocessing...")
    X_train, y_train, X_test, y_test, preprocessor = preprocessing.preprocess_train_test(
        train_raw, test_raw
    )
    preprocessing.save_preprocessor(preprocessor)

    print("Training Random Forest (1-2 minutes may be needed)...")
    model = train_model(X_train, y_train)
    model_path = save_model(model)
    print(f"Model saved to: {model_path}")

    print("\nEvaluating on train and test sets...")
    train_metrics = evaluate.evaluate_and_save(model, X_train, y_train, split_name="train")
    test_metrics = evaluate.evaluate_and_save(model, X_test, y_test, split_name="test")

    history.log_run(
        model_name="RandomForest(n_estimators=100)",
        train_metrics=train_metrics,
        test_metrics=test_metrics,
        notes="baseline run",
    )
    print("Run saved to training history.")