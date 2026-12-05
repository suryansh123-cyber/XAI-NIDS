"""Preprocessing for the NSL-KDD dataset.

Steps:
1. Drop the 'difficulty' column.
2. Convert the label to binary (0 = normal, 1 = attack).
3. One-hot encode categorical columns (fit on train only).
"""

from pathlib import Path
from typing import Tuple, Union

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

from src import config

PathLike = Union[str, Path]

NUMERIC_COLUMNS = [
    col for col in config.FEATURE_COLUMNS if col not in config.CATEGORICAL_COLUMNS
]


def drop_unused_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Remove the NSL-KDD 'difficulty' column if present."""
    return df.drop(columns=[config.DIFFICULTY_COLUMN], errors="ignore")


def make_binary_target(labels: pd.Series) -> pd.Series:
    """Convert attack names to 0 (normal) / 1 (attack)."""
    cleaned = labels.astype(str).str.strip().str.lower()
    return (cleaned != config.NORMAL_LABEL).astype(int)


def build_preprocessor() -> ColumnTransformer:
    """Create the (unfitted) transformer: one-hot for categoricals, numerics kept as is."""
    transformer = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                config.CATEGORICAL_COLUMNS,
            ),
            ("numeric", "passthrough", NUMERIC_COLUMNS),
        ],
        verbose_feature_names_out=False,
    )
    transformer.set_output(transform="pandas")
    return transformer


def _split_xy(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Split a raw DataFrame into features X and binary target y."""
    if config.LABEL_COLUMN not in df.columns:
        raise ValueError(f"Label column '{config.LABEL_COLUMN}' not found.")
    df = drop_unused_columns(df)
    y = make_binary_target(df[config.LABEL_COLUMN])
    X = df[config.FEATURE_COLUMNS]
    return X, y


def preprocess_train_test(
    train_df: pd.DataFrame, test_df: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, ColumnTransformer]:
    """Preprocess raw train and test data.

    The transformer is fitted on TRAIN only, then applied to both.

    Returns:
        X_train, y_train, X_test, y_test, fitted_preprocessor
    """
    X_train_raw, y_train = _split_xy(train_df)
    X_test_raw, y_test = _split_xy(test_df)

    preprocessor = build_preprocessor()
    X_train = preprocessor.fit_transform(X_train_raw)
    X_test = preprocessor.transform(X_test_raw)

    return X_train, y_train, X_test, y_test, preprocessor


def save_preprocessor(preprocessor: ColumnTransformer, path: PathLike = None) -> Path:
    """Save the fitted preprocessor to disk with joblib."""
    path = Path(path) if path else config.MODELS_DIR / "preprocessor.joblib"
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, path)
    return path


def load_preprocessor(path: PathLike = None) -> ColumnTransformer:
    """Load a previously saved preprocessor."""
    path = Path(path) if path else config.MODELS_DIR / "preprocessor.joblib"
    if not path.exists():
        raise FileNotFoundError(f"Preprocessor not found: {path}. Run training first.")
    return joblib.load(path)


if __name__ == "__main__":
    # Quick manual check: python -m src.preprocessing
    from src.data_loader import load_train_test

    train_raw, test_raw = load_train_test()
    X_tr, y_tr, X_te, y_te, prep = preprocess_train_test(train_raw, test_raw)

    print(f"X_train: {X_tr.shape}, X_test: {X_te.shape}")
    print(f"Same columns in train and test: {list(X_tr.columns) == list(X_te.columns)}")
    print(f"Missing values (train): {int(X_tr.isna().sum().sum())}")
    print(f"Attack ratio train: {y_tr.mean():.3f}, test: {y_te.mean():.3f}")

    saved_to = save_preprocessor(prep)
    print(f"Preprocessor saved to: {saved_to}")