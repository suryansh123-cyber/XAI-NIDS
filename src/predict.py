"""Predict whether network traffic records are normal or attack."""

import pandas as pd

from src import config, preprocessing
from src.train import load_model


def predict_dataframe(
    df: pd.DataFrame,
    model=None,
    preprocessor=None,
    threshold: float = 0.5,
) -> pd.DataFrame:
    """Predict for raw (un-preprocessed) records.

    Args:
        df: raw records containing all columns in config.FEATURE_COLUMNS.
        model: trained model (loaded from disk if None).
        preprocessor: fitted preprocessor (loaded from disk if None).
        threshold: attack probability at or above this is called "Attack".
            Lower it (e.g. 0.3) to catch more attacks at the cost of more false alarms.

    Returns:
        DataFrame with columns: prediction (0/1), label, attack_probability.
    """
    missing = [c for c in config.FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    if model is None:
        model = load_model()
    if preprocessor is None:
        preprocessor = preprocessing.load_preprocessor()

    X = preprocessor.transform(df[config.FEATURE_COLUMNS])
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= threshold).astype(int)

    return pd.DataFrame(
        {
            "prediction": pred,
            "label": ["Attack" if p == 1 else "Normal" for p in pred],
            "attack_probability": proba.round(4),
        },
        index=df.index,
    )


def predict_one(record: dict, **kwargs) -> dict:
    """Predict for a single record given as a dictionary of feature values."""
    result = predict_dataframe(pd.DataFrame([record]), **kwargs)
    return result.iloc[0].to_dict()


if __name__ == "__main__":
    # Run with: python -m src.predict
    from src.data_loader import load_train_test

    _, test_raw = load_train_test()
    sample = test_raw.sample(10, random_state=config.RANDOM_STATE)

    result = predict_dataframe(sample)
    result["actual"] = sample[config.LABEL_COLUMN].values
    print(result.to_string())