"""Tests for src/predict.py (tiny fake data, tiny model)."""

import pandas as pd
import pytest

from src import config, predict, preprocessing, train


def _make_df(rows):
    data = {col: [0] * len(rows) for col in config.COLUMN_NAMES}
    data["protocol_type"] = [r[0] for r in rows]
    data["service"] = [r[1] for r in rows]
    data["flag"] = [r[2] for r in rows]
    data[config.LABEL_COLUMN] = [r[3] for r in rows]
    return pd.DataFrame(data)


@pytest.fixture
def setup():
    df = _make_df(
        [
            ("tcp", "http", "SF", "normal"),
            ("udp", "dns", "SF", "normal"),
            ("tcp", "private", "S0", "neptune"),
            ("icmp", "eco_i", "SF", "smurf"),
        ]
    )
    X_train, y_train, _, _, prep = preprocessing.preprocess_train_test(df, df)
    model = train.train_model(X_train, y_train)
    return df, model, prep


def test_predict_dataframe_output_format(setup):
    df, model, prep = setup
    result = predict.predict_dataframe(df, model=model, preprocessor=prep)
    assert len(result) == len(df)
    assert list(result.columns) == ["prediction", "label", "attack_probability"]
    assert set(result["prediction"]).issubset({0, 1})
    assert result["attack_probability"].between(0, 1).all()


def test_threshold_zero_flags_everything_as_attack(setup):
    df, model, prep = setup
    result = predict.predict_dataframe(df, model=model, preprocessor=prep, threshold=0.0)
    assert (result["prediction"] == 1).all()


def test_predict_one_returns_dict(setup):
    df, model, prep = setup
    record = df.iloc[0].to_dict()
    result = predict.predict_one(record, model=model, preprocessor=prep)
    assert result["label"] in ("Normal", "Attack")


def test_missing_columns_raises(setup):
    df, model, prep = setup
    with pytest.raises(ValueError):
        predict.predict_dataframe(df.drop(columns=["duration"]), model=model, preprocessor=prep)