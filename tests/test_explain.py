"""Tests for src/explain.py (tiny fake data, tiny model)."""

import pandas as pd
import pytest

from src import config, explain, preprocessing, train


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
    X_train, y_train, _, _, _ = preprocessing.preprocess_train_test(df, df)
    model = train.train_model(X_train, y_train)
    return model, X_train


def test_shap_values_shape(setup):
    model, X = setup
    values = explain.compute_shap_values(model, X)
    assert values.shape == X.shape


def test_global_importance_is_sorted(setup):
    model, X = setup
    values = explain.compute_shap_values(model, X)
    importance = explain.global_importance(values, list(X.columns))
    assert list(importance.columns) == ["feature", "mean_abs_shap"]
    assert len(importance) == X.shape[1]
    assert importance["mean_abs_shap"].is_monotonic_decreasing


def test_explain_single_returns_top_n(setup):
    model, X = setup
    result = explain.explain_single(model, X.iloc[[0]], top_n=5)
    assert len(result) == 5
    assert list(result.columns) == ["feature", "value", "shap_value", "effect"]
    assert set(result["effect"]).issubset({"toward Attack", "toward Normal"})


def test_explain_single_needs_one_row(setup):
    model, X = setup
    with pytest.raises(ValueError):
        explain.explain_single(model, X.iloc[:2])