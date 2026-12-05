"""Tests for src/preprocessing.py (uses tiny fake data, not the real dataset)."""

import pandas as pd
import pytest

from src import config, preprocessing


def _make_df(rows):
    """Build a small raw DataFrame. rows = list of (protocol, service, flag, label)."""
    data = {col: [0] * len(rows) for col in config.COLUMN_NAMES}
    data["protocol_type"] = [r[0] for r in rows]
    data["service"] = [r[1] for r in rows]
    data["flag"] = [r[2] for r in rows]
    data[config.LABEL_COLUMN] = [r[3] for r in rows]
    return pd.DataFrame(data)


@pytest.fixture
def train_df():
    return _make_df(
        [
            ("tcp", "http", "SF", "normal"),
            ("udp", "dns", "SF", "normal"),
            ("tcp", "private", "S0", "neptune"),
            ("icmp", "eco_i", "SF", "smurf"),
        ]
    )


def test_drop_unused_columns_removes_difficulty(train_df):
    result = preprocessing.drop_unused_columns(train_df)
    assert config.DIFFICULTY_COLUMN not in result.columns


def test_make_binary_target():
    labels = pd.Series(["normal", "neptune", "smurf", "normal"])
    y = preprocessing.make_binary_target(labels)
    assert list(y) == [0, 1, 1, 0]


def test_preprocess_has_no_categorical_columns(train_df):
    X_train, y_train, X_test, y_test, _ = preprocessing.preprocess_train_test(train_df, train_df)
    for col in config.CATEGORICAL_COLUMNS:
        assert col not in X_train.columns
    assert X_train.isna().sum().sum() == 0
    assert len(X_train) == len(y_train)


def test_unseen_category_in_test_does_not_crash(train_df):
    test_df = _make_df([("tcp", "brand_new_service", "SF", "normal")])
    X_train, _, X_test, _, _ = preprocessing.preprocess_train_test(train_df, test_df)
    assert list(X_train.columns) == list(X_test.columns)


def test_missing_label_column_raises(train_df):
    bad = train_df.drop(columns=[config.LABEL_COLUMN])
    with pytest.raises(ValueError):
        preprocessing.preprocess_train_test(bad, bad)