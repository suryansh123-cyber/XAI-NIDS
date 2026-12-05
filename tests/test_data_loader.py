"""Tests for src/data_loader.py."""

import pandas as pd
import pytest

from src import data_loader


def _make_csv(tmp_path, name="sample.csv", columns=None):
    columns = columns or {"duration": [1, 2, 3], "bytes": [10, 20, 30], "label": ["normal", "attack", "normal"]}
    path = tmp_path / name
    pd.DataFrame(columns).to_csv(path, index=False)
    return path


def test_load_csv_returns_dataframe(tmp_path):
    path = _make_csv(tmp_path)
    df = data_loader.load_csv(path)
    assert isinstance(df, pd.DataFrame)
    assert df.shape == (3, 3)


def test_load_csv_strips_column_names(tmp_path):
    path = _make_csv(tmp_path, columns={" duration": [1], " label": ["normal"]})
    df = data_loader.load_csv(path)
    assert list(df.columns) == ["duration", "label"]


def test_load_csv_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        data_loader.load_csv(tmp_path / "does_not_exist.csv")


def test_validate_label_column_passes(tmp_path):
    df = data_loader.load_csv(_make_csv(tmp_path))
    data_loader.validate_label_column(df, "label")  # should not raise


def test_validate_label_column_missing_raises(tmp_path):
    df = data_loader.load_csv(_make_csv(tmp_path))
    with pytest.raises(ValueError):
        data_loader.validate_label_column(df, "not_a_column")