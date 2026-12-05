"""Tests for src/history.py (uses temporary files, never your real history)."""

import pandas as pd

from src import history


def _results(n=2):
    return pd.DataFrame(
        {
            "prediction": [1, 0][:n],
            "label": ["Attack", "Normal"][:n],
            "attack_probability": [0.9, 0.1][:n],
        },
        index=[10, 11][:n],
    )


def _metrics(acc):
    return {"accuracy": acc, "precision": 0.9, "recall": 0.5, "f1_score": 0.6, "roc_auc": 0.8}


def test_load_history_missing_file_returns_empty_table(tmp_path):
    df = history.load_history(tmp_path / "none.csv")
    assert df.empty
    assert "attack_probability" in df.columns


def test_append_predictions_writes_rows_and_metadata(tmp_path):
    path = tmp_path / "h.csv"
    history.append_predictions(_results(), source="unit_test", path=path)
    df = history.load_history(path)
    assert len(df) == 2
    assert set(df["source"]) == {"unit_test"}
    assert list(df["record_id"]) == [10, 11]


def test_append_twice_keeps_one_header(tmp_path):
    path = tmp_path / "h.csv"
    history.append_predictions(_results(), path=path)
    history.append_predictions(_results(), path=path)
    assert len(history.load_history(path)) == 4


def test_clear_history(tmp_path):
    path = tmp_path / "h.csv"
    history.append_predictions(_results(), path=path)
    assert history.clear_history(path) is True
    assert history.clear_history(path) is False
    assert history.load_history(path).empty


def test_log_run_and_load_run_history(tmp_path):
    path = tmp_path / "runs.csv"
    assert history.load_run_history(path).empty
    history.log_run("model_a", _metrics(0.99), _metrics(0.58), notes="first", path=path)
    history.log_run("model_b", _metrics(0.98), _metrics(0.60), notes="second", path=path)
    runs = history.load_run_history(path)
    assert list(runs["model"]) == ["model_a", "model_b"]
    assert runs["test_accuracy"].iloc[0] == 0.58