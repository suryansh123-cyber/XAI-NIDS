"""Tests for the pure helper functions in src/experiments.py (no real data needed)."""

import numpy as np
import pandas as pd

from src import experiments


def test_make_groups_keeps_attack_types_together():
    labels = pd.Series(["normal", "neptune", "smurf", "neptune", "normal"])
    groups = experiments.make_groups(labels)
    assert groups[1] == groups[3] == "neptune"
    assert groups[2] == "smurf"
    assert groups[0].startswith("normal_") and groups[4].startswith("normal_")


def test_metrics_at_threshold_counts():
    y = [1, 1, 0, 0]
    proba = [0.9, 0.35, 0.4, 0.1]
    m = experiments.metrics_at_threshold(y, proba, 0.5)
    assert (m["true_positive"], m["false_negative"], m["false_positive"], m["true_negative"]) == (1, 1, 0, 2)
    m_low = experiments.metrics_at_threshold(y, proba, 0.3)
    assert (m_low["true_positive"], m_low["false_positive"]) == (2, 1)
    assert m_low["recall"] == 1.0
    assert abs(m_low["false_positive_rate"] - 0.5) < 1e-9


def test_lower_threshold_never_reduces_recall():
    y = np.array([1, 0, 1, 0, 1])
    proba = np.array([0.8, 0.2, 0.45, 0.35, 0.1])
    recalls = [experiments.metrics_at_threshold(y, proba, t)["recall"] for t in (0.5, 0.4, 0.3)]
    assert recalls == sorted(recalls)


def test_select_best_respects_fpr_cap():
    grid = pd.DataFrame(
        {
            "model": ["a", "b", "c"],
            "threshold": [0.5, 0.4, 0.3],
            "recall": [0.50, 0.70, 0.90],
            "precision": [0.9, 0.9, 0.8],
            "false_positive_rate": [0.02, 0.08, 0.25],
        }
    )
    best, cap_met = experiments.select_best(grid, max_fpr=0.10)
    assert cap_met is True
    assert best["model"] == "b"


def test_select_best_falls_back_when_cap_cannot_be_met():
    grid = pd.DataFrame(
        {
            "model": ["a", "b"],
            "threshold": [0.5, 0.3],
            "recall": [0.6, 0.9],
            "precision": [0.9, 0.8],
            "false_positive_rate": [0.20, 0.40],
        }
    )
    best, cap_met = experiments.select_best(grid, max_fpr=0.10)
    assert cap_met is False
    assert best["model"] == "a"


def test_detection_by_attack_ignores_normal_rows():
    labels = pd.Series(["normal", "neptune", "neptune", "smurf"])
    proba = [0.9, 0.8, 0.2, 0.7]
    table = experiments.detection_by_attack(labels, proba, 0.5)
    assert "normal" not in table.index
    assert table.loc["neptune", "samples"] == 2
    assert table.loc["neptune", "detected_ratio"] == 0.5
    assert table.loc["smurf", "detected_ratio"] == 1.0