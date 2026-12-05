"""Tests for the pure helpers in src/evaluate_plus.py (no real data needed)."""

import numpy as np
import pandas as pd

from src import evaluate_plus


def test_attack_status_boundaries():
    assert evaluate_plus.attack_status(0) == "unseen"
    assert evaluate_plus.attack_status(1) == "rare"
    assert evaluate_plus.attack_status(99) == "rare"
    assert evaluate_plus.attack_status(100) == "seen"


def test_difficulty_slices():
    masks = evaluate_plus.difficulty_slices(pd.Series([3, 20, 21, 21]))
    assert masks["full"].sum() == 4
    assert list(masks["hard"]) == [True, True, False, False]
    assert list(masks["easy"]) == [False, False, True, True]


def test_build_attack_table_and_status_summary():
    labels = pd.Series(["normal", "neptune", "neptune", "mscan", "mscan"])
    proba = np.array([0.1, 0.9, 0.8, 0.2, 0.6])
    train_counts = pd.Series({"neptune": 500, "normal": 1000})

    table = evaluate_plus.build_attack_table(labels, {"m": (proba, 0.5)}, train_counts)
    assert table.loc["neptune", "status"] == "seen"
    assert table.loc["mscan", "status"] == "unseen"
    assert table.loc["neptune", "detected_m"] == 1.0
    assert table.loc["mscan", "detected_m"] == 0.5

    summary = evaluate_plus.status_summary(table, "detected_m")
    unseen = summary[summary["status"] == "unseen"].iloc[0]
    assert unseen["samples"] == 2 and unseen["detected_ratio"] == 0.5