"""Checks for data preparation and the profit-based threshold logic (run with: pytest)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from data import FEATURES, load_raw, prepare  # noqa: E402
from train import campaign_profit, best_threshold  # noqa: E402


def test_prepare_handles_blank_total_charges():
    df = prepare(load_raw())
    assert df["TotalCharges"].isna().sum() == 0
    assert set(df["Churn"].unique()) == {0, 1}
    assert set(FEATURES).issubset(df.columns)


def test_profit_contacting_nobody_is_zero():
    y = np.array([1, 0, 1])
    assert campaign_profit(y, np.array([0.1, 0.2, 0.3]), np.array([50, 50, 50]), 0.9) == 0


def test_profit_prefers_targeting_churners():
    y = np.array([1, 1, 0, 0])
    proba = np.array([0.9, 0.8, 0.2, 0.1])          # a perfect ranking
    mc = np.array([100.0, 100.0, 100.0, 100.0])
    t, _, _ = best_threshold(y, proba, mc)
    assert 0.2 < t <= 0.8                           # contact exactly the two churners
