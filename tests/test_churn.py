"""Checks for data preparation and the profit-based threshold logic (run with: pytest)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from data import FEATURES, load_raw, prepare  # noqa: E402
from train import best_threshold, campaign_profit  # noqa: E402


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
    proba = np.array([0.9, 0.8, 0.2, 0.1])  # a perfect ranking
    mc = np.array([100.0, 100.0, 100.0, 100.0])
    t, _, _ = best_threshold(y, proba, mc)
    assert 0.2 < t <= 0.8  # contact exactly the two churners


def test_features_exclude_target_and_id():
    assert "Churn" not in FEATURES
    assert "customerID" not in FEATURES


def test_profit_matches_hand_calculation():
    from train import OFFER_COST, SUCCESS_RATE, VALUE_MONTHS

    y = np.array([1, 0])
    proba = np.array([0.9, 0.9])  # both contacted
    mc = np.array([80.0, 80.0])
    expected = (SUCCESS_RATE * VALUE_MONTHS * 80.0 - OFFER_COST) + (0 - OFFER_COST)
    assert np.isclose(campaign_profit(y, proba, mc, 0.5), expected)


def test_pipeline_handles_unseen_category():
    from train import preprocessor

    df = prepare(load_raw()).head(200)
    prep = preprocessor(scale=True).fit(df[FEATURES])
    new = df[FEATURES].head(1).copy()
    new["PaymentMethod"] = "Crypto wallet"  # never seen in training
    assert prep.transform(new).shape[0] == 1
