import numpy as np
import pytest
from sklearn.metrics import recall_score, roc_auc_score

from src.evaluate import (
    RISK_TIER_LABELS, assign_risk_tiers, delong_test, gini, ks_statistic, threshold_for_recall, tier_table,
)

LOW, WATCH, HIGH, CRITICAL = RISK_TIER_LABELS


def test_every_pd_including_0_and_1_gets_a_tier():
    # Regression test: PD = 0.0 used to fall outside every bin and be dropped silently.
    tiers = assign_risk_tiers([0.0, 0.049, 0.05, 0.149, 0.15, 0.349, 0.35, 1.0])
    assert list(tiers) == [LOW, LOW, WATCH, WATCH, HIGH, HIGH, CRITICAL, CRITICAL]


def test_tier_table_accounts_for_every_borrower():
    y = np.array([0, 0, 1, 1, 0, 1])
    p = np.array([0.0, 0.02, 0.10, 0.20, 0.40, 1.0])
    table = tier_table(y, p)
    assert table["borrowers"].sum() == len(y)
    assert table["defaults"].sum() == y.sum()


@pytest.mark.parametrize("decimals", [2, 5])
def test_threshold_meets_recall_target_exactly_as_returned(decimals):
    # Regression test: the old threshold was read off the test PR curve (0.08547) and hard-coded
    # rounded up (0.0855), which skipped a probability step and missed the recall target.
    # decimals=2 -> coarse, heavily tied scores; decimals=5 -> finer than any 4-dp rounding.
    rng = np.random.default_rng(1)
    p = np.round(rng.random(500), decimals)
    y = (rng.random(500) < p).astype(int)
    for target in (0.5, 0.75, 0.9):
        t = threshold_for_recall(y, p, target)
        assert recall_score(y, (p >= t).astype(int)) >= target
        higher = p[p > t]
        if len(higher):  # it is the largest such threshold
            assert recall_score(y, (p >= higher.min()).astype(int)) < target


def test_ks_and_gini_on_perfect_and_random_scores():
    y = np.array([0] * 50 + [1] * 50)
    perfect = np.linspace(0, 1, 100)
    assert ks_statistic(y, perfect) == pytest.approx(1.0)
    assert gini(y, perfect) == pytest.approx(1.0)
    assert gini(y, np.full(100, 0.5)) == pytest.approx(0.0)


def test_delong_matches_sklearn_auc_and_is_null_for_identical_models():
    rng = np.random.default_rng(2)
    y = (rng.random(400) < 0.2).astype(int)
    p1 = y * 0.3 + rng.random(400)
    p2 = y * 0.1 + rng.random(400)
    res = delong_test(y, p1, p2)
    assert res["auc_1"] == pytest.approx(roc_auc_score(y, p1))
    assert res["auc_2"] == pytest.approx(roc_auc_score(y, p2))
    assert delong_test(y, p1, p1)["p_value"] == pytest.approx(1.0)


def test_delong_detects_a_clearly_better_model():
    rng = np.random.default_rng(3)
    y = (rng.random(1000) < 0.2).astype(int)
    strong = y * 2.0 + rng.random(1000)
    weak = y * 0.1 + rng.random(1000)
    assert delong_test(y, strong, weak)["p_value"] < 0.001
