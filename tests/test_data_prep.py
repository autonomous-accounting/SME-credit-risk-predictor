import numpy as np
import pandas as pd
import pytest

from src.data_prep import (
    PRIMARY_TARGET, SECONDARY_TARGET, STRATIFY_COL, add_engineered_features, add_targets,
    grouped_stratified_split, merge_datasets,
)


@pytest.fixture
def loans():
    """600 loans from 200 customers (3 loans each), ~13% past 30 days and ~5% past 90."""
    rng = np.random.default_rng(0)
    n = 600
    dpd = rng.choice([0, 15, 30, 31, 60, 89, 90, 120], size=n, p=[0.70, 0.10, 0.07, 0.03, 0.03, 0.02, 0.03, 0.02])
    return add_targets(pd.DataFrame({
        "customer_id": np.repeat([f"C{i:03d}" for i in range(200)], 3),
        "days_past_due_current": dpd,
    }))


def test_split_puts_every_customer_in_exactly_one_partition(loans):
    split = grouped_stratified_split(loans)
    partitions_per_customer = loans.assign(split=split).groupby("customer_id")["split"].nunique()
    assert (partitions_per_customer == 1).all()


def test_split_is_roughly_70_15_15(loans):
    shares = grouped_stratified_split(loans).value_counts(normalize=True)
    assert shares["Training"] == pytest.approx(0.70, abs=0.05)
    assert shares["Validation"] == pytest.approx(0.15, abs=0.05)
    assert shares["Test"] == pytest.approx(0.15, abs=0.05)


def test_split_keeps_both_target_rates_similar_across_partitions(loans):
    rates = loans.assign(split=grouped_stratified_split(loans)).groupby("split")[[PRIMARY_TARGET, SECONDARY_TARGET]].mean()
    for target in (PRIMARY_TARGET, SECONDARY_TARGET):
        assert rates[target].max() - rates[target].min() < 0.05


def test_target_boundaries():
    # 90+ DPD = default (>= 90); 30+ DPD = Stage 2 (> 30), as in the shipped default_status
    out = add_targets(pd.DataFrame({"days_past_due_current": [0, 30, 31, 89, 90, 150],
                                    "default_status": [0, 0, 1, 1, 1, 1]}))
    assert out[PRIMARY_TARGET].tolist() == [0, 0, 0, 0, 1, 1]
    assert out[SECONDARY_TARGET].tolist() == [0, 0, 1, 1, 1, 1]
    assert out[STRATIFY_COL].tolist() == [0, 0, 1, 1, 2, 2]


def test_targets_reject_a_shipped_label_that_disagrees():
    with pytest.raises(ValueError, match="default_status"):
        add_targets(pd.DataFrame({"days_past_due_current": [45], "default_status": [0]}))


def test_split_is_reproducible(loans):
    assert grouped_stratified_split(loans, seed=42).equals(grouped_stratified_split(loans, seed=42))


def _external(periods=("2024-01",)):
    return pd.DataFrame({
        "period": list(periods), "province": "Western", "sector_category": "Trade", "sme_sector": "Retail",
        "lending_rate_pct": 15.0, "inflation_rate_pct": 6.0,
    })


def test_merge_matches_every_loan_and_renames_period():
    customer = pd.DataFrame({"loan_id": ["L1", "L2"], "observation_period": "2024-01",
                             "province": "Western", "sector_category": "Trade", "sme_sector": "Retail"})
    merged = merge_datasets(customer, _external())
    assert len(merged) == 2 and "lending_rate_pct" in merged


def test_merge_rejects_duplicate_external_keys():
    customer = pd.DataFrame({"loan_id": ["L1"], "observation_period": "2024-01",
                             "province": "Western", "sector_category": "Trade", "sme_sector": "Retail"})
    with pytest.raises(ValueError, match="duplicate"):
        merge_datasets(customer, _external(periods=("2024-01", "2024-01")))


def test_merge_rejects_unmatched_loans():
    customer = pd.DataFrame({"loan_id": ["L1"], "observation_period": "2099-01",
                             "province": "Western", "sector_category": "Trade", "sme_sector": "Retail"})
    with pytest.raises(ValueError, match="failed to match"):
        merge_datasets(customer, _external())


def test_engineered_features():
    periods = [f"2024-{m:02d}" for m in range(1, 6)]
    external = pd.DataFrame({"period": periods, "lending_rate_pct": [10.0, 11, 12, 13, 14],
                             "inflation_rate_pct": [5.0, 5, 5, 5, 6]})
    row = {f"repayment_score_m{m:02d}": 80 for m in range(1, 13)}
    row.update({
        "observation_period": "2024-05", "annual_revenue_lkr_mn": 12.0, "monthly_installment_lkr": 100_000,
        "outstanding_balance_lkr_mn": 3.0, "loan_amount_lkr_mn": 6.0, "collateral_type": None,
        "repayment_score_last_3m": 70.0, "repayment_score_12m": 80.0, "interest_rate_pct": 16.0,
        "lending_rate_pct": 14.0, "natural_disaster_event": None,
    })
    row["repayment_score_m03"] = 20
    out = add_engineered_features(pd.DataFrame([row]), external).iloc[0]

    assert out["installment_to_revenue"] == pytest.approx(0.1)   # 100k / (12m / 12)
    assert out["outstanding_to_loan"] == pytest.approx(0.5)
    assert out["is_unsecured"] == 1
    assert out["repayment_min_12m"] == 20
    assert out["repayment_trend_3m"] == pytest.approx(-10.0)
    assert out["rate_spread_pct"] == pytest.approx(2.0)
    assert out["lending_rate_lag3"] == pytest.approx(11.0)       # value from 2024-02, three months earlier
    assert out["lending_rate_chg_3m"] == pytest.approx(3.0)
    assert out["has_disaster_event"] == 0
