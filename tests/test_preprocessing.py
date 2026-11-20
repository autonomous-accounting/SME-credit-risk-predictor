import numpy as np
import pandas as pd
import pytest

from src.data_prep import NO_DISASTER_LABEL, UNSECURED_LTV_SENTINEL
from src.preprocessing import (
    ONE_HOT_COLS, ORDINAL_COLS, TARGET_ENCODED_COLS, apply_domain_imputation, fit_transform_tracks,
)


def make_frame(n, seed):
    rng = np.random.default_rng(seed)
    unsecured = rng.random(n) < 0.1
    df = pd.DataFrame({
        "dscr": rng.normal(1.5, 0.5, n),
        "loan_to_value_ratio": np.where(unsecured, np.nan, rng.uniform(0.4, 1.8, n)),
        "collateral_type": np.where(unsecured, None, rng.choice(["Property", "Vehicle"], n)),
        "loan_type": rng.choice(["Term Loan", "Overdraft", "Working Capital"], n),
        "province": rng.choice(["Western", "Central"], n),
        "district": rng.choice(["Colombo", "Kandy", "Galle"], n),
        "sme_sector": rng.choice(["Tea", "Gems"], n),
        "sector_category": rng.choice(["Agri", "Export"], n),
        "natural_disaster_event": rng.choice([None, "Flood"], n),
    })
    for col in ORDINAL_COLS:
        df[col] = rng.choice(["Low", "Medium", "High"], n)
    y = pd.Series((rng.random(n) < 0.2).astype(int))
    return df, y


def test_domain_imputation_fills_unsecured_loans_and_does_not_mutate_input():
    X, _ = make_frame(100, 0)
    before = X.copy()
    out = apply_domain_imputation(X)
    unsecured = before["collateral_type"].isna()
    assert (out.loc[unsecured, "collateral_type"] == "Unsecured").all()
    assert (out.loc[unsecured, "loan_to_value_ratio"] == UNSECURED_LTV_SENTINEL).all()
    assert UNSECURED_LTV_SENTINEL > before["loan_to_value_ratio"].max()   # riskier than any secured loan
    assert set(out["natural_disaster_event"]) == {"Flood", NO_DISASTER_LABEL}
    pd.testing.assert_frame_equal(X, before)


def test_domain_imputation_rejects_ltv_missing_without_collateral_missing():
    X, _ = make_frame(50, 1)
    X.loc[X["collateral_type"].notna().idxmax(), "loan_to_value_ratio"] = np.nan
    with pytest.raises(AssertionError):
        apply_domain_imputation(X)


@pytest.fixture(scope="module")
def tracks():
    (Xtr, ytr), (Xv, _), (Xte, _) = make_frame(300, 2), make_frame(80, 3), make_frame(80, 4)
    return fit_transform_tracks(Xtr, ytr, Xv, Xte)


def test_encoded_track_is_fully_numeric_and_complete(tracks):
    for frame in tracks["encoded"]:
        assert not frame.isna().any().any()
        assert all(pd.api.types.is_numeric_dtype(frame[c]) for c in frame.columns)


def test_encoded_track_drops_first_one_hot_level(tracks):
    train = tracks["encoded"][0]
    loan_type_dummies = [c for c in train.columns if c.startswith("ohe__loan_type_")]
    assert len(loan_type_dummies) == 2   # 3 levels -> 2 dummies


def test_native_track_passes_categoricals_through_as_text(tracks):
    train = tracks["native"][0]
    for col in ONE_HOT_COLS + TARGET_ENCODED_COLS:
        assert train[f"cat__{col}"].dtype == object


def test_all_splits_share_the_same_columns(tracks):
    for name in ("encoded", "native"):
        train, val, test = tracks[name]
        assert list(train.columns) == list(val.columns) == list(test.columns)
