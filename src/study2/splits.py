"""Study 2 splits.

Time splits mimic deployment: a model put into use on 1 January of year Y can only learn from snapshots
whose 12-month outcome was complete by then, so training observations end in December of Y-2. The last
complete year (Y-2) is held out for calibration and threshold choice, and training uses years up to Y-3.

    test year Y   validation Y-2   training <= Y-3      (no observation within 12 months of deployment)

The crisis stress test freezes the model on 1 January 2022 (train 2016-2019, validate 2020) and applies it
unchanged to 2022-2024. The random split groups by customer, as in Study 1, for an in-distribution check.
"""
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

SEED = 42


def deployment_split(df, test_years, year_col="year"):
    """Masks (train, validation, test) for a model deployed on 1 January of min(test_years)."""
    y0 = min(test_years)
    train = (df[year_col] <= y0 - 3).to_numpy()
    val = (df[year_col] == y0 - 2).to_numpy()
    test = df[year_col].isin(test_years).to_numpy()
    return train, val, test


def crisis_split(df, year_col="year"):
    return deployment_split(df, [2022, 2023, 2024], year_col)


def rolling_backtest(df, years=range(2019, 2025), year_col="year"):
    """One deployment split per test year: retrain each January on all complete history."""
    return {y: deployment_split(df, [y], year_col) for y in years}


def random_grouped_split(df, target, group_col="customer_id", seed=SEED):
    """70/15/15 split by customer, stratified on year x outcome."""
    strata = df["year"].astype(str) + "_" + df[target].astype(str)
    outer = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=seed)
    fold = np.empty(len(df), dtype=int)
    for k, (_, idx) in enumerate(outer.split(df, strata, df[group_col])):
        fold[idx] = k
    test = fold < 3
    val = (fold >= 3) & (fold < 6)
    return ~(test | val), val, test


def assert_no_label_overlap(df, train, test, period_col="period_ordinal", horizon=12):
    """Every training outcome window must end before the first test observation."""
    if train.any() and test.any():
        assert df.loc[train, period_col].max() + horizon <= df.loc[test, period_col].min(), "label windows overlap"
