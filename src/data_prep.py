"""Data loading, merging, feature engineering and splitting.

Everything here is row-wise or uses no label information, so it is safe to run
before the train/validation/test split. The split itself is grouped by
customer so that no borrower appears in more than one partition.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

MERGE_KEYS = ["observation_period", "province", "sector_category", "sme_sector"]

# Value used for loan_to_value_ratio when a loan has no collateral.
# Observed LTV ranges 0.36-1.82, so 2.0 sits beyond the riskiest secured loan
# instead of at the "safest" end (which is where a fill of 0 put it).
UNSECURED_LTV_SENTINEL = 2.0
NO_DISASTER_LABEL = "No Event"  # "None" is parsed as NaN by pandas.read_csv

# Targets, both derived from days_past_due_current at the snapshot date.
#   default_90dpd (PRIMARY): 90 or more days past due. The Sri Lankan non-performing
#       classification, and the point by which SLFRS 9 / IFRS 9 (B5.5.37) presumes default.
#   default_30dpd (SECONDARY): more than 30 days past due. The SLFRS 9 / IFRS 9 (5.5.11)
#       Stage 2 backstop, an early-warning definition. Identical to the shipped `default_status`.
PRIMARY_TARGET = "default_90dpd"
SECONDARY_TARGET = "default_30dpd"
TARGET_COLS = [PRIMARY_TARGET, SECONDARY_TARGET]
DEFAULT_DPD = 90
STAGE2_DPD = 30
# 0 = up to 30 DPD, 1 = 31-89 DPD, 2 = 90+ DPD. Used only to stratify the split so that
# both targets keep similar rates in every partition. Never a feature.
STRATIFY_COL = "dpd_severity"


def load_raw(data_dir):
    data_dir = Path(data_dir)
    customer = pd.read_csv(data_dir / "raw" / "Customer_Loan_Dataset_10000.csv", low_memory=False)
    external = pd.read_csv(data_dir / "raw" / "External_Risk_Environment_Dataset.csv", low_memory=False)
    return customer, external


def merge_datasets(customer_df, external_df):
    """Many-to-one merge of loans onto the period x province x sector risk table."""
    external_df = external_df.rename(columns={"period": "observation_period"})
    dupes = external_df.duplicated(MERGE_KEYS).sum()
    if dupes:
        raise ValueError(f"External table has {dupes} duplicate merge keys")
    merged = customer_df.merge(external_df, on=MERGE_KEYS, how="inner", validate="many_to_one")
    if len(merged) != len(customer_df):
        raise ValueError(f"{len(customer_df) - len(merged)} loans failed to match the external table")
    return merged


def national_macro_series(external_df, cols=("lending_rate_pct", "inflation_rate_pct")):
    """One row per period: the national macro series (constant across province/sector)."""
    period_col = "period" if "period" in external_df.columns else "observation_period"
    series = external_df.groupby(period_col)[list(cols)].mean().sort_index()
    series.index.name = "observation_period"
    return series


def add_engineered_features(df, external_df, lag_months=3):
    """Add borrower, behavioural and macro features derived from existing columns.

    Borrower:    installment_to_revenue, outstanding_to_loan, is_unsecured
    Behavioural: repayment_min_12m, repayment_trend_3m
    Macro:       rate_spread_pct, lending_rate_lag3, inflation_lag3,
                 lending_rate_chg_3m, has_disaster_event
    """
    out = df.copy()

    monthly_revenue_lkr = out["annual_revenue_lkr_mn"] * 1e6 / 12
    out["installment_to_revenue"] = out["monthly_installment_lkr"] / monthly_revenue_lkr
    out["outstanding_to_loan"] = out["outstanding_balance_lkr_mn"] / out["loan_amount_lkr_mn"]
    out["is_unsecured"] = out["collateral_type"].isna().astype(int)

    monthly_cols = [c for c in out.columns if c.startswith("repayment_score_m")]
    out["repayment_min_12m"] = out[monthly_cols].min(axis=1)
    out["repayment_trend_3m"] = out["repayment_score_last_3m"] - out["repayment_score_12m"]

    out["rate_spread_pct"] = out["interest_rate_pct"] - out["lending_rate_pct"]
    macro = national_macro_series(external_df)
    lagged = macro.shift(lag_months)
    out["lending_rate_lag3"] = out["observation_period"].map(lagged["lending_rate_pct"])
    out["inflation_lag3"] = out["observation_period"].map(lagged["inflation_rate_pct"])
    out["lending_rate_chg_3m"] = out["lending_rate_pct"] - out["lending_rate_lag3"]
    out["has_disaster_event"] = out["natural_disaster_event"].notna().astype(int)
    return out


def add_targets(df):
    """Add the two target columns and the split-stratification column from days_past_due_current."""
    out = df.copy()
    dpd = out["days_past_due_current"]
    out[PRIMARY_TARGET] = (dpd >= DEFAULT_DPD).astype(int)
    out[SECONDARY_TARGET] = (dpd > STAGE2_DPD).astype(int)
    out[STRATIFY_COL] = out[PRIMARY_TARGET] + out[SECONDARY_TARGET]
    if "default_status" in out:
        if not (out[SECONDARY_TARGET] == out["default_status"]).all():
            raise ValueError("Shipped default_status no longer equals 'more than 30 days past due'")
    return out


def grouped_stratified_split(df, group_col="customer_id", target_col=STRATIFY_COL,
                             n_folds=20, test_folds=3, val_folds=3, seed=42):
    """Assign each row to Training / Validation / Test with no group in two partitions.

    20 folds of ~5% each: 3 -> Test (15%), 3 -> Validation (15%), 14 -> Training (70%).
    Stratified on target_col (binary or multi-class) as far as grouping allows.
    """
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold = np.empty(len(df), dtype=int)
    for k, (_, idx) in enumerate(sgkf.split(df, df[target_col], groups=df[group_col])):
        fold[idx] = k
    split = np.where(fold < test_folds, "Test",
                     np.where(fold < test_folds + val_folds, "Validation", "Training"))
    return pd.Series(split, index=df.index, name="split")
