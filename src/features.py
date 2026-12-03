"""Feature-set definitions and exact column selection for the two preprocessing tracks."""
import pandas as pd

BASELINE_FEATURES = [
    "business_age_years", "number_of_employees", "annual_revenue_lkr_mn", "net_profit_margin_pct",
    "current_ratio", "debt_service_coverage_ratio", "debt_to_income_ratio", "loan_type",
    "loan_amount_lkr_mn", "outstanding_balance_lkr_mn", "loan_term_months", "interest_rate_pct",
    "monthly_installment_lkr", "collateral_type", "collateral_value_lkr_mn", "loan_to_value_ratio",
    "province", "district", "sme_sector", "sector_category",
    # engineered
    "installment_to_revenue", "outstanding_to_loan", "is_unsecured",
]

BEHAVIORAL_FEATURES = [
    "account_turnover_score", "digital_payment_usage_score", "existing_loans_count",
    "months_since_disbursement", "repayment_score_m01_oldest", "repayment_score_m02",
    "repayment_score_m03", "repayment_score_m04", "repayment_score_m05", "repayment_score_m06",
    "repayment_score_m07", "repayment_score_m08", "repayment_score_m09", "repayment_score_m10",
    "repayment_score_m11", "repayment_score_m12_latest", "repayment_score_12m", "repayment_score_last_3m",
    "repayment_score_volatility_12m", "missed_payments_12m", "max_days_past_due_12m",
    "avg_days_past_due_12m", "seasonal_repayment_risk_score", "previous_default_flag",
    # engineered
    "repayment_min_12m", "repayment_trend_3m",
]

MACRO_FEATURES = [
    "inflation_rate_pct", "lending_rate_pct", "exchange_rate_usd_lkr", "fuel_price_index",
    "consumer_demand_index", "tourist_arrivals_index", "export_demand_index", "import_cost_pressure_index",
    "commodity_price_pressure_index", "natural_disaster_event", "disaster_severity_score",
    "rainfall_anomaly_score", "power_or_fuel_shortage_score", "political_or_policy_uncertainty_score",
    "sector_income_volatility", "sector_seasonality", "external_crisis_exposure",
    "natural_disaster_exposure", "export_dependency", "tourism_dependency", "import_dependency",
    "sector_baseline_risk_score", "sector_specific_stress_score", "total_external_risk_score",
    # engineered
    "rate_spread_pct", "lending_rate_lag3", "inflation_lag3", "lending_rate_chg_3m", "has_disaster_event",
]

FEATURE_SETS = {
    "FS1_Baseline": BASELINE_FEATURES,
    "FS2_Behavioral": BASELINE_FEATURES + BEHAVIORAL_FEATURES,
    "FS3_Macro": BASELINE_FEATURES + BEHAVIORAL_FEATURES + MACRO_FEATURES,
}

# Excluded from every feature set. A loan is usually restructured because the borrower is
# already in difficulty, and the data has no timestamp showing the flag precedes the snapshot,
# so it may encode the outcome. Notebook 04 reports the champion with it added back.
SENSITIVITY_FEATURES = ["restructuring_flag"]

ENGINEERED_FEATURES = [
    "installment_to_revenue", "outstanding_to_loan", "is_unsecured", "repayment_min_12m",
    "repayment_trend_3m", "rate_spread_pct", "lending_rate_lag3", "inflation_lag3",
    "lending_rate_chg_3m", "has_disaster_event",
]

# One-hot encoded columns appear as "<base>_<level>" in the encoded track.
ONE_HOT_BASES = {"loan_type", "collateral_type"}

# Exact or near-exact linear dependencies that destabilise logistic-regression
# coefficients. Tree models keep these columns.
#   province         <- determined 1:1 by district
#   sector_category  <- determined 1:1 by sme_sector
#   repayment_score_12m / last_3m / trend_3m <- linear combinations of the monthly scores
#   rate_spread_pct      = interest_rate_pct - lending_rate_pct
#   lending_rate_chg_3m  = lending_rate_pct - lending_rate_lag3
#   is_unsecured         = the collateral_type_Unsecured dummy
LINEAR_EXCLUDE = {
    "province", "sector_category", "repayment_score_12m", "repayment_score_last_3m", "repayment_trend_3m",
    "rate_spread_pct", "lending_rate_chg_3m", "is_unsecured",
}

TRACK = {
    "Logistic Regression": "encoded",
    "Random Forest": "encoded",
    "XGBoost": "native",
    "LightGBM": "native",
    "CatBoost": "native",
}


def base_name(col):
    """Strip the ColumnTransformer prefix: 'num__dscr' -> 'dscr'."""
    return col.split("__", 1)[1] if "__" in col else col


def source_feature(col):
    """Map an encoded column back to its raw feature (collapses one-hot levels)."""
    name = base_name(col)
    for b in ONE_HOT_BASES:
        if name.startswith(b + "_"):
            return b
    return name


def select_columns(columns, base_features, exclude=()):
    """Exact selection of transformed columns belonging to base_features."""
    wanted = set(base_features) - set(exclude)
    return [c for c in columns if source_feature(c) in wanted]


def columns_for(model_name, columns, feature_set, extra=()):
    """Columns a model uses for a feature set; `extra` adds features (e.g. SENSITIVITY_FEATURES)."""
    exclude = LINEAR_EXCLUDE if model_name == "Logistic Regression" else ()
    return select_columns(columns, list(FEATURE_SETS[feature_set]) + list(extra), exclude)


def align_categories(*frames):
    """Give every object/category column the same category list across frames.

    Categories come from the union of observed values (no label information), so
    integer codes are identical in train, validation and test.
    """
    frames = [f.copy() for f in frames]
    cat_cols = [c for c in frames[0].columns
                if frames[0][c].dtype == object or str(frames[0][c].dtype) == "category"]
    for c in cat_cols:
        cats = sorted(set().union(*[set(f[c].astype(str)) for f in frames]))
        for f in frames:
            f[c] = pd.Categorical(f[c].astype(str), categories=cats)
    return frames if len(frames) > 1 else frames[0]
