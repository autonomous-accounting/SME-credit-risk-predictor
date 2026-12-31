"""Study 2 data: load the simulated loan book, join real macro data, build feature groups.

Only real macro series are used as features. The simulator's internal indices in environment_monthly.csv
(shock_*, sector_district_revenue_shock, sector_cost_multiplier, disaster_damage_probability, exposure_*)
are excluded: they encode the generator's own assumptions and a bank would never see them. oracle_pd is
loaded separately and is used only as a ceiling.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "raw" / "study2"   # loan book with short payment delays recorded (notebooks 07-15)
# The original loan book of tag results-v2, without short delays. Only the days-past-due columns differ (notebook 14).
DATA_ORIGINAL = ROOT / "data" / "raw" / "study2_original"
DATA_DELAYS = DATA
PROCESSED = ROOT / "data" / "processed" / "study2"

TARGET = "default_90dpd_12m"
SECONDARY_TARGET = "default_30dpd_12m"
CATEGORICAL = ["province", "district", "sme_sector", "sector_category", "loan_type", "rate_type", "collateral_type"]
REPAYMENT_MONTHS = (["repayment_score_m01_oldest"] + [f"repayment_score_m{m:02d}" for m in range(2, 12)]
                    + ["repayment_score_m12_latest"])

# Information known when the loan is granted (firm, accounts, bureau, terms, location).
APPLICATION = [
    "business_age_years", "number_of_employees", "annual_revenue_lkr_mn", "net_profit_margin_pct", "current_ratio",
    "debt_service_coverage_ratio", "debt_to_income_ratio", "financials_age_months", "existing_loans_count",
    "crib_score", "previous_default_flag", "digital_payment_usage_score", "loan_type", "loan_amount_lkr_mn",
    "loan_term_months", "interest_rate_pct", "rate_type", "collateral_type", "collateral_value_lkr_mn",
    "loan_to_value_ratio", "installment_to_revenue", "province", "district", "sme_sector", "sector_category",
]
# Information that only exists once the loan is running.
BEHAVIOURAL = [
    "account_turnover_score", "outstanding_balance_lkr_mn", "outstanding_to_loan", "months_since_disbursement",
    "months_remaining", *REPAYMENT_MONTHS, "repayment_score_12m", "repayment_score_last_3m",
    "repayment_score_volatility_12m", "avg_days_past_due_12m", "missed_payments_12m", "max_days_past_due_12m",
    "days_past_due_at_snapshot", "moratorium_months_12m", "on_moratorium_at_snapshot", "restructured_flag",
    "months_since_restructure", "history_months_available",
]

RAW_MACRO = ["ccpi_yoy_pct", "awpr_pct", "usd_lkr", "diesel_rs_l", "electricity_tariff_index", "power_cut_hours",
             "tourist_arrivals", "gdp_growth_total", "gdp_growth_agriculture", "gdp_growth_industry",
             "gdp_growth_services", "unemployment_rate", "private_credit_growth_pct", "exports_usd_mn",
             "remittances_usd_mn"]
_CHANGE_SOURCES = {"usd_lkr": "fx", "diesel_rs_l": "diesel", "electricity_tariff_index": "electricity",
                   "tourist_arrivals": "tourism", "exports_usd_mn": "exports", "remittances_usd_mn": "remittances"}
CHANGE_MACRO = (["ccpi_yoy_pct", "awpr_chg_12m", "unemployment_chg_12m", "power_cut_hours", "gdp_growth_total",
                 "gdp_growth_agriculture", "gdp_growth_industry", "gdp_growth_services", "private_credit_growth_pct"]
                + [f"{v}_chg_12m" for v in _CHANGE_SOURCES.values()]
                + ["ccpi_yoy_pct_lag3", "awpr_chg_12m_lag3", "fx_chg_12m_lag3", "tourism_chg_12m_lag3"]
                + ["tourism_drawdown", "exports_drawdown", "remittances_drawdown"])
DISTRICT_MACRO = ["rainfall_z", "rainfall_z_6m"]
RELATIVE_MACRO = [f"{c}_rel36" for c in RAW_MACRO]
INTERACTION_DRIVERS = ["tourism_drawdown", "diesel_chg_12m", "fx_chg_12m", "ccpi_yoy_pct"]
SECTOR_CATEGORIES = ["Agriculture/export", "Agriculture/manufacturing/export", "Capital-intensive manufacturing",
                     "Construction/project-based", "Export-oriented manufacturing", "Knowledge/service",
                     "Logistics/service", "Luxury/export/trade", "Manufacturing/domestic demand",
                     "Service/domestic demand", "Service/tourism", "Trade/domestic demand"]
INTERACTION_MACRO = [f"{d}_x_{i}" for d in INTERACTION_DRIVERS for i in range(len(SECTOR_CATEGORIES))]

MACRO_FORMS = {
    "none": [],
    "raw": RAW_MACRO + DISTRICT_MACRO,
    "change": CHANGE_MACRO + DISTRICT_MACRO,
    "relative": RELATIVE_MACRO + DISTRICT_MACRO,
    "change_x_sector": CHANGE_MACRO + DISTRICT_MACRO + INTERACTION_MACRO,
}
FEATURE_SETS = {
    "S1_application": APPLICATION,
    "S2_behavioural": APPLICATION + BEHAVIOURAL,
}


def national_macro_features(path=DATA / "macro_national_monthly.csv"):
    """Monthly national macro features in three forms: raw levels, changes/lags, relative to the past 3 years."""
    m = pd.read_csv(path).set_index("period")
    m.index = pd.PeriodIndex(m.index, freq="M")
    out = m[RAW_MACRO].copy()
    out["awpr_chg_12m"] = m.awpr_pct - m.awpr_pct.shift(12)
    out["unemployment_chg_12m"] = m.unemployment_rate - m.unemployment_rate.shift(12)
    for src, name in _CHANGE_SOURCES.items():
        level = m[src].clip(lower=1000) if src == "tourist_arrivals" else m[src]  # arrivals were ~0 in 2020
        out[f"{name}_chg_12m"] = np.log(level / level.shift(12)).clip(-3, 3)
    # Drawdown: trailing 12-month total against its highest value in the previous 4 years (past only).
    # A 12-month change misreads recoveries from a collapse (2022 arrivals were up on 2021 but far below 2018).
    for src, name in [("tourist_arrivals", "tourism"), ("exports_usd_mn", "exports"), ("remittances_usd_mn", "remittances")]:
        total = m[src].clip(lower=1000).rolling(12, min_periods=12).sum()
        out[f"{name}_drawdown"] = np.log(total / total.rolling(48, min_periods=1).max())
    for c in ["ccpi_yoy_pct", "awpr_chg_12m", "fx_chg_12m", "tourism_chg_12m"]:
        out[f"{c}_lag3"] = out[c].shift(3)
    for c in RAW_MACRO:  # z-score against the trailing 36 months (past only)
        past = m[c].shift(1).rolling(36, min_periods=12)
        out[f"{c}_rel36"] = ((m[c] - past.mean()) / past.std().replace(0, np.nan)).clip(-5, 5)
    return out


def district_macro_features(path=DATA / "environment_monthly.csv"):
    env = pd.read_csv(path, usecols=["period", "district", "rainfall_z"]).drop_duplicates(["period", "district"])
    env["period"] = pd.PeriodIndex(env.period, freq="M")
    env = env.sort_values(["district", "period"])
    env["rainfall_z_6m"] = env.groupby("district").rainfall_z.transform(lambda s: s.rolling(6, min_periods=1).mean())
    return env


def add_engineered(df):
    df = df.copy()
    with np.errstate(divide="ignore", invalid="ignore"):
        inst_mn = df.get("monthly_installment_lkr", df.get("proposed_installment_lkr")) / 1e6
        df["installment_to_revenue"] = (inst_mn / (df.annual_revenue_lkr_mn / 12)).replace([np.inf, -np.inf], np.nan)
        if "outstanding_balance_lkr_mn" in df:
            df["outstanding_to_loan"] = df.outstanding_balance_lkr_mn / df.loan_amount_lkr_mn
            df["months_remaining"] = df.loan_term_months - df.months_since_disbursement
            df["history_months_available"] = df[REPAYMENT_MONTHS].notna().sum(axis=1)
    return df


def add_macro(df, period_col, nat=None, dist=None):
    nat = national_macro_features() if nat is None else nat
    dist = district_macro_features() if dist is None else dist
    p = pd.PeriodIndex(df[period_col], freq="M")
    out = df.copy()
    nat_rows = nat.reindex(p)
    for c in nat.columns:
        out[c] = nat_rows[c].to_numpy()
    out = out.merge(dist.assign(**{period_col: dist.period.astype(str)}).drop(columns="period"),
                    on=[period_col, "district"], how="left")
    cat_idx = out.sector_category.map({c: i for i, c in enumerate(SECTOR_CATEGORIES)}).to_numpy()
    for d in INTERACTION_DRIVERS:
        for i in range(len(SECTOR_CATEGORIES)):
            out[f"{d}_x_{i}"] = np.where(cat_idx == i, out[d], 0.0)
    return out


def load_snapshots(data=DATA):
    s = pd.read_parquet(Path(data) / "sme_loan_snapshots.parquet")
    s = add_macro(add_engineered(s), "observation_period")
    s["year"] = s.observation_period.str[:4].astype(int)
    s["period_ordinal"] = pd.PeriodIndex(s.observation_period, freq="M").asi8
    return s


def load_applications():
    a = pd.read_parquet(DATA / "loan_applications.parquet")
    a = add_macro(add_engineered(a), "application_period")
    a["year"] = a.application_period.str[:4].astype(int)
    a["period_ordinal"] = pd.PeriodIndex(a.application_period, freq="M").asi8
    return a


def load_oracle():
    return pd.read_csv(DATA / "oracle_pd.csv")


def columns(feature_set, macro_form="none"):
    return list(dict.fromkeys(FEATURE_SETS[feature_set] + MACRO_FORMS[macro_form]))
