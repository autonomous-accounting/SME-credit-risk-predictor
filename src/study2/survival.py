"""Discrete-time hazard model for loan default, on the monthly performance panel.

One row per loan per month at risk. The event is the first month a loan reaches 90+ DPD. Repayment,
prepayment and the end of the data are censoring. Covariates are what is known at origination (from the
application), the loan's age, the relief policy in force (public CBSL circulars) and real macro data
lagged one month. Because there are no behavioural covariates, the model can project a loan's default
probability over any horizon given a macro path, which is what IFRS 9 forward-looking PDs need.
"""
import numpy as np
import pandas as pd

from simulator.engine import MORATORIA
from . import data as D

STATIC = [c for c in D.APPLICATION if c not in ("financials_age_months",)]
MACRO = D.MACRO_FORMS["change"]


def relief_flags(periods, sectors):
    """1 if a general or sector moratorium scheme was in force that month (announced policy, not take-up)."""
    p = pd.PeriodIndex(periods, freq="M")
    general = np.zeros(len(p)); sector = np.zeros(len(p))
    for start, end, elig, _, _ in MORATORIA:
        on = (p >= pd.Period(start, "M")) & (p <= pd.Period(end, "M"))
        if elig is None:
            general = np.maximum(general, on)
        else:
            sector = np.maximum(sector, on & np.isin(sectors, elig))
    return general, sector


def person_period(apps=None, panel_path=D.DATA / "loan_monthly_performance.parquet"):
    """Monthly at-risk rows for loans that have an application record (originated 2016-2024)."""
    apps = D.load_applications() if apps is None else apps
    appr = apps[apps.decision == "approved"].copy()
    panel = pd.read_parquet(panel_path, columns=["loan_id", "period", "status"])
    panel = panel[panel.loan_id.isin(appr.loan_id)]
    panel = panel[~panel.status.isin(["repaid", "prepaid"])]          # those months end the risk period
    panel = panel.merge(appr[["loan_id", "application_period"]], on="loan_id")
    panel = panel[panel.period > panel.application_period]
    pp = pd.PeriodIndex(panel.period, freq="M")
    panel["loan_age"] = (pp.asi8 - pd.PeriodIndex(panel.application_period, freq="M").asi8).astype(int)
    panel["event"] = (panel.status == "default_90dpd").astype(int)
    static = appr[["loan_id", "customer_id", *STATIC]]
    df = panel.drop(columns=["status"]).merge(static, on="loan_id")
    return attach_time_varying(df)


def attach_time_varying(df, nat=None, dist=None):
    """Macro at month t-1 (published by month t), rainfall, relief flags and interactions."""
    nat = D.national_macro_features() if nat is None else nat
    dist = D.district_macro_features() if dist is None else dist
    lag = (pd.PeriodIndex(df.period, freq="M") - 1).astype(str)
    df = D.add_macro(df.assign(macro_period=lag), "macro_period", nat, dist)
    df["relief_general"], df["relief_sector"] = relief_flags(df.period, df.sme_sector.to_numpy())
    df["year"] = df.period.str[:4].astype(int)
    return df


def columns():
    return STATIC + ["loan_age", "relief_general", "relief_sector"] + MACRO


def project_pd(model, origin_rows, horizon, macro_path):
    """12-month (or any horizon) PD from origination: 1 - prod(1 - h_k).

    macro_path: 'frozen' keeps the macro at the origination month; 'realised' uses the actual months.
    """
    reps = origin_rows.loc[origin_rows.index.repeat(horizon)].copy()
    k = np.tile(np.arange(1, horizon + 1), len(origin_rows))
    start = pd.PeriodIndex(reps.application_period, freq="M")
    reps["loan_age"] = k
    reps["period"] = (start + k).astype(str)
    drop = [c for c in reps.columns if c in set(MACRO) | {"relief_general", "relief_sector", "rainfall_z", "rainfall_z_6m"}
            or "_x_" in c]
    reps = reps.drop(columns=drop)
    if macro_path == "frozen":
        reps = attach_time_varying(reps.assign(period=(start + 1).astype(str))).assign(period=(start + k).astype(str))
        reps["relief_general"], reps["relief_sector"] = relief_flags((start + 1).astype(str), reps.sme_sector.to_numpy())
    else:
        reps = attach_time_varying(reps)
    h = model.predict_proba(reps)[:, 1].reshape(len(origin_rows), horizon)
    return 1 - np.prod(1 - h, axis=1)
