"""Quarterly loan snapshots: what a bank sees at the observation date, plus the 12-month outcome.

The oracle PD re-simulates each sampled loan's next 12 months many times from its exact state (including
the latent quality, willingness and cash buffer that no bank observes) under the realised environment.
It is the best achievable prediction given perfect knowledge of the borrower, so it is a ceiling for any
model, and it is stored separately from the features.
"""
import copy

import numpy as np
import pandas as pd

from . import config as C

RATE_KIND = {0: "Fixed", 1: "Floating", 2: "Concessional"}


def is_snapshot(per):
    return (per.month in C.SNAPSHOT_MONTHS) and (pd.Period(C.SNAPSHOT_START, "M") <= per <= pd.Period(C.SNAPSHOT_END, "M"))


def subset(P, idx):
    """Copy of the population restricted (and possibly repeated) to the rows in idx."""
    Q = copy.copy(P)
    for k, v in vars(P).items():
        if isinstance(v, np.ndarray) and v.shape[:1] == (P.n,):
            setattr(Q, k, v[idx].copy())
        elif isinstance(v, dict) and v and all(isinstance(x, np.ndarray) for x in v.values()):
            setattr(Q, k, {kk: vv[idx].copy() for kk, vv in v.items()})
    Q.n = len(idx)
    return Q


class SnapshotRecorder:
    def __init__(self, sample_fraction, oracle_reps=20, seed=C.SEED + 1):
        self.f, self.reps = sample_fraction, oracle_reps
        self.rng = np.random.default_rng(seed)
        self.rows, self.states = [], []

    def __call__(self, sim, t):
        per = sim.idx[t]
        if not is_snapshot(per):
            return
        P = sim.pop
        elig = np.flatnonzero(P.has_loan & ~P.closed & (P.mob >= 3) & (P.k < 3))
        take = elig[self.rng.random(len(elig)) < self.f]
        if len(take) == 0:
            return
        self.rows.append(features(sim, P, take, t, self.rng))
        self.states.append((t, take, subset(P, take)))

    def oracle(self, sim):
        """Monte Carlo 12-month default probability for every snapshot row."""
        out = []
        for t, take, S in self.states:
            rep = np.repeat(np.arange(S.n), self.reps)
            R = subset(S, rep)
            rng = np.random.default_rng(int(sim.idx[t].ordinal) + 7)
            hit = np.zeros(R.n, dtype=bool)
            for h in range(1, C.OUTCOME_MONTHS + 1):
                if t + h >= len(sim.idx):
                    break
                hit |= sim.step(R, t + h, rng, origination=False, record=False)
            out.append(hit.reshape(S.n, self.reps).mean(axis=1))
        return np.concatenate(out)


def features(sim, P, i, t, rng):
    per = sim.idx[t]; tord = per.ordinal
    env = sim.env["env"].iloc[t]
    dn = np.array(list(C.DISTRICTS)); sn = np.array(C.SECTORS)
    ltn = np.array(list(C.LOAN_TYPES)); cn = np.array(list(C.COLLATERAL))
    n = len(i)
    hist = P.hist_score[i]
    mob = P.mob[i]
    # months before this loan's disbursement carry no history
    before = np.arange(12)[None, :] < (12 - mob)[:, None]
    hist = np.where(before, np.nan, hist)
    dpd = np.where(before, np.nan, P.hist_dpd[i])
    kk = np.where(before, 0, P.hist_k[i])
    mor = np.where(before, False, P.hist_mor[i])
    rep_rev = P.rep["revenue"][i]
    recent = P.last_rev[i, -3:].mean(axis=1)
    turnover = np.clip(55 + 45 * np.log(np.maximum(recent, 1e-6) / np.maximum(rep_rev / 12, 1e-6))
                       + 8 * rng.standard_normal(n), 0, 100)
    years = (tord - pd.Period("2016-01", "M").ordinal) / 12
    digital = np.clip(P.digital_base[i] + 2.0 * years + 10 * (per >= pd.Period("2020-06", "M"))
                      + 6 * rng.standard_normal(n), 0, 100)
    secured = P.coll_value[i] > 0
    with np.errstate(invalid="ignore", divide="ignore"):
        d = {
            "observation_period": str(per),
            "loan_id": [f"L{x:07d}" for x in P.loan_id[i]],
            "customer_id": [f"C{x:06d}" for x in i],
            "province": [C.DISTRICTS[x][0] for x in dn[P.district[i]]],
            "district": dn[P.district[i]],
            "sme_sector": sn[P.sector[i]],
            "sector_category": [C.SECTOR_CATEGORY[x] for x in sn[P.sector[i]]],
            "business_age_years": np.round((tord - P.founded[i]) / 12, 1),
            "number_of_employees": np.maximum(1, np.round(P.employees[i] * np.exp(0.1 * rng.standard_normal(n)))).astype(int),
            "annual_revenue_lkr_mn": np.round(rep_rev, 2),
            "net_profit_margin_pct": np.round(P.rep["margin"][i], 2),
            "current_ratio": np.round(P.rep["current_ratio"][i], 2),
            "debt_service_coverage_ratio": np.round(np.clip(P.rep["dscr"][i], -5, 25), 2),
            "debt_to_income_ratio": np.round(P.rep["dti"][i], 3),
            "financials_age_months": tord - P.rep_fy[i],
            "account_turnover_score": np.round(turnover, 1),
            "digital_payment_usage_score": np.round(digital, 1),
            "existing_loans_count": P.other_loans[i],
            "crib_score": np.round(sim._crib(P, i, rng)).astype(int),
            "previous_default_flag": (P.prev_defaults[i] > 0).astype(int),
            "loan_type": ltn[P.ltype[i]],
            "loan_amount_lkr_mn": np.round(P.principal[i], 3),
            "outstanding_balance_lkr_mn": np.round(P.outstanding[i], 3),
            "loan_term_months": P.term[i],
            "interest_rate_pct": np.round(P.rate[i], 2),
            "rate_type": [RATE_KIND[x] for x in P.rate_kind[i]],
            "monthly_installment_lkr": np.round(P.inst[i] * 1e6, 0),
            "collateral_type": cn[P.coll[i]],
            "collateral_value_lkr_mn": np.where(secured, np.round(P.coll_value[i], 3), np.nan),
            "loan_to_value_ratio": np.where(secured, np.round(P.principal[i] / P.coll_value[i], 3), np.nan),
            "disbursement_date": [str(pd.Period(ordinal=x, freq="M")) for x in P.disb[i]],
            "months_since_disbursement": mob,
        }
    for m in range(12):
        name = "repayment_score_m01_oldest" if m == 0 else ("repayment_score_m12_latest" if m == 11 else f"repayment_score_m{m + 1:02d}")
        d[name] = np.round(hist[:, m], 1)
    with np.errstate(invalid="ignore"), np.testing.suppress_warnings() as sup:
        sup.filter(RuntimeWarning)
        d["repayment_score_12m"] = np.round(np.nanmean(hist, axis=1), 1)
        d["repayment_score_last_3m"] = np.round(np.nanmean(hist[:, -3:], axis=1), 1)
        d["repayment_score_volatility_12m"] = np.round(np.nanstd(hist, axis=1), 1)
        d["avg_days_past_due_12m"] = np.round(np.nanmean(dpd, axis=1), 1)
    d["missed_payments_12m"] = (kk >= 1).sum(axis=1)
    d["max_days_past_due_12m"] = np.nan_to_num(np.nanmax(np.where(np.isnan(dpd), -1, dpd), axis=1), nan=0).clip(min=0)
    d["days_past_due_at_snapshot"] = np.nan_to_num(dpd[:, -1], nan=0)
    d["moratorium_months_12m"] = mor.sum(axis=1)
    d["on_moratorium_at_snapshot"] = (P.mor_left[i] > 0).astype(int)
    d["restructured_flag"] = P.restructured[i]
    d["months_since_restructure"] = np.where(P.restructured[i] == 1, tord - P.restr_month[i], np.nan)
    df = pd.DataFrame(d)
    df["_t"] = t
    df["_loan"] = P.loan_id[i]
    return df


def attach_labels(snap, sim):
    loans = pd.DataFrame(sim.loans).set_index("loan_id")
    end = loans.loc[snap._loan, ["end_month", "end_reason"]].reset_index(drop=True)
    tord = snap.observation_period.map(lambda s: pd.Period(s, "M").ordinal).to_numpy()
    em = end.end_month.astype(float).to_numpy()
    within = (em > tord) & (em <= tord + C.OUTCOME_MONTHS)
    snap["default_90dpd_12m"] = ((end.end_reason.to_numpy() == "default") & within).astype(int)
    snap["months_to_default"] = np.where(snap.default_90dpd_12m == 1, em - tord, np.nan)
    snap["outcome_12m"] = np.where(within, end.end_reason.to_numpy(), "active")

    panel = pd.DataFrame(np.vstack(sim.panel), columns=["loan", "month", "outstanding", "inst", "due", "paid", "dpd", "status", "rate"])
    late = panel.loc[panel.dpd > 30, ["loan", "month"]]
    key = pd.DataFrame({"row": np.arange(len(snap)), "loan": snap._loan.to_numpy(), "t0": tord})
    j = key.merge(late, on="loan")
    j = j[(j.month > j.t0) & (j.month <= j.t0 + C.OUTCOME_MONTHS)]
    snap["default_30dpd_12m"] = 0
    snap.loc[j.row.unique(), "default_30dpd_12m"] = 1
    snap["default_30dpd_12m"] = np.maximum(snap.default_30dpd_12m, snap.default_90dpd_12m)
    return snap, panel
