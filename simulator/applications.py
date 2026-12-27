"""Loan applications at the decision date, approved and declined, with 12-month outcomes.

Approved applications take their outcome from the booked loan. Declined applications get a counterfactual
outcome: a copy of the business receives the proposed loan and its next 12 months are simulated under the
real environment. Real banks never observe this, so the file supports a reject-inference study: how much
does training only on approved loans bias an application model?
"""
import numpy as np
import pandas as pd

from . import config as C
from .engine import annuity

APP_START, APP_END = "2016-01", "2024-12"
RATE_KIND = {0: "Fixed", 1: "Floating", 2: "Concessional"}


class ApplicationRecorder:
    def __init__(self, seed=C.SEED + 2):
        self.rows, self.cf = [], []
        self.next_id = 0
        self.rng = np.random.default_rng(seed)

    def active(self, per):
        return pd.Period(APP_START, "M") <= per <= pd.Period(APP_END, "M")

    def record(self, sim, P, i, t, tr, decision, loan_ids, rng):
        per = sim.idx[t]; tord = per.ordinal
        m = len(i)
        ids = np.arange(self.next_id, self.next_id + m); self.next_id += m
        self._last_ids = ids
        dn = np.array(list(C.DISTRICTS)); sn = np.array(C.SECTORS)
        ltn = np.array(list(C.LOAN_TYPES)); cn = np.array(list(C.COLLATERAL))
        secured = ~np.isin(cn[tr["co"]], ["Personal Guarantee", "Unsecured"])
        cval = np.where(secured, tr["amount"] / tr["ltv"], np.nan)
        io = np.isin(tr["lt"], [2, 4, 3])
        inst = np.where(io, tr["amount"] * tr["rate"] / 1200, annuity(tr["amount"], tr["rate"], tr["term"]))
        years = (tord - pd.Period("2016-01", "M").ordinal) / 12
        r = self.rng
        self.rows.append(pd.DataFrame({
            "application_id": [f"A{x:07d}" for x in ids],
            "application_period": str(per),
            "customer_id": [f"C{x:06d}" for x in i],
            "province": [C.DISTRICTS[x][0] for x in dn[P.district[i]]],
            "district": dn[P.district[i]],
            "sme_sector": sn[P.sector[i]],
            "sector_category": [C.SECTOR_CATEGORY[x] for x in sn[P.sector[i]]],
            "business_age_years": np.round((tord - P.founded[i]) / 12, 1),
            "number_of_employees": np.maximum(1, np.round(P.employees[i] * np.exp(0.1 * r.standard_normal(m)))).astype(int),
            "annual_revenue_lkr_mn": np.round(P.rep["revenue"][i], 2),
            "net_profit_margin_pct": np.round(P.rep["margin"][i], 2),
            "current_ratio": np.round(P.rep["current_ratio"][i], 2),
            "debt_service_coverage_ratio": np.round(np.clip(P.rep["dscr"][i], -5, 25), 2),
            "debt_to_income_ratio": np.round(P.rep["dti"][i], 3),
            "financials_age_months": tord - P.rep_fy[i],
            "digital_payment_usage_score": np.round(np.clip(P.digital_base[i] + 2.0 * years + 10 * (per >= pd.Period("2020-06", "M"))
                                                            + 6 * r.standard_normal(m), 0, 100), 1),
            "existing_loans_count": P.other_loans[i],
            "crib_score": np.round(sim._crib(P, i, r)).astype(int),
            "previous_default_flag": (P.prev_defaults[i] > 0).astype(int),
            "loan_type": ltn[tr["lt"]],
            "loan_amount_lkr_mn": np.round(tr["amount"], 3),
            "loan_term_months": tr["term"],
            "interest_rate_pct": np.round(tr["rate"], 2),
            "rate_type": [RATE_KIND[x] for x in tr["rkind"]],
            "proposed_installment_lkr": np.round(inst * 1e6, 0),
            "collateral_type": cn[tr["co"]],
            "collateral_value_lkr_mn": np.round(cval, 3),
            "loan_to_value_ratio": np.where(secured, np.round(tr["ltv"], 3), np.nan),
            "decision": decision,
            "loan_id": [f"L{x:07d}" if x >= 0 else None for x in loan_ids],
            "_t": t, "_loan": loan_ids,
        }))

    def store_counterfactual(self, t, Q, dec):
        self.cf.append((t, self._last_ids[dec], Q))

    def finalize(self, sim):
        apps = pd.concat(self.rows, ignore_index=True)
        # observed outcomes for approved applications
        loans = pd.DataFrame(sim.loans).set_index("loan_id")
        appr = apps._loan >= 0
        end = loans.reindex(apps.loc[appr, "_loan"])
        start = apps.loc[appr, "_t"].map(lambda t: sim.idx[t].ordinal).to_numpy()
        em = end.end_month.astype(float).to_numpy()
        hit = (end.end_reason.to_numpy() == "default") & (em > start) & (em <= start + C.OUTCOME_MONTHS)
        apps["default_90dpd_12m"] = 0
        apps.loc[appr, "default_90dpd_12m"] = hit.astype(int)
        # counterfactual outcomes for declined applications
        cf = {}
        for t, ids, Q in self.cf:
            rng = np.random.default_rng(int(sim.idx[t].ordinal) + 99)
            d = np.zeros(Q.n, dtype=bool)
            for h in range(1, C.OUTCOME_MONTHS + 1):
                if t + h >= len(sim.idx):
                    break
                d |= sim.step(Q, t + h, rng, origination=False, record=False)
            cf.update(dict(zip(ids, d.astype(int))))
        dec = ~appr
        num = apps.loc[dec, "application_id"].str[1:].astype(int)
        apps.loc[dec, "default_90dpd_12m"] = num.map(cf).fillna(0).astype(int).to_numpy()
        apps["outcome_source"] = np.where(appr, "observed", "counterfactual")
        return apps.drop(columns=["_t", "_loan"])
