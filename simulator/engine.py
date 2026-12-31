"""Monthly cash-flow simulation of SME borrowers.

Each business has a latent quality q and willingness to pay w that the bank never sees. Every month its
revenue moves with its sector's seasonality, the sector/district shock from the environment, a persistent
business-specific shock and rare large jumps (illness, lost customer, fire, flood damage). Costs move with
imported-input, fuel and electricity prices. The surplus feeds a cash buffer from which the loan is paid.

A loan defaults (90+ days past due) when three instalments are overdue, so default is the outcome of a
cash-flow process, not a draw from a formula: thresholds, interactions (leverage x rate shocks, sector x
macro), moratoria that defer and then concentrate stress, restructuring and re-default all arise from it.
"""
import numpy as np
import pandas as pd

from . import config as C

MORATORIA = [
    # start, end, eligible sectors (None = all SMEs), kind, base take-up among eligible stressed borrowers
    ("2019-05", "2020-03", ["Tourism and Hospitality"], "interest_only", 0.75),
    ("2020-01", "2020-12", None, "interest_only", 0.20),      # Dec 2019 SME capital moratorium
    ("2020-04", "2020-09", None, "full", 0.60),               # COVID phase 1
    ("2020-10", "2021-03", None, "full", 0.30),               # COVID phase 2
    ("2021-04", "2021-09", ["Tourism and Hospitality"], "full", 0.80),
    ("2021-09", "2021-12", None, "full", 0.20),               # COVID concessions phase 3
    ("2021-10", "2022-06", ["Tourism and Hospitality"], "full", 0.70),
    ("2022-07", "2023-01", None, "interest_only", 0.25),      # 2022 crisis concessions
    ("2023-03", "2023-09", None, "interest_only", 0.10),      # 2023 crisis concessions
]
CONCESSIONAL = ("2020-04", "2021-06", 4.0, 0.15)  # Saubagya COVID-19 facility: window, rate, share of new loans
RESTRUCTURE_HIGH = ("2022-07", "2025-12")         # crisis concessions, business revival units, SME relief


def _p(s):
    return pd.Period(s, "M")


def underwriting_shift(period):
    """Bank risk appetite: positive values tighten approval."""
    if _p("2022-03") <= period <= _p("2023-12"):
        return 0.8
    if _p("2024-01") <= period <= _p("2024-06"):
        return 0.15
    if _p("2020-04") <= period <= _p("2021-12"):
        return -0.25
    return 0.0


def annuity(principal, rate_pct, n):
    r = rate_pct / 1200.0
    n = np.maximum(n, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.where(r > 1e-9, principal * r / (1 - (1 + r) ** (-n)), principal / n)
    return a


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def subset(P, idx):
    """Copy of a population restricted (and possibly repeated) to the rows in idx."""
    import copy
    Q = copy.copy(P)
    for k, v in vars(P).items():
        if isinstance(v, np.ndarray) and v.shape[:1] == (P.n,):
            setattr(Q, k, v[idx].copy())
        elif isinstance(v, dict) and v and all(isinstance(x, np.ndarray) for x in v.values()):
            setattr(Q, k, {kk: vv[idx].copy() for kk, vv in v.items()})
    Q.n = len(idx)
    return Q


class Population:
    """Static business attributes and dynamic state, one row per business (at most one loan at a time)."""

    def __init__(self, n, env, rng, cal):
        self.n, self.rng, self.cal = n, rng, cal
        idx = env["idx"]
        dnames = list(C.DISTRICTS)
        dshare = np.array([C.DISTRICTS[d][1] for d in dnames]); dshare /= dshare.sum()
        self.district = rng.choice(len(dnames), n, p=dshare)
        # sector conditional on district
        base = C.SECTOR_SHARE / C.SECTOR_SHARE.sum()
        self.sector = np.empty(n, dtype=int)
        for d, name in enumerate(dnames):
            tilt = np.array([C.DISTRICT_SECTOR_TILT.get(s, {}).get(name, 1.0) for s in C.SECTORS])
            p = base * tilt; p /= p.sum()
            m = self.district == d
            self.sector[m] = rng.choice(len(C.SECTORS), m.sum(), p=p)

        self.q = rng.standard_normal(n)
        self.w = 0.4 * self.q + np.sqrt(1 - 0.16) * rng.standard_normal(n)
        self.rev_base = np.clip(np.exp(np.log(10.0) + 0.85 * rng.standard_normal(n) + 0.15 * self.q), 1.0, 400.0)
        self.employees = np.maximum(1, np.round(np.exp(0.6 + 0.55 * np.log(self.rev_base)
                                                       + 0.3 * rng.standard_normal(n)))).astype(int)
        vc = np.array([C.VARIABLE_COST[s] for s in C.SECTORS])[self.sector]
        self.var_share = np.clip(vc + 0.03 * rng.standard_normal(n) - 0.012 * self.q, 0.35, 0.9)
        self.fixed_share = np.clip(0.95 - vc - 0.10 + 0.03 * rng.standard_normal(n) - 0.02 * self.q, 0.06, 0.45)
        self.growth = 0.02 + 0.02 * self.q + 0.03 * rng.standard_normal(n)     # real annual trend
        # founding month: most SMEs a few years old, some decades
        age_at_2013 = rng.gamma(1.6, 4.5, n) - 3.0          # negative = founded after Jan 2013
        self.founded = (_p(C.SIM_START).ordinal - np.round(age_at_2013 * 12)).astype(int)
        self.digital_base = np.clip(35 + 12 * self.q + 15 * rng.standard_normal(n), 0, 95)
        self.misreport = np.maximum(0, 0.04 - 0.05 * self.w + 0.08 * rng.standard_normal(n))
        self.other_loans = rng.poisson(np.exp(-0.6 + 0.25 * np.log(self.rev_base)), n)
        self.crib_hidden = rng.standard_normal(n)  # history with other lenders, seen through the CRIB score

        self.e = 0.2 * rng.standard_normal(n)
        self.jump = np.zeros(n); self.jump_left = np.zeros(n, dtype=int)
        self.buffer = self.monthly_rev_nominal(env, 0) * rng.lognormal(np.log(cal["buffer_months_median"]) + 0.3 * self.q, 0.6)
        self.inject_cool = np.zeros(n, dtype=int)
        self.closed = np.zeros(n, dtype=bool)
        self.no_credit_until = np.full(n, -10**9)
        self.prev_defaults = np.zeros(n, dtype=int)
        self.last_rev = np.zeros((n, 6))     # last 6 months of revenue (for account turnover)
        # loan state
        self.has_loan = np.zeros(n, dtype=bool)
        self.loan_id = np.full(n, -1)
        for name in ["principal", "outstanding", "rate", "spread", "inst", "arrears", "coll_value"]:
            setattr(self, name, np.zeros(n))
        for name in ["ltype", "coll", "term", "remaining", "mob", "k", "mor_left", "mor_kind",
                     "restructured", "restr_month", "disb", "rate_kind", "grace_left"]:
            setattr(self, name, np.zeros(n, dtype=int))
        self.hist_score = np.full((n, 12), np.nan)
        self.hist_k = np.zeros((n, 12), dtype=int)
        self.hist_mor = np.zeros((n, 12), dtype=bool)
        self.hist_dpd = np.zeros((n, 12))
        # annual accounts (FY Apr-Mar), published each October
        self.fy_rev = np.zeros(n); self.fy_op = np.zeros(n); self.fy_ds = np.zeros(n)
        self.rep = {k: np.full(n, np.nan) for k in ["revenue", "margin", "dscr", "current_ratio", "dti"]}
        self.rep_fy = np.full(n, -1)

    def monthly_rev_nominal(self, env, t):
        return self.rev_base / 12 * env["env"].price_level.iloc[t]


class Simulator:
    def __init__(self, env, n=C.N_BUSINESSES, seed=C.SEED, cal=None, record_panel=True):
        self.env, self.cal = env, dict(C.CALIBRATION, **(cal or {}))
        self.rng = np.random.default_rng(seed)
        self.delay_rng = np.random.default_rng([seed, 1])  # own stream: short delays never change the loan book
        self.pop = Population(n, env, self.rng, self.cal)
        self.idx = env["idx"]
        self.loans, self.panel, self.snap_states = [], [], {}
        self.record_panel = record_panel
        self.next_loan = 0
        self.app_recorder = None
        self.mor = [(_p(a).ordinal, _p(b).ordinal, None if s is None else [C.SECTORS.index(x) for x in s], k, u)
                    for a, b, s, k, u in MORATORIA]

    # ---------------------------------------------------------------- one month for a set of businesses
    def step(self, P, t, rng, origination=False, record=True):
        env, cal, n = self.env, self.cal, P.n
        per = self.idx[t]; tord = per.ordinal
        price = env["env"].price_level.iloc[t]
        awpr = env["env"].awpr_pct.iloc[t]
        alive = (~P.closed) & (P.founded <= tord)

        # business-specific shocks
        P.e = 0.85 * P.e + cal["idio_vol"] * rng.standard_normal(n)
        # sudden business events (illness, lost key customer, unpaid receivables, theft or fraud): revenue
        # drops for a few months and, often, cash is lost at once. They are frequent and largely unpredictable.
        newj = alive & (P.jump_left == 0) & (rng.random(n) < cal["jump_rate"] * np.exp(-0.3 * P.q))
        P.jump[newj] = rng.uniform(0.2, 0.9, newj.sum()); P.jump_left[newj] = rng.geometric(1 / 4, newj.sum())
        cash_hit = newj & (rng.random(n) < 0.5)
        P.buffer[cash_hit] *= rng.uniform(0.0, 0.7, cash_hit.sum())
        # smaller unexpected expenses (repairs, penalties, family needs)
        exp_hit = alive & (rng.random(n) < cal["expense_rate"])
        P.buffer[exp_hit] = np.maximum(P.buffer[exp_hit] - P.rev_base[exp_hit] / 12 * price * rng.exponential(0.6, exp_hit.sum()), 0)
        hitp = env["disaster_hits"].iloc[t].to_numpy()[P.district]
        hit = alive & (rng.random(n) < hitp)
        if hit.any():
            P.buffer[hit] *= rng.uniform(0.3, 0.8, hit.sum())
            P.jump[hit] = np.maximum(P.jump[hit], 0.3); P.jump_left[hit] = np.maximum(P.jump_left[hit], 3)
            P.coll_value[hit] *= rng.uniform(0.7, 1.0, hit.sum())

        # revenue, costs, surplus
        age_y = (tord - P.founded) / 12
        season = env["season"][P.sector, per.month - 1]
        shock = env["rev_shock"][t, P.district, P.sector]
        young = -0.25 * np.exp(-np.maximum(age_y, 0) / 1.5)   # new businesses are fragile
        trend = P.growth * (tord - _p(C.SIM_START).ordinal) / 12
        rev = P.rev_base / 12 * price * season * np.exp(shock + P.e - P.jump * (P.jump_left > 0) + young + trend)
        cost = P.var_share * env["cost_mult"][t, P.sector] * rev + P.fixed_share * P.rev_base / 12 * price * np.exp(trend)
        other_ds = P.other_loans * 0.015 * P.rev_base / 12 * price
        op = rev - cost
        surplus = op - other_ds
        P.jump_left = np.maximum(P.jump_left - 1, 0)
        P.buffer = np.where(alive, P.buffer + surplus - cal["drawings_share"] * np.maximum(surplus, 0), P.buffer)
        P.buffer = np.maximum(P.buffer, -0.0)  # liquid buffer cannot go negative; shortfalls become arrears
        P.last_rev = np.roll(P.last_rev, -1, axis=1); P.last_rev[:, -1] = np.where(alive, rev, 0)

        # loan servicing ------------------------------------------------------------------
        L = alive & P.has_loan
        if (per.month - 1) % 3 == 0:  # quarterly repricing of floating loans
            fl = L & (P.rate_kind == 1)
            P.rate[fl] = awpr + P.spread[fl]
            P.inst[fl] = self._instalment(P, fl)
        stressed = L & ((P.arrears > 0) | (P.buffer < 1.5 * P.inst) | (shock + P.e < -0.25))
        for a, b, elig, kind, up in self.mor:
            if a <= tord <= b:
                e_ = np.ones(n, bool) if elig is None else np.isin(P.sector, elig)
                cand = L & e_ & (P.mor_left == 0) & (P.k < 3)
                start = tord == a
                p = up * np.where(stressed, 1.0, 0.2) * (1.0 if start else 0.04)
                take = cand & (rng.random(n) < p)
                P.mor_left[take] = np.minimum(b - tord + 1, 6 if not start else b - a + 1)
                P.mor_kind[take] = 1 if kind == "full" else 2
        # disaster relief: hit borrowers usually get a three-month moratorium
        relief = hit & L & (P.mor_left == 0) & (rng.random(n) < 0.5)
        P.mor_left[relief] = 3; P.mor_kind[relief] = 1

        interest = P.outstanding * P.rate / 1200
        in_mor = L & (P.mor_left > 0)
        full_mor = in_mor & (P.mor_kind == 1)
        io_mor = in_mor & (P.mor_kind == 2)
        due = np.where(full_mor, 0.0, np.where(io_mor, interest + P.arrears, P.inst + P.arrears))
        due = np.where(L, due, 0.0)

        short = L & (due > P.buffer)
        inj = short & (P.inject_cool == 0) & (rng.random(n) < sigmoid(-0.6 + 0.8 * P.q + 0.6 * P.w))
        if inj.any():  # family money, pawning gold, supplier credit
            P.buffer[inj] += (due[inj] - P.buffer[inj]) * rng.uniform(0.5, 1.0, inj.sum()) + 0.5 * P.inst[inj]
            P.inject_cool[inj] = 4
        P.inject_cool = np.maximum(P.inject_cool - 1, 0)
        pay = np.minimum(due, P.buffer)
        strategic = L & ~full_mor & (rng.random(n) < sigmoid(-4.8 - 1.5 * P.w * cal["willingness_scale"] + 2.0 * (P.arrears > 0)))
        pay = np.where(strategic, 0.4 * pay, pay)
        P.buffer -= pay
        P.outstanding = np.where(L, P.outstanding + interest - pay, P.outstanding)
        sched = np.where(full_mor, 0.0, np.where(io_mor, interest, P.inst))
        P.arrears = np.where(L & ~full_mor, np.maximum(due - pay, 0), P.arrears)
        P.k = np.where(L, np.ceil(P.arrears / np.maximum(P.inst, 1e-9) - 0.05).astype(int), 0)
        P.k = np.maximum(P.k, 0)

        # bank actions: restructure at two instalments overdue
        hi = _p(RESTRUCTURE_HIGH[0]).ordinal <= tord <= _p(RESTRUCTURE_HIGH[1]).ordinal
        rs = L & (P.k == 2) & (P.restructured == 0) & (rng.random(n) < (0.30 if hi else 0.10) * sigmoid(0.5 + P.w))
        if rs.any():
            P.outstanding[rs] += 0  # arrears are already inside the outstanding balance
            P.arrears[rs] = 0; P.k[rs] = 0
            P.remaining[rs] += rng.choice([12, 18, 24], rs.sum())
            P.restructured[rs] = 1; P.restr_month[rs] = tord
            P.inst[rs] = self._instalment(P, rs)

        # moratorium exit: interest was capitalised, so the instalment is recomputed upwards
        P.mor_left = np.where(in_mor, P.mor_left - 1, P.mor_left)
        ended = in_mor & (P.mor_left == 0)
        if ended.any():
            P.inst[ended] = self._instalment(P, ended)
        P.remaining = np.where(L & ~full_mor, P.remaining - 1, P.remaining)
        P.mob = np.where(L, P.mob + 1, P.mob)
        leaving_grace = L & (P.grace_left == 1)
        P.grace_left = np.where(L & (P.grace_left > 0), P.grace_left - 1, P.grace_left)
        if leaving_grace.any():  # project loans start amortising after the grace period
            P.inst[leaving_grace] = self._instalment(P, leaving_grace)
        # revolving products: renewal or conversion to a 12-month amortising loan
        revolve = L & np.isin(P.ltype, [2, 4]) & (P.remaining <= 0)
        if revolve.any():
            ok = revolve & (P.k == 0) & (rng.random(n) < 0.9 - 0.3 * max(underwriting_shift(per), 0))
            P.remaining[ok] = np.where(P.ltype[ok] == 2, 12, 6)
            conv = revolve & ~ok
            P.ltype[conv] = 0; P.remaining[conv] = 12
            P.inst[conv] = self._instalment(P, conv)
        balloon = L & (P.remaining <= 0) & ~np.isin(P.ltype, [2, 4]) & (P.outstanding > 0.02 * P.principal)
        P.inst[balloon] = P.outstanding[balloon] + P.outstanding[balloon] * P.rate[balloon] / 1200

        dpd = np.where(P.k > 0, 30 * P.k - rng.integers(0, 30, n), 0)
        if record:
            dpd = np.where(L & ~full_mor & (P.k == 0), self._short_delay(P, cal), dpd)
        ratio = np.minimum(pay / np.maximum(sched, 1e-9), 1.0)
        score = np.where(full_mor, np.nan, np.clip(100 * ratio - 15 * P.k + 4 * rng.standard_normal(n), 0, 100))
        default = L & (P.k >= 3)
        repaid = L & ~default & (P.remaining <= 0) & (P.outstanding <= 0.02 * P.principal)
        prepay = L & ~default & ~repaid & (P.k == 0) & ~in_mor & (rng.random(n) < 0.004) & (P.buffer > 0.3 * P.outstanding)

        # history buffers (for the snapshot features)
        for arr, val in ((P.hist_score, np.where(L, score, np.nan)), (P.hist_k, np.where(L, P.k, 0)),
                         (P.hist_mor, L & in_mor), (P.hist_dpd, np.where(L, dpd, 0))):
            arr[:, :-1] = arr[:, 1:]; arr[:, -1] = val

        # annual accounts
        P.fy_rev += np.where(alive, rev, 0); P.fy_op += np.where(alive, op, 0)
        P.fy_ds += np.where(L, sched, 0) + other_ds
        if per.month == 3:
            self._close_fy(P, rng, tord)

        if record and self.record_panel and L.any():
            ii = np.flatnonzero(L)
            status = np.select([default[ii], repaid[ii], prepay[ii], full_mor[ii] | io_mor[ii], P.k[ii] > 0],
                               [4, 5, 6, 2, 1], 0)
            self.panel.append(np.column_stack([P.loan_id[ii], np.full(len(ii), tord), P.outstanding[ii], P.inst[ii],
                                               due[ii], pay[ii], dpd[ii], status, P.rate[ii]]))

        ended_loan = default | repaid | prepay
        if ended_loan.any() and record:
            for i in np.flatnonzero(ended_loan):
                self.loans[P.loan_id[i]]["end_month"] = tord
                self.loans[P.loan_id[i]]["end_reason"] = "default" if default[i] else ("repaid" if repaid[i] else "prepaid")
        P.has_loan[ended_loan] = False
        P.prev_defaults[default] += 1
        P.no_credit_until[default] = tord + 36
        P.no_credit_until[repaid | prepay] = tord + rng.integers(1, 7, (repaid | prepay).sum())
        closes = default & (rng.random(n) < 0.5)
        P.closed[closes] = True
        P.k[ended_loan] = 0; P.arrears[ended_loan] = 0; P.mor_left[ended_loan] = 0
        if origination:
            self._originate(P, t, rng)
        return default

    def _short_delay(self, P, cal):
        """Days late for borrowers who paid the month's instalment in full, but after the due date.

        Bank transfers, collection rounds and waiting for customers to pay make this common, and it is mostly
        harmless. It is somewhat likelier for borrowers with a thin cash buffer or low willingness to pay. Nothing is
        overdue at month end, so balances, defaults and outcomes do not depend on it.
        """
        rng, n = self.delay_rng, P.n
        p = sigmoid(cal["short_delay_base"] - 0.4 * P.w * cal["willingness_scale"] + 0.8 * (P.buffer < P.inst))
        late = rng.random(n) < p
        return np.where(late, np.minimum(rng.geometric(1 / cal["short_delay_days"], n), 29), 0)

    def _instalment(self, P, m):
        io = np.isin(P.ltype[m], [2, 4]) | (P.grace_left[m] > 0)
        a = annuity(P.outstanding[m], P.rate[m], np.maximum(P.remaining[m], 1))
        return np.where(io, P.outstanding[m] * P.rate[m] / 1200, a)

    def _close_fy(self, P, rng, tord):
        has = P.fy_rev > 0
        bias = np.exp(P.misreport + 0.06 * rng.standard_normal(P.n))
        P.rep["revenue"] = np.where(has, P.fy_rev * bias / 1.0, P.rep["revenue"])
        margin = np.where(has, P.fy_op / np.maximum(P.fy_rev, 1e-9) - (P.fixed_share * 0), np.nan)
        P.rep["margin"] = np.where(has, 100 * (margin + 0.5 * P.misreport + 0.02 * rng.standard_normal(P.n)), P.rep["margin"])
        dscr = (P.fy_op * bias) / np.maximum(P.fy_ds, 1e-9) * np.exp(0.35 * rng.standard_normal(P.n))
        P.rep["dscr"] = np.where(has & (P.fy_ds > 0), dscr, np.where(has, 5.0, P.rep["dscr"]))
        # The current ratio is an accounting figure: inventory, receivables and timing make it a weak, noisy
        # signal of the cash buffer, not a reading of it.
        liq = (P.buffer + 0.15 * P.fy_rev) / (0.10 * P.fy_rev + 3 * P.inst + P.arrears + 1e-9)
        cr = np.exp(0.35 + 0.15 * np.log(np.clip(liq, 0.05, 50)) + 0.06 * P.q + 0.45 * rng.standard_normal(P.n))
        P.rep["current_ratio"] = np.where(has, cr, P.rep["current_ratio"])
        P.rep["dti"] = np.where(has, (P.outstanding + P.other_loans * 0.3 * P.fy_rev / 12 * 6) / np.maximum(P.fy_rev, 1e-9),
                                P.rep["dti"])
        missing = rng.random(P.n) < sigmoid(-2.6 - 0.6 * P.q - 0.25 * np.log(P.rev_base))
        for kk in ["margin", "current_ratio"]:
            P.rep[kk] = np.where(missing & has, np.nan, P.rep[kk])
        P.rep_fy = np.where(has, tord, P.rep_fy)
        P.fy_rev[:] = 0; P.fy_op[:] = 0; P.fy_ds[:] = 0

    # ---------------------------------------------------------------- new loans
    def _originate(self, P, t, rng):
        per = self.idx[t]; tord = per.ordinal
        envt = self.env["env"].iloc[t]
        n = P.n
        age_y = (tord - P.founded) / 12
        eligible = (~P.closed) & (~P.has_loan) & (age_y >= 0.5) & (P.no_credit_until <= tord)
        demand = 0.03 * np.exp(0.025 * (np.clip(envt.private_credit_growth_pct, -5, 30) - 12)) * np.exp(-0.04 * (envt.awpr_pct - 11))
        apply = eligible & (rng.random(n) < demand)
        if not apply.any():
            return
        i = np.flatnonzero(apply)
        m = len(i)
        mrev = P.monthly_rev_nominal(self.env, t)[i] * np.exp(P.e[i] + P.growth[i] * (tord - _p(C.SIM_START).ordinal) / 12)
        annual = 12 * mrev
        # First-time applicants supply financials in the application pack.
        need = np.isnan(P.rep["revenue"][i])
        if need.any():
            j = i[need]
            P.rep["revenue"][j] = annual[need] * np.exp(P.misreport[j])
            P.rep["margin"][j] = 100 * (1 - P.var_share[j] - P.fixed_share[j] + 0.5 * P.misreport[j])
            P.rep["dscr"][j] = 1.6 + 0.5 * P.q[j] + 0.5 * rng.standard_normal(len(j))
            P.rep["current_ratio"][j] = np.exp(0.35 + 0.06 * P.q[j] + 0.45 * rng.standard_normal(len(j)))
            P.rep["dti"][j] = 0.3 * np.exp(0.4 * rng.standard_normal(len(j)))
            P.rep_fy[j] = tord
        rep_dscr = P.rep["dscr"][i]
        crib = self._crib(P, i, rng)
        sector_view = self.env["rev_shock"][t, P.district[i], P.sector[i]]
        score = (0.6 * np.log(np.clip(rep_dscr, 0.2, 10)) + 0.004 * (crib - 600) + 0.01 * (P.digital_base[i] - 40)
                 - 1.2 * (P.prev_defaults[i] > 0) + 1.5 * sector_view + 0.3 * np.log(P.rev_base[i] / 10)
                 + 0.6 * rng.standard_normal(m))
        tourism_freeze = (P.sector[i] == C.SECTORS.index("Tourism and Hospitality")) & (_p("2019-05") <= per <= _p("2019-12"))
        score_ok = score > -0.35 + underwriting_shift(per) + 0.6 * tourism_freeze

        # Proposed terms for every applicant (the bank prices before it decides).
        names = list(C.LOAN_TYPES)
        shares = np.array([C.LOAN_TYPES[x][0] for x in names]); shares /= shares.sum()
        lt = rng.choice(len(names), m, p=shares)
        cnames = list(C.COLLATERAL)
        cshares = np.array([C.COLLATERAL[x][0] for x in cnames]); cshares /= cshares.sum()
        co = rng.choice(len(cnames), m, p=cshares)
        lo = np.array([C.LOAN_TYPES[names[x]][4][0] for x in lt]); hi = np.array([C.LOAN_TYPES[names[x]][4][1] for x in lt])
        requested = np.maximum(0.25 * envt.price_level, annual * rng.uniform(lo, hi))
        tmin = np.array([C.LOAN_TYPES[names[x]][1] for x in lt]); tmax = np.array([C.LOAN_TYPES[names[x]][2] for x in lt])
        term = (np.round(rng.uniform(tmin, tmax) / 6) * 6).astype(int); term = np.maximum(term, tmin)
        ltv = rng.uniform(0.40, 0.85, m)
        secured = ~np.isin(np.array(cnames)[co], ["Personal Guarantee", "Unsecured"])
        spread = np.clip(2.6 - 0.8 * score + np.where(secured, 0, 1.8) + np.where(lt == 2, 1.0, 0) + 0.4 * rng.standard_normal(m), 0.5, 9)
        floating = (rng.random(m) < 0.75) & (lt != 4)
        rate = envt.awpr_pct + spread
        rkind = np.where(floating, 1, 0)
        a, b, crate, cshare = CONCESSIONAL
        if _p(a) <= per <= _p(b):
            conc = rng.random(m) < cshare
            rate = np.where(conc, crate, rate); rkind = np.where(conc, 2, rkind)
        # Size the loan to repayment capacity on the applicant's reported figures: the instalment may use at
        # most margin / target DSCR of monthly revenue. Overstated accounts therefore produce real DSCRs
        # below the bank's target.
        rep_margin = np.clip(1 - P.var_share[i] - P.fixed_share[i] + P.misreport[i], 0.02, 0.6)
        target = rng.uniform(1.25, 1.8, m) + 0.6 * max(underwriting_shift(per), 0)
        io = np.isin(lt, [2, 4]) | (lt == 3)
        factor = np.where(io, rate / 1200, annuity(1.0, rate, term))
        capacity = rep_margin * annual / 12 / target - P.other_loans[i] * 0.015 * annual / 12
        sized = np.minimum(requested, np.maximum(capacity, 0) / factor)
        capacity_ok = sized >= 0.25 * envt.price_level
        approve = score_ok & capacity_ok
        # Declined for capacity: the counterfactual is the loan as requested; otherwise the sized loan.
        amount = np.where(capacity_ok, sized, requested)
        terms = dict(lt=lt, co=co, amount=amount, term=term, ltv=ltv, rate=rate, rkind=rkind, spread=spread)

        ok = np.flatnonzero(approve)
        ids = np.full(m, -1)
        if len(ok):
            ids[ok] = self._assign_loan(P, i[ok], {k: v[ok] for k, v in terms.items()}, tord, rng, book=True)

        if self.app_recorder is not None and self.app_recorder.active(per):
            decision = np.where(approve, "approved", np.where(~score_ok, "declined_score", "declined_capacity"))
            self.app_recorder.record(self, P, i, t, terms, decision, ids, rng)
            dec = np.flatnonzero(~approve)
            if len(dec):
                Q = subset(P, i[dec])
                self._assign_loan(Q, np.arange(len(dec)), {k: v[dec] for k, v in terms.items()}, tord, rng, book=False)
                self.app_recorder.store_counterfactual(t, Q, dec)

    def _assign_loan(self, P, i, tr, tord, rng, book):
        """Put a loan with terms tr on businesses i of population P; book=True also registers it."""
        m = len(i)
        cnames = list(C.COLLATERAL); names = list(C.LOAN_TYPES)
        secured = ~np.isin(np.array(cnames)[tr["co"]], ["Personal Guarantee", "Unsecured"])
        cval = np.where(secured, tr["amount"] / tr["ltv"], 0.0)
        P.has_loan[i] = True
        ids = np.arange(self.next_loan, self.next_loan + m) if book else np.full(m, -1)
        if book:
            self.next_loan += m
        P.loan_id[i] = ids
        P.principal[i] = tr["amount"]; P.outstanding[i] = tr["amount"]; P.rate[i] = tr["rate"]; P.spread[i] = tr["spread"]
        P.ltype[i] = tr["lt"]; P.coll[i] = tr["co"]; P.coll_value[i] = cval; P.term[i] = tr["term"]; P.remaining[i] = tr["term"]
        P.mob[i] = 0; P.k[i] = 0; P.arrears[i] = 0; P.mor_left[i] = 0; P.restructured[i] = 0; P.restr_month[i] = -1
        P.disb[i] = tord; P.rate_kind[i] = tr["rkind"]
        P.grace_left[i] = np.where(tr["lt"] == 3, rng.choice([6, 12], m), 0)
        P.inst[i] = self._instalment(P, i)
        P.hist_score[i] = np.nan; P.hist_k[i] = 0; P.hist_mor[i] = False; P.hist_dpd[i] = 0
        if book:
            for k_, ii in enumerate(i):
                self.loans.append(dict(loan_id=int(ids[k_]), customer=int(ii), start_month=tord, loan_type=names[tr["lt"][k_]],
                                       collateral_type=cnames[tr["co"][k_]], amount=float(tr["amount"][k_]), term=int(tr["term"][k_]),
                                       rate_at_origination=float(tr["rate"][k_]), rate_kind=int(tr["rkind"][k_]),
                                       collateral_value=float(cval[k_]), end_month=None, end_reason=None))
        return ids

    def _crib(self, P, i, rng):
        """Credit bureau (CRIB) style score, 250-900: other-lender history plus own past defaults."""
        return np.clip(640 + 55 * (0.5 * P.q[i] + 0.5 * P.w[i]) + 35 * P.crib_hidden[i] - 120 * (P.prev_defaults[i] > 0)
                       + 45 * rng.standard_normal(len(i)), 250, 900)

    # ---------------------------------------------------------------- full run
    def run(self, snapshot_hook=None):
        P = self.pop
        for t in range(len(self.idx)):
            self.step(P, t, self.rng, origination=True)
            if snapshot_hook is not None:
                snapshot_hook(self, t)
        return self
