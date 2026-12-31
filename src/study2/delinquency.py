"""Delinquency groups and a group-aware Platt calibrator (Study 2, notebook 15).

The monotone behavioural model ranks borrowers well but underestimates the PD of borrowers who have just missed an
instalment. A single Platt calibrator cannot fix that without inflating everyone else, so this calibrator adds one
log-odds offset per delinquency group:

    calibrated logit = slope * raw logit + intercept + offset[group]

The offsets are fitted on the calibration year under ordering constraints (a worse payment record can only move a
borrower to a group with an equal or larger offset), so together with the monotone model a worse record can still
never lower the PD. The adjustment is affine in log-odds within a group, so TreeSHAP explanations stay exact: the
offset is reported as one extra, named contribution.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize

GROUPS = ["on time", "paid late, never missed", "first missed instalment", "repeated misses, up to 30 days",
          "over 30 days past due", "missed earlier, on time now", "missed earlier, paid late now"]
UNPAID_SCORE = 92  # a latest monthly score below this means part of an instalment is still owed

# (lower, higher): every way a worse record can move a borrower between groups
ORDER = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 3), (1, 6)]


def delinquency_group(df: pd.DataFrame) -> np.ndarray:
    """Group index (0-6) from the repayment summary features."""
    now = df["days_past_due_at_snapshot"].fillna(0).to_numpy()
    miss = df["missed_payments_12m"].fillna(0).to_numpy()
    unpaid = (now > 0) & (df["repayment_score_m12_latest"].fillna(100).to_numpy() < UNPAID_SCORE)
    return np.select(
        [now > 30, (miss == 0) & (now == 0), (miss == 0) & (now > 0), (miss == 1) & unpaid, (miss >= 2) & unpaid,
         (miss > 0) & (now == 0)],
        [4, 0, 1, 2, 3, 5], 6)


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class GroupPlattCalibrator:
    """Platt scaling with ordered per-group offsets. Group 0 (on time) is the reference (offset 0)."""

    def __init__(self, ridge: float = 1.0):
        self.ridge = ridge  # L2 penalty on offsets (in units of log-odds^2), shrinks small groups towards 0

    def fit(self, p_raw, y, groups):
        z, y, g = _logit(p_raw), np.asarray(y, dtype=float), np.asarray(groups, dtype=int)
        k = len(GROUPS)

        def unpack(w):
            return w[0], w[1], np.r_[0.0, w[2:]]

        def loss(w):
            a, b, o = unpack(w)
            s = a * z + b + o[g]
            ll = np.sum(np.logaddexp(0, s) - y * s)
            return ll + self.ridge * np.sum(o ** 2)

        cons = [{"type": "ineq", "fun": (lambda w, lo=lo, hi=hi: unpack(w)[2][hi] - unpack(w)[2][lo])} for lo, hi in ORDER]
        cons.append({"type": "ineq", "fun": lambda w: w[0] - 1e-3})  # positive slope keeps the ranking
        w0 = np.r_[1.0, 0.0, np.zeros(k - 1)]
        r = minimize(loss, w0, method="SLSQP", constraints=cons, options={"maxiter": 500, "ftol": 1e-10})
        if not r.success:
            raise RuntimeError(f"calibration did not converge: {r.message}")
        self.slope_, self.intercept_, self.offsets_ = unpack(r.x)
        self.offsets_ = np.round(self.offsets_, 10)
        return self

    def transform(self, p_raw, groups):
        s = self.slope_ * _logit(p_raw) + self.intercept_ + self.offsets_[np.asarray(groups, dtype=int)]
        return 1 / (1 + np.exp(-s))

    def to_dict(self):
        return {"slope": float(self.slope_), "intercept": float(self.intercept_),
                "group_offsets": {name: float(o) for name, o in zip(GROUPS, self.offsets_)},
                "group_rule": {"unpaid_score_below": UNPAID_SCORE}}


def repayment_summary(history: list[dict]) -> dict:
    """Summary features from monthly records, exactly as the banker app computes them (app backend features.py),
    so scenario checks here use the same feature combinations the app produces."""
    hist = list(history)[-12:]
    pad = 12 - len(hist)
    scores, dpds, overdue = [np.nan] * pad, [np.nan] * pad, [0] * pad
    unpaid = 0.0
    for h in hist:
        dpd = int(h.get("days_past_due") or 0)
        share = h.get("paid_share")
        unpaid = 0.0 if dpd == 0 else round(max(0.0, unpaid + 1 - (1 if share is None else float(share))), 6)
        k = 0 if dpd <= 30 and unpaid <= 0.05 else int(np.ceil(dpd / 30))
        scores.append(np.nan if share is None else float(np.clip(100 * float(share) - 15 * k, 0, 100)))
        dpds.append(dpd)
        overdue.append(k)
    s, d = np.array(scores, dtype=float), np.array(dpds, dtype=float)
    names = ["repayment_score_m01_oldest"] + [f"repayment_score_m{m:02d}" for m in range(2, 12)] + ["repayment_score_m12_latest"]
    out = dict(zip(names, s))
    out.update(repayment_score_12m=np.nanmean(s), repayment_score_last_3m=np.nanmean(s[-3:]),
               repayment_score_volatility_12m=np.nanstd(s), avg_days_past_due_12m=np.nanmean(d),
               missed_payments_12m=int(sum(x >= 1 for x in overdue)), max_days_past_due_12m=float(np.nanmax(d)),
               days_past_due_at_snapshot=float(d[-1]))
    return out
