import numpy as np
import pandas as pd

from src.study2.delinquency import GROUPS, ORDER, GroupPlattCalibrator, delinquency_group, repayment_summary


def _row(history):
    return pd.DataFrame([repayment_summary([{"paid_share": a, "days_past_due": d} for a, d in history])])


def test_groups_follow_the_payment_record():
    ok = [(1.0, 0)]
    cases = {"on time": ok * 12, "paid late, never missed": ok * 11 + [(1.0, 10)],
             "first missed instalment": ok * 11 + [(0.7, 10)], "repeated misses, up to 30 days": ok * 10 + [(0.7, 10)] * 2,
             "over 30 days past due": ok * 10 + [(0.5, 20), (0.5, 40)], "missed earlier, on time now": ok * 5 + [(0.5, 10)] + ok * 6,
             "missed earlier, paid late now": ok * 5 + [(0.5, 10)] + ok * 5 + [(1.0, 5)]}
    for name, h in cases.items():
        assert GROUPS[delinquency_group(_row(h))[0]] == name, name
    assert GROUPS[delinquency_group(_row(ok * 11 + [(0.95, 10)]))[0]] == "paid late, never missed"  # 95% counts as paid


def test_offsets_respect_the_order_even_when_data_disagree():
    rng = np.random.default_rng(0)
    g = rng.integers(0, len(GROUPS), 20000)
    z = rng.normal(-3, 1, len(g))
    true_offset = np.array([0, 0.2, 1.5, 0.5, 2.0, 0.3, 0.4])  # first missed above repeated misses: violates the order
    y = rng.random(len(g)) < 1 / (1 + np.exp(-(z + true_offset[g])))
    cal = GroupPlattCalibrator().fit(1 / (1 + np.exp(-z)), y, g)
    for lo, hi in ORDER:
        assert cal.offsets_[hi] >= cal.offsets_[lo] - 1e-6
    assert cal.offsets_[0] == 0 and cal.slope_ > 0
