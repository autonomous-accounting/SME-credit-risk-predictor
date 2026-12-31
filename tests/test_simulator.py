import numpy as np
import pandas as pd
import pytest

from simulator import applications, config as C, engine, environment, snapshots


@pytest.fixture(scope="module")
def env():
    return environment.build()


@pytest.fixture(scope="module")
def small_run(env):
    sim = engine.Simulator(env, n=3000, seed=11)
    sim.app_recorder = applications.ApplicationRecorder(seed=13)
    rec = snapshots.SnapshotRecorder(0.3, oracle_reps=8, seed=12)
    sim.run(snapshot_hook=rec)
    snap = pd.concat(rec.rows, ignore_index=True)
    snap, panel = snapshots.attach_labels(snap, sim)
    return sim, rec, snap, panel


@pytest.fixture(scope="module")
def apps(small_run):
    sim = small_run[0]
    return sim.app_recorder.finalize(sim)


def test_environment_carries_the_real_reference_series(env):
    ref = env["ref"]["macro_monthly"].set_index("period")
    e = env["env"]
    for p in ["2016-06", "2022-09", "2024-12"]:
        assert e.loc[pd.Period(p, "M"), "usd_lkr"] == pytest.approx(ref.loc[p, "usd_lkr_avg"])
        assert e.loc[pd.Period(p, "M"), "ccpi_yoy_pct"] == pytest.approx(ref.loc[p, "ccpi_yoy_pct"])
    arrivals = env["ref"]["tourism_monthly"].set_index("period").tourist_arrivals
    assert e.loc[pd.Period("2019-05", "M"), "tourist_arrivals"] == pytest.approx(arrivals["2019-05"])


def test_environment_shocks_peak_in_the_documented_crises(env):
    shock = pd.DataFrame(env["rev_shock"].mean(axis=1), index=env["idx"], columns=C.SECTORS)
    tourism = shock["Tourism and Hospitality"]
    assert tourism.loc[pd.Period("2019-05", "M")] < tourism.loc[pd.Period("2018-05", "M")] - 0.2   # Easter attacks
    assert tourism.loc[pd.Period("2020-05", "M")] < -0.5                                           # COVID closure
    all_sectors = shock.mean(axis=1)
    assert all_sectors.loc[pd.Period("2022-07", "M")] < all_sectors.loc[pd.Period("2018-07", "M")] - 0.2  # 2022 crisis


def test_simulation_is_reproducible(env):
    a = engine.Simulator(env, n=800, seed=3).run()
    b = engine.Simulator(env, n=800, seed=3).run()
    assert a.next_loan == b.next_loan
    assert [x["end_reason"] for x in a.loans] == [x["end_reason"] for x in b.loans]


def test_short_delays_change_only_the_days_past_due_columns(env):
    def run(base):
        sim = engine.Simulator(env, n=1500, seed=5, cal={"short_delay_base": base})
        rec = snapshots.SnapshotRecorder(0.3, oracle_reps=1, seed=6)
        sim.run(snapshot_hook=rec)
        return snapshots.attach_labels(pd.concat(rec.rows, ignore_index=True), sim)[0]
    without, with_ = run(-50.0), run(C.CALIBRATION["short_delay_base"])
    changed = {c for c in without if not without[c].equals(with_[c])}
    assert changed == {"avg_days_past_due_12m", "max_days_past_due_12m", "days_past_due_at_snapshot"}
    # paid in full but late: under 30 days, and no instalment counted as missed
    late = with_[(with_.max_days_past_due_12m > 0) & (without.max_days_past_due_12m == 0)]
    assert len(late) and (late.max_days_past_due_12m < 30).all() and (late.missed_payments_12m == 0).all()


def test_snapshot_rows_are_performing_and_seasoned(small_run):
    _, _, snap, _ = small_run
    assert (snap.days_past_due_at_snapshot < 90).all()
    assert (snap.months_since_disbursement >= 3).all()


def test_labels_match_the_monthly_payment_history(small_run):
    _, _, snap, panel = small_run
    tord = snap.observation_period.map(lambda s: pd.Period(s, "M").ordinal).to_numpy()
    defaults = panel[panel.status == 4].groupby("loan").month.min()
    first_default = snap._loan.map(defaults).to_numpy(dtype=float)
    expected = (first_default > tord) & (first_default <= tord + C.OUTCOME_MONTHS)
    assert np.array_equal(expected.astype(int), snap.default_90dpd_12m.to_numpy())
    assert (snap.default_30dpd_12m >= snap.default_90dpd_12m).all()


def test_features_hold_no_outcome_or_oracle_information(small_run):
    _, _, snap, _ = small_run
    forbidden = {"oracle_pd_12m", "end_reason", "end_month"}
    assert not forbidden & set(snap.columns)
    # restructuring is recorded only when it happened before the observation date
    r = snap[snap.restructured_flag == 1]
    assert (r.months_since_restructure >= 0).all()


def test_oracle_pd_is_a_calibrated_probability(small_run):
    sim, rec, snap, _ = small_run
    pd_ = rec.oracle(sim)
    assert len(pd_) == len(snap)
    assert ((pd_ >= 0) & (pd_ <= 1)).all()
    assert abs(pd_.mean() - snap.default_90dpd_12m.mean()) < 0.015


def test_moratoria_concentrate_in_the_covid_period(small_run):
    _, _, snap, _ = small_run
    by_year = snap.groupby(snap.observation_period.str[:4]).on_moratorium_at_snapshot.mean()
    assert by_year["2020"] > 5 * by_year["2017"]


def test_approved_applications_take_the_booked_loan_outcome(small_run, apps):
    sim = small_run[0]
    loans = pd.DataFrame(sim.loans)
    loans["loan_id"] = [f"L{x:07d}" for x in loans.loan_id]
    appr = apps[apps.decision == "approved"].merge(loans, on="loan_id")
    start = appr.application_period.map(lambda s: pd.Period(s, "M").ordinal)
    expected = (appr.end_reason == "default") & (appr.end_month > start) & (appr.end_month <= start + C.OUTCOME_MONTHS)
    assert (expected.astype(int).to_numpy() == appr.default_90dpd_12m.to_numpy()).all()
    assert (apps.loc[apps.decision == "approved", "outcome_source"] == "observed").all()


def test_declined_applications_have_riskier_counterfactual_outcomes(apps):
    dec = apps[apps.decision != "approved"]
    assert (dec.outcome_source == "counterfactual").all() and dec.loan_id.isna().all()
    assert dec.default_90dpd_12m.mean() > 2 * apps.loc[apps.decision == "approved", "default_90dpd_12m"].mean()


def test_banks_tighten_approval_in_the_2022_crisis(apps):
    rate = apps.groupby(apps.application_period.str[:4]).decision.apply(lambda d: (d == "approved").mean())
    assert rate["2022"] < rate["2017"] - 0.15
