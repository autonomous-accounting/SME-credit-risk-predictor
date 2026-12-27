import numpy as np
import pandas as pd
import pytest

from src.study2 import data as D, splits as S

pytestmark = pytest.mark.skipif(not (D.DATA / "sme_loan_snapshots.parquet").exists(),
                                reason="Study 2 data not generated (python -m simulator.run)")


@pytest.fixture(scope="module")
def snaps():
    return D.load_snapshots()


def test_deployment_split_leaves_a_full_outcome_window_before_test(snaps):
    for y, (tr, va, te) in S.rolling_backtest(snaps).items():
        S.assert_no_label_overlap(snaps, tr, te)
        S.assert_no_label_overlap(snaps, va, te)
        assert snaps.loc[tr, "year"].max() == y - 3 and (snaps.loc[va, "year"] == y - 2).all()


def test_random_split_keeps_customers_apart(snaps):
    tr, va, te = S.random_grouped_split(snaps, D.TARGET)
    sets = [set(snaps.customer_id[m]) for m in (tr, va, te)]
    assert not (sets[0] & sets[1]) and not (sets[0] & sets[2]) and not (sets[1] & sets[2])
    assert abs(te.mean() - 0.15) < 0.03


def test_relative_macro_uses_only_the_past():
    nat = D.national_macro_features()
    m = pd.read_csv(D.DATA / "macro_national_monthly.csv").set_index("period")
    m.index = pd.PeriodIndex(m.index, freq="M")
    p = pd.Period("2022-07", "M")
    past = m.ccpi_yoy_pct.loc[p - 36:p - 1]
    expected = (m.ccpi_yoy_pct.loc[p] - past.mean()) / past.std()
    assert nat.loc[p, "ccpi_yoy_pct_rel36"] == pytest.approx(np.clip(expected, -5, 5))


def test_macro_join_matches_period_and_district(snaps):
    row = snaps.iloc[123]
    env = pd.read_csv(D.DATA / "environment_monthly.csv", usecols=["period", "district", "rainfall_z", "awpr_pct"])
    e = env[(env.period == row.observation_period) & (env.district == row.district)].iloc[0]
    assert row.rainfall_z == pytest.approx(e.rainfall_z) and row.awpr_pct == pytest.approx(e.awpr_pct)


def test_features_exclude_simulator_internals_and_outcomes():
    banned = ("shock_", "exposure_", "sector_district_revenue_shock", "sector_cost_multiplier",
              "disaster_damage_probability", "oracle", "outcome_12m", "months_to_default", "default_")
    for fs in D.FEATURE_SETS:
        for form in D.MACRO_FORMS:
            for c in D.columns(fs, form):
                assert not c.startswith(banned), c


def test_relief_flags_follow_the_cbsl_schedule():
    from src.study2.survival import relief_flags
    gen, sec = relief_flags(["2019-06", "2020-06", "2024-06"], np.array(["Tourism and Hospitality", "Retail Trade", "Retail Trade"]))
    assert list(gen) == [0, 1, 0] and list(sec) == [1, 0, 0]


def test_every_model_family_fits_and_returns_probabilities(snaps):
    from src.study2 import models as M
    sub = snaps[snaps.year <= 2017].sample(6000, random_state=0).reset_index(drop=True)
    yy = sub[D.TARGET].to_numpy()
    cols = D.columns("S2_behavioural", "change")
    fast = {"Random Forest": {"n_estimators": 30}, "XGBoost": {"n_estimators": 30}, "LightGBM": {"n_estimators": 30},
            "CatBoost": {"iterations": 30}, "Monotone LightGBM": {"n_estimators": 30}, "EBM": {"outer_bags": 1, "interactions": 0},
            "Two-stage": {"stage1": {"n_estimators": 30}},
            "Stacking": {"bases": {"Logistic Regression": {}, "LightGBM": {"n_estimators": 30}}}}
    for fam in M.STUDY1 + M.NEW:
        m = M.Study2Model(fam, cols, fast.get(fam, {}), macro_cols=D.MACRO_FORMS["change"]).fit(sub, yy, groups=sub.customer_id.to_numpy())
        p = M.predict_pd(m, sub.head(200))
        assert p.shape == (200,) and np.all((p >= 0) & (p <= 1)), fam
