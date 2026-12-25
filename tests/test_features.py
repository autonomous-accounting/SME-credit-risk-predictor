import numpy as np
import pandas as pd
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant

from src.features import (
    FEATURE_SETS, LINEAR_EXCLUDE, SENSITIVITY_FEATURES, VIF_EXCLUDE, align_categories, columns_for,
    prune_by_vif, select_columns, source_feature, vif,
)

ENCODED_COLUMNS = [
    "num__loan_term_months", "num__loan_amount_lkr_mn", "num__repayment_score_12m",
    "num__repayment_score_m12_latest", "ohe__loan_type_Term Loan", "ohe__collateral_type_Unsecured",
    "num__collateral_value_lkr_mn", "tgt__province", "tgt__district", "num__lending_rate_pct",
    "num__restructuring_flag",
]


def test_source_feature_collapses_one_hot_levels():
    assert source_feature("ohe__loan_type_Term Loan") == "loan_type"
    assert source_feature("ohe__collateral_type_Unsecured") == "collateral_type"
    assert source_feature("num__loan_term_months") == "loan_term_months"


def test_selection_is_exact_not_substring():
    # 'loan_type' must not pull in 'loan_term_months'; 'repayment_score_12m' must not pull in m12_latest
    selected = select_columns(ENCODED_COLUMNS, ["loan_type", "repayment_score_12m"])
    assert selected == ["num__repayment_score_12m", "ohe__loan_type_Term Loan"]


def test_feature_sets_are_cumulative():
    fs1, fs2, fs3 = (set(FEATURE_SETS[k]) for k in ("FS1_Baseline", "FS2_Behavioral", "FS3_Macro"))
    assert fs1 < fs2 < fs3


def test_macro_columns_only_enter_at_fs3():
    assert "num__lending_rate_pct" not in columns_for("CatBoost", ENCODED_COLUMNS, "FS2_Behavioral")
    assert "num__lending_rate_pct" in columns_for("CatBoost", ENCODED_COLUMNS, "FS3_Macro")


def test_linear_model_drops_redundant_columns_but_trees_keep_them():
    lr = columns_for("Logistic Regression", ENCODED_COLUMNS, "FS3_Macro")
    rf = columns_for("Random Forest", ENCODED_COLUMNS, "FS3_Macro")
    assert "tgt__province" not in lr and "tgt__district" in lr          # province is determined by district
    assert "num__repayment_score_12m" not in lr                         # mean of the monthly scores
    assert "tgt__province" in rf and "num__repayment_score_12m" in rf


def _collinear_frame(n=500, seed=0):
    rng = np.random.default_rng(seed)
    a, b, c = rng.normal(size=(3, n))
    return pd.DataFrame({
        "num__a": a, "num__b": b, "num__c": c,
        "num__a_plus_b": a + b + rng.normal(scale=0.05, size=n),   # near-duplicate of a + b
    })


def test_vif_matches_statsmodels():
    frame = _collinear_frame()
    X = add_constant(frame)
    expected = [variance_inflation_factor(X.values, i) for i in range(1, X.shape[1])]
    assert np.allclose(vif(frame).to_numpy(), expected, rtol=1e-6)


def test_prune_by_vif_removes_one_redundant_feature_and_stops():
    dropped, remaining = prune_by_vif(_collinear_frame())
    assert len(dropped) == 1 and dropped[0][1] >= 10
    assert remaining.shape[1] == 3 and vif(remaining).max() < 10
    assert "num__c" in remaining                                    # independent column is never touched


def test_prune_by_vif_drops_all_levels_of_a_feature_together():
    rng = np.random.default_rng(1)
    level = rng.integers(0, 3, size=600)
    frame = pd.DataFrame({
        "ohe__loan_type_A": (level == 0).astype(float), "ohe__loan_type_B": (level == 1).astype(float),
        "num__x": rng.normal(size=600),
    })
    frame["num__type_score"] = 2 * frame["ohe__loan_type_A"] - frame["ohe__loan_type_B"] + rng.normal(scale=0.01, size=600)
    dropped, remaining = prune_by_vif(frame)
    kept = {source_feature(c) for c in remaining.columns}
    assert all(f not in kept for f, _ in dropped)                   # no feature left half-dropped
    assert "x" in kept


def test_vif_exclusions_apply_only_to_the_linear_model():
    assert VIF_EXCLUDE <= LINEAR_EXCLUDE
    cols = ["num__loan_amount_lkr_mn", "num__loan_term_months"]
    assert "num__loan_amount_lkr_mn" not in columns_for("Logistic Regression", cols, "FS1_Baseline")
    assert "num__loan_amount_lkr_mn" in columns_for("Random Forest", cols, "FS1_Baseline")


def test_align_categories_gives_identical_codes_across_splits():
    train = pd.DataFrame({"sector": ["Tea", "Gems"]})
    test = pd.DataFrame({"sector": ["Gems", "Tourism"]})       # 'Tourism' unseen in train
    train_a, test_a = align_categories(train, test)
    assert list(train_a["sector"].cat.categories) == list(test_a["sector"].cat.categories)
    assert train_a["sector"].cat.codes[1] == test_a["sector"].cat.codes[0]   # 'Gems' -> same code


def test_restructuring_flag_is_only_used_when_added_explicitly():
    for fs in FEATURE_SETS:
        assert "restructuring_flag" not in FEATURE_SETS[fs]
        assert "num__restructuring_flag" not in columns_for("CatBoost", ENCODED_COLUMNS, fs)
    assert "num__restructuring_flag" in columns_for("CatBoost", ENCODED_COLUMNS, "FS3_Macro", extra=SENSITIVITY_FEATURES)
