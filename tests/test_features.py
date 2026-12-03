import pandas as pd

from src.features import (
    FEATURE_SETS, SENSITIVITY_FEATURES, align_categories, columns_for, select_columns, source_feature,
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
