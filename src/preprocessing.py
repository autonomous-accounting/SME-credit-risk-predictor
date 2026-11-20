"""Dual-track preprocessing: domain imputation plus the two ColumnTransformers.

Track A (encoded): for Logistic Regression and Random Forest.
    numeric -> median impute + standard scale
    ordinal -> Low/Medium/High/Very High mapped to 0-3
    one-hot -> first level dropped (avoids the dummy-variable trap in the linear model)
    target  -> cross-fitted TargetEncoder (a row's own label never shapes its training encoding)

Track B (native): for XGBoost, LightGBM and CatBoost.
    numeric -> median impute (no scaling)
    ordinal -> same mapping as Track A
    categorical -> passed through as raw text

Both transformers must be fitted on training data only, then applied to validation and test.
"""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, TargetEncoder

from .data_prep import NO_DISASTER_LABEL, UNSECURED_LTV_SENTINEL

ORDINAL_COLS = [
    "sector_income_volatility", "sector_seasonality", "external_crisis_exposure",
    "natural_disaster_exposure", "export_dependency", "tourism_dependency", "import_dependency",
]
ORDINAL_LEVELS = ["Low", "Medium", "High", "Very High"]
ONE_HOT_COLS = ["loan_type", "collateral_type"]
TARGET_ENCODED_COLS = ["province", "district", "sme_sector", "sector_category", "natural_disaster_event"]

# Constants only: nothing here is learned from data, so it is safe before or after the split.
DOMAIN_FILL = {
    "collateral_type": "Unsecured",
    "loan_to_value_ratio": UNSECURED_LTV_SENTINEL,
    "natural_disaster_event": NO_DISASTER_LABEL,
}

SEED = 42


def apply_domain_imputation(X):
    """Return a copy with structurally missing values filled by their domain meaning."""
    if "collateral_type" in X and "loan_to_value_ratio" in X:
        # LTV is undefined exactly when there is no collateral
        assert (X["collateral_type"].isna() == X["loan_to_value_ratio"].isna()).all()
    X = X.copy()
    for col, value in DOMAIN_FILL.items():
        if col in X:
            X[col] = X[col].fillna(value)
    return X


def numeric_columns(X):
    return [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]


def _ordinal_pipeline():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(categories=[ORDINAL_LEVELS] * len(ORDINAL_COLS),
                                   handle_unknown="use_encoded_value", unknown_value=-1)),
    ])


def build_track_a(numeric_cols):
    return ColumnTransformer(transformers=[
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), numeric_cols),
        ("ord", _ordinal_pipeline(), ORDINAL_COLS),
        ("ohe", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False), ONE_HOT_COLS),
        ("tgt", TargetEncoder(target_type="binary", cv=5, shuffle=True, random_state=SEED), TARGET_ENCODED_COLS),
    ], remainder="drop").set_output(transform="pandas")


def build_track_b(numeric_cols):
    return ColumnTransformer(transformers=[
        ("num", SimpleImputer(strategy="median"), numeric_cols),
        ("ord", _ordinal_pipeline(), ORDINAL_COLS),
        ("cat", "passthrough", ONE_HOT_COLS + TARGET_ENCODED_COLS),
    ], remainder="drop").set_output(transform="pandas")


def fit_transform_tracks(X_train, y_train, X_val, X_test):
    """Impute, fit both tracks on training data, transform all three splits.

    Returns {"encoded": (train, val, test), "native": (train, val, test)}.
    """
    X_train, X_val, X_test = (apply_domain_imputation(X) for X in (X_train, X_val, X_test))
    numeric_cols = numeric_columns(X_train)
    out = {}
    for name, builder in (("encoded", build_track_a), ("native", build_track_b)):
        transformer = builder(numeric_cols)
        out[name] = (transformer.fit_transform(X_train, y_train),
                     transformer.transform(X_val),
                     transformer.transform(X_test))
    return out
