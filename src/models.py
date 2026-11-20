"""Model construction, fitting and grouped-CV hyperparameter tuning.

No model is early-stopped on the validation set: the number of trees is a tuned
hyperparameter chosen by grouped cross-validation inside the training data, so the
validation set is used only for model selection and probability calibration.
"""
import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostClassifier
from imblearn.over_sampling import SMOTE, SMOTENC
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold
from xgboost import XGBClassifier

SEED = 42
MODEL_NAMES = ["Logistic Regression", "Random Forest", "XGBoost", "LightGBM", "CatBoost"]

DEFAULTS = {
    "Logistic Regression": dict(C=1.0, max_iter=5000, random_state=SEED),
    "Random Forest": dict(n_estimators=300, max_depth=8, n_jobs=-1, random_state=SEED),
    "XGBoost": dict(n_estimators=300, learning_rate=0.05, max_depth=5, enable_categorical=True,
                    tree_method="hist", eval_metric="logloss", n_jobs=-1, random_state=SEED),
    "LightGBM": dict(n_estimators=300, learning_rate=0.05, max_depth=5, verbose=-1,
                     n_jobs=-1, random_state=SEED),
    "CatBoost": dict(iterations=300, learning_rate=0.05, depth=5, verbose=0,
                     allow_writing_files=False, random_seed=SEED),
}


def build_model(name, params=None, imbalance="none", pos_weight=None):
    """imbalance: 'none' or 'weights' (class weighting). SMOTE is applied to the data, see resample()."""
    p = {**DEFAULTS[name], **(params or {})}
    weighted = imbalance == "weights"
    if name == "Logistic Regression":
        return LogisticRegression(class_weight="balanced" if weighted else None, **p)
    if name == "Random Forest":
        return RandomForestClassifier(class_weight="balanced" if weighted else None, **p)
    if name == "XGBoost":
        return XGBClassifier(scale_pos_weight=pos_weight if weighted else 1.0, **p)
    if name == "LightGBM":
        return LGBMClassifier(scale_pos_weight=pos_weight if weighted else 1.0, **p)
    if name == "CatBoost":
        return CatBoostClassifier(auto_class_weights="Balanced" if weighted else None, **p)
    raise KeyError(name)


def fit_model(model, X, y):
    if isinstance(model, CatBoostClassifier):
        cat_features = [c for c in X.columns if str(X[c].dtype) == "category"]
        return model.fit(X, y, cat_features=cat_features)
    return model.fit(X, y)


def predict_pd(model, X):
    return model.predict_proba(X)[:, 1]


def resample_smote(X, y, seed=SEED):
    """SMOTE on numeric-only frames, SMOTENC when categorical columns are present.

    Keeps each model on its own input track, so the SMOTE arm differs from the
    other arms only in the resampling.
    """
    cat_cols = [c for c in X.columns if str(X[c].dtype) == "category"]
    if not cat_cols:
        return SMOTE(random_state=seed).fit_resample(X, y)
    X_obj = X.copy()
    for c in cat_cols:
        X_obj[c] = X_obj[c].astype(str)
    Xr, yr = SMOTENC(categorical_features=cat_cols, random_state=seed).fit_resample(X_obj, y)
    for c in cat_cols:  # restore the exact category lists shared with validation/test
        Xr[c] = pd.Categorical(Xr[c].astype(str), categories=X[c].cat.categories)
    return Xr, yr


# ------------------------------------------------------------------ tuning
def suggest_params(trial, name):
    if name == "Logistic Regression":
        return {"C": trial.suggest_float("C", 1e-3, 10.0, log=True)}
    if name == "Random Forest":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 200, 600, step=100),
            "max_depth": trial.suggest_int("max_depth", 4, 14),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", 0.3, 0.5]),
        }
    if name == "XGBoost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 800, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 7),
            "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 20.0, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 20.0, log=True),
        }
    if name == "LightGBM":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 800, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "num_leaves": trial.suggest_int("num_leaves", 7, 63),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 100),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 20.0, log=True),
        }
    if name == "CatBoost":
        return {
            "iterations": trial.suggest_int("iterations", 200, 600, step=100),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
            "depth": trial.suggest_int("depth", 3, 7),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 20.0, log=True),
        }
    raise KeyError(name)


def cv_pr_auc(name, params, X, y, groups, n_splits=3, seed=SEED):
    """Mean PR-AUC over grouped, stratified folds of the training data."""
    y = np.asarray(y)
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    scores = []
    for tr, te in cv.split(X, y, groups):
        m = fit_model(build_model(name, params), X.iloc[tr], y[tr])
        scores.append(average_precision_score(y[te], predict_pd(m, X.iloc[te])))
    return float(np.mean(scores))


def tune(name, X, y, groups, n_trials=25, n_splits=3, seed=SEED):
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.enqueue_trial(_fixed_defaults(name))  # trial 0 = untuned defaults, so tuned >= default on CV
    study.optimize(lambda t: cv_pr_auc(name, suggest_params(t, name), X, y, groups, n_splits, seed),
                   n_trials=n_trials)
    best = suggest_params(optuna.trial.FixedTrial(study.best_params), name)
    return best, study


def _fixed_defaults(name):
    """A complete parameter dict so FixedTrial can evaluate the search space at the defaults."""
    base = {
        "Logistic Regression": {"C": 1.0},
        "Random Forest": {"n_estimators": 300, "max_depth": 8, "min_samples_leaf": 1, "max_features": "sqrt"},
        "XGBoost": {"n_estimators": 300, "learning_rate": 0.05, "max_depth": 5, "min_child_weight": 1.0,
                    "subsample": 1.0, "colsample_bytree": 1.0, "reg_lambda": 1.0},
        "LightGBM": {"n_estimators": 300, "learning_rate": 0.05, "max_depth": 5, "num_leaves": 31,
                     "min_child_samples": 20, "subsample": 1.0, "colsample_bytree": 1.0, "reg_lambda": 0.1},
        "CatBoost": {"iterations": 300, "learning_rate": 0.05, "depth": 5, "l2_leaf_reg": 3.0},
    }
    return base[name]
