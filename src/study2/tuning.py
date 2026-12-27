"""Hyperparameter tuning for Study 2 models: Optuna, customer-grouped 3-fold CV on training data, PR-AUC.

Tuning happens once, on the crisis-split training window (2016-2019), and the chosen parameters are reused
in every later experiment, so no test year influences any hyperparameter.
"""
import numpy as np
import optuna
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold

from src import models as s1
from .models import Study2Model

SEED = 42
TRIALS = {"Logistic Regression": 20, "Random Forest": 15, "XGBoost": 25, "LightGBM": 25, "CatBoost": 12,
          "Monotone LightGBM": 20, "EBM": 6, "Scorecard": 6}


def suggest(trial, family):
    if family in s1.MODEL_NAMES:
        return s1.suggest_params(trial, family)
    if family == "Monotone LightGBM":
        return s1.suggest_params(trial, "LightGBM")
    if family == "EBM":
        return {"learning_rate": trial.suggest_float("learning_rate", 0.005, 0.05, log=True),
                "max_leaves": trial.suggest_int("max_leaves", 2, 4),
                "interactions": trial.suggest_int("interactions", 0, 15),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 2, 50, log=True),
                "outer_bags": 8}
    if family == "Scorecard":
        return {"C": trial.suggest_float("C", 1e-3, 10.0, log=True)}
    raise KeyError(family)


def defaults(family):
    if family in s1.MODEL_NAMES:
        return s1._fixed_defaults(family)
    return {"Monotone LightGBM": s1._fixed_defaults("LightGBM"),
            "EBM": {"learning_rate": 0.015, "max_leaves": 3, "interactions": 10, "min_samples_leaf": 4},
            "Scorecard": {"C": 1.0}}[family]


def cv_score(family, params, X, y, groups, cols, n_splits=3, seed=SEED):
    y = np.asarray(y)
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    scores = []
    for tr, te in cv.split(X, y, groups):
        m = Study2Model(family, cols, params).fit(X.iloc[tr], y[tr])
        scores.append(average_precision_score(y[te], m.predict_proba(X.iloc[te])[:, 1]))
    return float(np.mean(scores))


def tune(family, X, y, groups, cols, n_trials=None, seed=SEED):
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.enqueue_trial(defaults(family))
    study.optimize(lambda t: cv_score(family, suggest(t, family), X, y, groups, cols),
                   n_trials=n_trials or TRIALS[family])
    best = suggest(optuna.trial.FixedTrial({**defaults(family), **study.best_params}), family)
    return best, study
