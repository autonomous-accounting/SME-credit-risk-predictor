"""Study 2 model zoo: one interface (fit on a DataFrame, predict_proba) for every model.

Study 1 families (logistic regression, random forest, XGBoost, LightGBM, CatBoost) reuse src.models.
New families:
  Scorecard        WoE-binned logistic regression with points scaling (optbinning), the bank standard
  EBM              Explainable Boosting Machine: additive shape functions plus a few pairwise interactions
  Monotone LGBM    LightGBM constrained to sensible directions on risk drivers
  Monotone XGB     XGBoost with the same constraints
  Two-stage        borrower score (LightGBM without macro, cross-fitted) + logistic macro overlay
  Stacking         logistic meta-model on cross-fitted logits of several base models
"""
import numpy as np
import pandas as pd
from interpret.glassbox import ExplainableBoostingClassifier
from lightgbm import LGBMClassifier
from optbinning import BinningProcess, Scorecard
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import models as s1
from . import data as D

SEED = 42
STUDY1 = ["Logistic Regression", "Random Forest", "XGBoost", "LightGBM", "CatBoost"]
NEW = ["Scorecard", "EBM", "Monotone LightGBM", "Monotone XGBoost", "Two-stage", "Stacking"]
NATIVE = {"LightGBM", "CatBoost", "EBM", "Monotone LightGBM"}   # take pandas categories and NaN directly

# Direction of risk for monotone constraints: +1 risk rises with the feature, -1 risk falls.
INCREASING = ["missed_payments_12m", "max_days_past_due_12m", "avg_days_past_due_12m", "days_past_due_at_snapshot",
              "previous_default_flag", "debt_to_income_ratio", "loan_to_value_ratio", "restructured_flag",
              "existing_loans_count", "installment_to_revenue", "repayment_score_volatility_12m"]
DECREASING = ["crib_score", "debt_service_coverage_ratio", "current_ratio", "repayment_score_12m",
              "repayment_score_last_3m", "account_turnover_score", "net_profit_margin_pct", *D.REPAYMENT_MONTHS]


def direction(col):
    return 1 if col in INCREASING else -1 if col in DECREASING else 0


def encoded_preprocessor(cols):
    cat = [c for c in cols if c in D.CATEGORICAL]
    num = [c for c in cols if c not in D.CATEGORICAL]
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)), ("sc", StandardScaler())]), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=50, sparse_output=False), cat),
    ], verbose_feature_names_out=False)


def native_frame(X, cols):
    X = X[cols].copy()
    for c in cols:
        if c in D.CATEGORICAL:
            X[c] = X[c].astype("category")
    return X


class Study2Model(BaseEstimator, ClassifierMixin):
    """Wraps any family behind fit(X, y, groups=None) / predict_proba(X) on raw Study 2 frames."""

    def __init__(self, family, cols, params=None, macro_cols=None):
        self.family, self.cols, self.params, self.macro_cols = family, cols, params, macro_cols

    # ------------------------------------------------------------------ fit
    def fit(self, X, y, groups=None, sample_weight=None):
        y = np.asarray(y)
        if sample_weight is not None and self.family != "LightGBM":
            raise NotImplementedError("sample weights are only wired for LightGBM")
        p = dict(self.params or {})
        f = self.family
        if f in ("Logistic Regression", "Random Forest", "XGBoost"):
            self.model_ = Pipeline([("prep", encoded_preprocessor(self.cols)), ("clf", s1.build_model(f, p))])
            self.model_.fit(X[self.cols], y)
        elif f == "Monotone XGBoost":  # scaling keeps each column's direction; dummies and missing flags stay free
            prep = encoded_preprocessor(self.cols).fit(X[self.cols])
            mono = tuple(direction(c) for c in prep.get_feature_names_out())
            clf = s1.build_model("XGBoost", {**p, "monotone_constraints": mono})
            self.model_ = Pipeline([("prep", prep), ("clf", clf.fit(prep.transform(X[self.cols]), y))])
        elif f == "LightGBM":
            Xn = native_frame(X, self.cols)
            self.categories_ = {c: Xn[c].cat.categories for c in Xn if str(Xn[c].dtype) == "category"}
            self.model_ = s1.build_model(f, p).fit(Xn, y, sample_weight=sample_weight)
        elif f == "CatBoost":
            Xn = native_frame(X, self.cols)
            self.categories_ = {c: Xn[c].cat.categories for c in Xn if str(Xn[c].dtype) == "category"}
            self.model_ = s1.fit_model(s1.build_model(f, p), Xn, y)
        elif f == "Monotone LightGBM":
            Xn = native_frame(X, self.cols)
            self.categories_ = {c: Xn[c].cat.categories for c in Xn if str(Xn[c].dtype) == "category"}
            mono = [direction(c) for c in self.cols]
            self.model_ = s1.build_model("LightGBM", {**p, "monotone_constraints": mono, "monotone_constraints_method": "advanced"})
            self.model_.fit(Xn, y)
        elif f == "EBM":
            Xn = X[self.cols].copy()
            for c in self.cols:
                if c in D.CATEGORICAL:
                    Xn[c] = Xn[c].astype(str)
            self.model_ = ExplainableBoostingClassifier(random_state=SEED, n_jobs=-1, **{"interactions": 10, **p})
            self.model_.fit(Xn, y)
        elif f == "Scorecard":
            Xs = X[self.cols].copy()
            for c in self.cols:
                if c in D.CATEGORICAL:
                    Xs[c] = Xs[c].astype(str)
            bp = BinningProcess(variable_names=self.cols, categorical_variables=[c for c in self.cols if c in D.CATEGORICAL],
                                selection_criteria={"iv": {"min": 0.02}}, max_n_prebins=20, min_prebin_size=0.02)
            self.model_ = Scorecard(binning_process=bp, estimator=LogisticRegression(C=p.get("C", 1.0), max_iter=2000),
                                    scaling_method="pdo_odds", scaling_method_params={"pdo": 20, "odds": 50, "scorecard_points": 600},
                                    reverse_scorecard=True)
            self.model_.fit(Xs, y)
        elif f == "Two-stage":
            self._fit_two_stage(X, y, groups, p)
        elif f == "Stacking":
            self._fit_stacking(X, y, groups, p)
        else:
            raise KeyError(f)
        return self

    # ------------------------------------------------------------------ predict
    def _prep(self, X):
        if self.family == "CatBoost":  # CatBoost hashes strings, so unseen categories are fine
            Xn = X[self.cols].copy()
            for c in self.categories_:
                Xn[c] = Xn[c].astype(str).astype("category")
            return Xn
        if self.family in ("LightGBM", "Monotone LightGBM"):  # unseen categories become missing
            Xn = native_frame(X, self.cols)
            for c, cats in self.categories_.items():
                Xn[c] = pd.Categorical(Xn[c].astype(str), categories=cats)
            return Xn
        if self.family in ("EBM", "Scorecard"):
            Xn = X[self.cols].copy()
            for c in self.cols:
                if c in D.CATEGORICAL:
                    Xn[c] = Xn[c].astype(str)
            return Xn
        return X[self.cols]

    def predict_proba(self, X):
        if self.family == "Two-stage":
            return self._predict_two_stage(X)
        if self.family == "Stacking":
            return self._predict_stacking(X)
        p = self.model_.predict_proba(self._prep(X))
        return p

    # ------------------------------------------------------------------ two-stage
    def _fit_two_stage(self, X, y, groups, p):
        """Stage 1: borrower score from bank data only (cross-fitted). Stage 2: logistic regression of the
        outcome on that score plus clipped macro features, so the macro effect is a small, stable overlay."""
        borrower_cols = [c for c in self.cols if c not in (self.macro_cols or [])]
        self.stage1_ = Study2Model("LightGBM", borrower_cols, p.get("stage1"))
        oof = _cross_fit_logit(self.stage1_, X, y, groups)
        self.stage1_.fit(X, y)
        M = X[self.macro_cols].astype(float)
        self.lo_, self.hi_ = M.quantile(0.01), M.quantile(0.99)
        self.stage2_ = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                                 ("lr", LogisticRegression(C=p.get("C", 0.1), max_iter=2000))])
        self.stage2_.fit(self._stage2_frame(oof, M), y)

    def _stage2_frame(self, logit, M):
        Mc = M.clip(self.lo_, self.hi_, axis=1)
        return np.column_stack([logit, Mc.to_numpy()])

    def _predict_two_stage(self, X):
        logit = _logit(self.stage1_.predict_proba(X)[:, 1])
        return self.stage2_.predict_proba(self._stage2_frame(logit, X[self.macro_cols].astype(float)))

    # ------------------------------------------------------------------ stacking
    def _fit_stacking(self, X, y, groups, p):
        self.bases_ = [Study2Model(f, self.cols, prm) for f, prm in p["bases"].items()]
        oof = np.column_stack([_cross_fit_logit(b, X, y, groups) for b in self.bases_])
        for b in self.bases_:
            b.fit(X, y)
        self.meta_ = LogisticRegression(C=1.0, max_iter=2000).fit(oof, y)

    def _predict_stacking(self, X):
        z = np.column_stack([_logit(b.predict_proba(X)[:, 1]) for b in self.bases_])
        return self.meta_.predict_proba(z)


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _cross_fit_logit(model, X, y, groups, k=3):
    oof = np.zeros(len(X))
    for tr, te in GroupKFold(n_splits=k).split(X, y, groups):
        m = clone(model).fit(X.iloc[tr], y[tr])
        oof[te] = _logit(m.predict_proba(X.iloc[te])[:, 1])
    return oof


def predict_pd(model, X):
    return model.predict_proba(X)[:, 1]


def contributions(model, X):
    """Exact TreeSHAP contributions (log-odds) per input column, from the boosting library itself.

    Supports XGBoost (encoded pipeline) and LightGBM / monotone LightGBM (native frames). Columns follow
    contribution_names(model). The bias term is dropped.
    """
    f = model.family
    if f in ("XGBoost", "Monotone XGBoost"):
        import xgboost as xgb
        Z = model.model_.named_steps["prep"].transform(X[model.cols])
        booster = model.model_.named_steps["clf"].get_booster()
        return booster.predict(xgb.DMatrix(Z), pred_contribs=True)[:, :-1]
    if f in ("LightGBM", "Monotone LightGBM"):
        return model.model_.predict(model._prep(X), pred_contrib=True)[:, :-1]
    raise NotImplementedError(f"contributions not wired for {f}")


def contribution_names(model):
    if model.family in ("XGBoost", "Monotone XGBoost"):
        return list(model.model_.named_steps["prep"].get_feature_names_out())
    return list(model.cols)
