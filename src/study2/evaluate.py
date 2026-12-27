"""Study 2 evaluation additions: calibration over time, distance to the oracle ceiling, group fairness."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from src.evaluate import core_metrics


class PlattCalibrator:
    """Logistic recalibration of a model's logit, fitted on validation data."""

    def fit(self, p, y):
        self.lr_ = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(p)[:, None], y)
        return self

    def transform(self, p):
        return self.lr_.predict_proba(_logit(p)[:, None])[:, 1]


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def expected_calibration_error(y, p, bins=10):
    """Mean |observed - predicted| over equal-count bins, weighted by bin size."""
    y, p = np.asarray(y), np.asarray(p)
    q = pd.qcut(p, bins, labels=False, duplicates="drop")
    df = pd.DataFrame({"y": y, "p": p, "q": q}).groupby("q").agg(y=("y", "mean"), p=("p", "mean"), n=("y", "size"))
    return float((df.n * (df.y - df.p).abs()).sum() / df.n.sum())


def by_group(y, p, groups, oracle=None):
    """Discrimination and calibration-in-the-large per group (year, sector, province...)."""
    df = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p), "g": np.asarray(groups)})
    if oracle is not None:
        df["o"] = np.asarray(oracle)
    rows = []
    for g, d in df.groupby("g"):
        r = {"group": g, "n": len(d), "default_rate": d.y.mean(), "mean_pd": d.p.mean()}
        if d.y.nunique() == 2:
            r["ROC-AUC"] = roc_auc_score(d.y, d.p)
            r["PR-AUC"] = average_precision_score(d.y, d.p)
            if oracle is not None:
                r["oracle ROC-AUC"] = roc_auc_score(d.y, d.o)
        rows.append(r)
    out = pd.DataFrame(rows)
    out["pd_minus_rate"] = out.mean_pd - out.default_rate
    return out


def share_of_ceiling(y, p, oracle):
    """How much of the attainable discrimination a model captures: (AUC - 0.5) / (oracle AUC - 0.5),
    and the PR-AUC analogue measured above the base rate."""
    y = np.asarray(y)
    base = y.mean()
    auc_m, auc_o = roc_auc_score(y, p), roc_auc_score(y, oracle)
    pr_m, pr_o = average_precision_score(y, p), average_precision_score(y, oracle)
    return {"ROC share of ceiling": (auc_m - 0.5) / (auc_o - 0.5), "PR share of ceiling": (pr_m - base) / (pr_o - base)}


def full_report(y, p, oracle=None):
    r = core_metrics(y, p)
    r["ECE"] = expected_calibration_error(y, p)
    r["mean PD"] = float(np.mean(p))
    r["default rate"] = float(np.mean(y))
    if oracle is not None:
        r.update(share_of_ceiling(y, p, oracle))
    return r


def fairness_at_threshold(y, p, groups, threshold):
    """Flag rate, true-positive rate (equal opportunity) and false-positive rate per group at one cut-off."""
    df = pd.DataFrame({"y": np.asarray(y), "flag": (np.asarray(p) >= threshold).astype(int), "g": np.asarray(groups)})
    rows = []
    for g, d in df.groupby("g"):
        pos, neg = d[d.y == 1], d[d.y == 0]
        rows.append({"group": g, "n": len(d), "default_rate": d.y.mean(), "flag_rate": d.flag.mean(),
                     "TPR": pos.flag.mean() if len(pos) else np.nan, "FPR": neg.flag.mean() if len(neg) else np.nan})
    return pd.DataFrame(rows)



def _cluster_samples(clusters, n_boot, seed):
    """Yield row indices for each bootstrap sample of whole customers."""
    codes, inv = np.unique(np.asarray(clusters), return_inverse=True)
    rows_of = np.argsort(inv, kind="stable")
    starts = np.r_[0, np.cumsum(np.bincount(inv))]
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        pick = rng.integers(0, len(codes), len(codes))
        yield np.concatenate([rows_of[starts[c]:starts[c + 1]] for c in pick])


def cluster_bootstrap_diff(y, p1, p2, metric, clusters, n_boot=500, alpha=0.05, seed=42):
    """CI for metric(p1) - metric(p2), resampling whole customers (snapshots of one customer are correlated)."""
    y, p1, p2 = map(np.asarray, (y, p1, p2))
    diffs = [metric(y[i], p1[i]) - metric(y[i], p2[i]) for i in _cluster_samples(clusters, n_boot, seed)
             if y[i].min() != y[i].max()]
    lo, hi = np.percentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(np.mean(diffs)), float(lo), float(hi)


def cluster_bootstrap_ci(y, p, metric, clusters, n_boot=500, alpha=0.05, seed=42):
    y, p = np.asarray(y), np.asarray(p)
    stats = [metric(y[i], p[i]) for i in _cluster_samples(clusters, n_boot, seed) if y[i].min() != y[i].max()]
    lo, hi = np.percentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)
