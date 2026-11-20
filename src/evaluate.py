"""Credit-risk evaluation: discrimination, statistical comparison, thresholds and risk tiers."""
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import (
    average_precision_score, brier_score_loss, confusion_matrix, f1_score,
    precision_recall_curve, precision_score, recall_score, roc_auc_score, roc_curve,
)

RISK_TIER_BINS = [0.0, 0.05, 0.15, 0.35, np.inf]
RISK_TIER_LABELS = ["Low (<5%)", "Watch (5-15%)", "High (15-35%)", "Critical (>=35%)"]


def ks_statistic(y, p):
    """Kolmogorov-Smirnov statistic: max separation of the two class CDFs (= max TPR - FPR)."""
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def gini(y, p):
    return 2 * roc_auc_score(y, p) - 1


def core_metrics(y, p):
    return {
        "ROC-AUC": roc_auc_score(y, p),
        "PR-AUC": average_precision_score(y, p),
        "Brier": brier_score_loss(y, p),
        "Gini": gini(y, p),
        "KS": ks_statistic(y, p),
    }


def threshold_for_recall(y, p, target_recall=0.75):
    """Largest threshold t such that predicting p >= t gives recall >= target.

    Choose this on validation data and apply it unchanged to test.
    """
    _, recall, thresholds = precision_recall_curve(y, p)
    ok = thresholds[recall[:-1] >= target_recall]
    if len(ok) == 0:
        raise ValueError("No threshold reaches the target recall")
    t = float(ok.max())
    assert recall_score(y, (p >= t).astype(int)) >= target_recall
    return t


def classification_at(y, p, threshold):
    pred = (np.asarray(p) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "threshold": threshold, "TN": tn, "FP": fp, "FN": fn, "TP": tp,
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "flag_rate": pred.mean(),
    }


def precision_at_recall(y, p, target_recall=0.75):
    precision, recall, _ = precision_recall_curve(y, p)
    return float(precision[recall >= target_recall].max())


def bootstrap_ci(y, p, metric, n_boot=1000, alpha=0.05, seed=42):
    """Percentile bootstrap CI for any metric(y, p)."""
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        stats.append(metric(y[idx], p[idx]))
    lo, hi = np.percentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def paired_bootstrap_diff(y, p1, p2, metric, n_boot=1000, alpha=0.05, seed=42):
    """CI for metric(p1) - metric(p2) on the same resampled rows."""
    y, p1, p2 = np.asarray(y), np.asarray(p1), np.asarray(p2)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        diffs.append(metric(y[idx], p1[idx]) - metric(y[idx], p2[idx]))
    lo, hi = np.percentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(np.mean(diffs)), float(lo), float(hi)


# ---------------------------------------------------------------- DeLong test
def _midrank(x):
    order = np.argsort(x)
    z = x[order]
    n = len(x)
    t = np.zeros(n)
    i = 0
    while i < n:
        j = i
        while j < n and z[j] == z[i]:
            j += 1
        t[i:j] = 0.5 * (i + j - 1)
        i = j
    out = np.empty(n)
    out[order] = t + 1
    return out


def _fast_delong(preds_sorted, m):
    """Sun & Xu (2014) fast DeLong. preds_sorted: (k, n) with the m positives first."""
    n = preds_sorted.shape[1] - m
    k = preds_sorted.shape[0]
    tx, ty, tz = np.empty((k, m)), np.empty((k, n)), np.empty((k, m + n))
    for r in range(k):
        tx[r] = _midrank(preds_sorted[r, :m])
        ty[r] = _midrank(preds_sorted[r, m:])
        tz[r] = _midrank(preds_sorted[r])
    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    cov = np.cov(v01) / m + np.cov(v10) / n
    return aucs, cov


def delong_test(y, p1, p2):
    """Two-sided DeLong test for two correlated ROC-AUCs on the same rows."""
    y = np.asarray(y)
    order = np.argsort(-y, kind="stable")  # positives first
    m = int(y.sum())
    preds = np.vstack([np.asarray(p1), np.asarray(p2)])[:, order]
    aucs, cov = _fast_delong(preds, m)
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    z = (aucs[0] - aucs[1]) / np.sqrt(var) if var > 0 else 0.0
    return {"auc_1": aucs[0], "auc_2": aucs[1], "diff": aucs[0] - aucs[1],
            "z": float(z), "p_value": float(2 * norm.sf(abs(z)))}


# ---------------------------------------------------------------- risk tiers
def assign_risk_tiers(p):
    """Low <5%, Watch 5-15%, High 15-35%, Critical >=35%. Every PD in [0, 1] gets a tier."""
    return pd.cut(np.asarray(p), bins=RISK_TIER_BINS, labels=RISK_TIER_LABELS, right=False)


def tier_table(y, p):
    df = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p), "tier": assign_risk_tiers(p)})
    assert df["tier"].notna().all(), "every borrower must receive a tier"
    t = df.groupby("tier", observed=False).agg(
        borrowers=("y", "size"), defaults=("y", "sum"),
        observed_rate=("y", "mean"), mean_pd=("p", "mean"),
    ).reset_index()
    t["portfolio_share"] = t["borrowers"] / len(df)
    t["share_of_defaults"] = t["defaults"] / df["y"].sum()
    return t
