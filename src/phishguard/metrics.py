"""Evaluation metrics used in the paper tables."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve, precision_recall_curve)


def ece(y: np.ndarray, p: np.ndarray, bins: int = 15) -> float:
    """Expected calibration error with equal-width bins."""
    edges = np.linspace(0, 1, bins + 1)
    ids = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    out = 0.0
    for b in range(bins):
        m = ids == b
        if m.any():
            out += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(out)


def tpr_at_fpr(y: np.ndarray, p: np.ndarray, fpr_target: float) -> float:
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.interp(fpr_target, fpr, tpr))


def summarize(y: np.ndarray, p: np.ndarray, threshold: float = 0.5) -> dict:
    y = np.asarray(y)
    if len(set(y.tolist())) < 2:
        return {"n": int(len(y)), "note": "single-class set: ranking metrics undefined"}
    pred = (p >= threshold).astype(int)
    neg = y == 0
    return {
        "n": int(len(y)), "phish_share": round(float(y.mean()), 4),
        "roc_auc": round(float(roc_auc_score(y, p)), 5),
        "pr_auc": round(float(average_precision_score(y, p)), 5),
        "precision": round(float(precision_score(y, pred, zero_division=0)), 5),
        "recall": round(float(recall_score(y, pred, zero_division=0)), 5),
        "f1": round(float(f1_score(y, pred, zero_division=0)), 5),
        "fpr": round(float(((pred == 1) & neg).sum() / max(neg.sum(), 1)), 5),
        "tpr_at_fpr_1pct": round(tpr_at_fpr(y, p, 0.01), 5),
        "tpr_at_fpr_0.1pct": round(tpr_at_fpr(y, p, 0.001), 5),
        "ece": round(ece(y, p), 5), "brier": round(float(brier_score_loss(y, p)), 5),
    }


def curves(y: np.ndarray, p: np.ndarray, points: int = 200) -> dict:
    fpr, tpr, _ = roc_curve(y, p)
    pr, rc, _ = precision_recall_curve(y, p)
    sel = lambda a: a[np.linspace(0, len(a) - 1, min(points, len(a))).astype(int)].round(5).tolist()
    bins = np.linspace(0, 1, 11)
    ids = np.clip(np.digitize(p, bins) - 1, 0, 9)
    cal = [{"mean_pred": round(float(p[ids == b].mean()), 4), "frac_pos": round(float(y[ids == b].mean()), 4),
            "n": int((ids == b).sum())} for b in range(10) if (ids == b).any()]
    return {"roc": {"fpr": sel(fpr), "tpr": sel(tpr)}, "pr": {"precision": sel(pr), "recall": sel(rc)}, "calibration": cal}
