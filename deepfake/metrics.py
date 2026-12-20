"""Evaluation helpers (need scikit-learn; used by training and evaluation only)."""
from __future__ import annotations

import numpy as np


def choose_threshold(y_true, p_fake) -> float:
    """Pick the threshold maximising Youden's J (TPR - FPR) on validation data."""
    from sklearn.metrics import roc_curve

    y = np.asarray(y_true).astype(int).ravel()
    p = np.asarray(p_fake, dtype=float).ravel()
    if len(np.unique(y)) < 2:
        return 0.5
    fpr, tpr, thresholds = roc_curve(y, p)
    t = float(thresholds[int(np.argmax(tpr - fpr))])
    return float(np.clip(t, 0.01, 0.99)) if np.isfinite(t) else 0.5


def summarize(y_true, p_fake, threshold: float) -> dict:
    """Binary-classification report with 'fake' as the positive class."""
    y = np.asarray(y_true).astype(int).ravel()
    p = np.asarray(p_fake, dtype=float).ravel()
    pred = (p >= threshold).astype(int)

    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    n = len(y)

    def ratio(a: int, b: int) -> float:
        return a / b if b else 0.0

    precision, recall, specificity = ratio(tp, tp + fp), ratio(tp, tp + fn), ratio(tn, tn + fp)
    auc = None
    if len(np.unique(y)) == 2:
        from sklearn.metrics import roc_auc_score

        auc = float(roc_auc_score(y, p))

    return {
        "n": n,
        "threshold": float(threshold),
        "accuracy": ratio(tp + tn, n),
        "balanced_accuracy": (recall + specificity) / 2,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": ratio(2 * precision * recall, precision + recall),
        "auc": auc,
        "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }
