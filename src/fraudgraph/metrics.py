"""Metrics for the illicit class.

Accuracy is left out on purpose: calling everything licit would score highly on it. The micro
average F1 equals accuracy when each item has one label, so it is stored only to compare with
the paper's column of that name.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score


def illicit_metrics(y: np.ndarray, score: np.ndarray, threshold: float = 0.5) -> dict:
    """Precision, recall and F1 at a threshold, and area under the precision-recall curve.

    y must hold only 0 and 1. A metric that is undefined comes back as None, not as zero.
    """
    y = np.asarray(y)
    score = np.asarray(score, dtype=float)
    if y.shape != score.shape:
        raise ValueError("labels and scores differ in length")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("labels must be 0 or 1; remove unknown nodes first")
    if not np.isfinite(score).all():
        raise ValueError("scores contain missing or infinite values")
    alert = score >= threshold
    tp = int((alert & (y == 1)).sum())
    fp = int((alert & (y == 0)).sum())
    fn = int((~alert & (y == 1)).sum())
    tn = int((~alert & (y == 0)).sum())
    has_illicit = tp + fn > 0
    return {
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if has_illicit else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if has_illicit else None,
        "auprc": float(average_precision_score(y, score)) if has_illicit else None,
        "micro_f1": (tp + tn) / len(y) if len(y) else None,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "n": len(y), "n_illicit": tp + fn, "threshold": float(threshold),
    }


def per_step_metrics(y, score, time_step, threshold: float = 0.5) -> list[dict]:
    """The same metrics for each time step."""
    time_step = np.asarray(time_step)
    return [{"time_step": int(s), **illicit_metrics(np.asarray(y)[time_step == s],
                                                    np.asarray(score)[time_step == s], threshold)}
            for s in np.unique(time_step)]


def alert_cost(y, score, threshold: float, cost_missed: float, cost_false_alarm: float) -> float:
    m = illicit_metrics(y, score, threshold)
    return cost_missed * m["fn"] + cost_false_alarm * m["fp"]


def cheapest_threshold(y, score, cost_missed: float, cost_false_alarm: float) -> float:
    """The threshold with the lowest total cost. Call this on validation data only.

    Every distinct score is a candidate, plus a value above the maximum that means "alert on
    nothing". On a tie the higher threshold wins, because it raises fewer alerts.
    """
    y = np.asarray(y)
    score = np.asarray(score, dtype=float)
    order = np.argsort(-score, kind="stable")
    s, positive = score[order], y[order] == 1
    fp = np.concatenate([[0], np.cumsum(~positive)])
    fn = positive.sum() - np.concatenate([[0], np.cumsum(positive)])
    cost = cost_missed * fn + cost_false_alarm * fp
    # Cutting after position k is possible only where the score changes.
    valid = np.concatenate([[True], np.append(s[1:] != s[:-1], True)])
    cost = np.where(valid, cost, np.inf)
    k = int(np.argmin(cost))
    return float(np.nextafter(s[0], np.inf)) if k == 0 else float(s[k - 1])
