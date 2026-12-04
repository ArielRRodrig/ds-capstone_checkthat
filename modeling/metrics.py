"""Evaluation helpers: positive-class F1, bootstrap CI, F1-optimal threshold."""

import numpy as np
from sklearn.metrics import f1_score, precision_recall_curve

from modeling.config import RANDOM_STATE


def f1_pos(y_true, y_pred) -> float:
    """F1 of the positive (check-worthy) class: the official CheckThat! Task 1A metric."""
    return float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))


def bootstrap_ci(
    y_true, y_pred, n_boot: int = 5000, seed: int = RANDOM_STATE, alpha: float = 5
) -> tuple[float, float]:
    """Percentile CI for positive-class F1, resampling the evaluation rows."""
    rng = np.random.default_rng(seed)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        if y_true[idx].sum() == 0:
            continue
        vals.append(f1_pos(y_true[idx], y_pred[idx]))
    lo, hi = np.percentile(vals, [alpha / 2, 100 - alpha / 2])
    return float(lo), float(hi)


def tune_threshold(y_true, proba) -> tuple[float, float]:
    """Return (threshold, F1) maximising positive-class F1 along the precision-recall curve.

    Must be called on a selection split (dev_test), never on the training data or on gold.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    # the last PR point (precision=1, recall=0) has no threshold attached
    f = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-7)
    ix = int(np.argmax(f))
    return float(thresholds[ix]), float(f[ix])
