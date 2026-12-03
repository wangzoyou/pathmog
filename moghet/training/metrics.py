"""Classification metrics that do not depend on a training run.

Scores are AUROC, AUPRC, and balanced accuracy. This module does not
compute a C-index.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score


def classification_scores(labels, scores) -> Dict[str, float]:
    """Score binary probabilities.

    Parameters
    ----------
    labels : array-like
        Binary targets, 1 = positive (tumor) and 0 = negative (normal).
    scores : array-like
        Positive-class probabilities, aligned with ``labels``. Higher means
        more likely positive. These are not survival risk scores.

    Returns
    -------
    dict
        ``auroc``, ``auprc``, and ``balanced_accuracy``. AUROC and AUPRC are
        NaN when the labels contain a single class. Balanced accuracy uses a
        probability threshold of 0.5.
    """
    y_true = np.asarray(labels, dtype=float).reshape(-1)
    y_score = np.asarray(scores, dtype=float).reshape(-1)
    if y_true.shape[0] != y_score.shape[0]:
        raise ValueError(
            f"labels and scores must have the same length, got {y_true.shape[0]} and {y_score.shape[0]}"
        )

    results = {
        "auroc": float("nan"),
        "auprc": float("nan"),
        "balanced_accuracy": float("nan"),
    }
    if y_true.shape[0] == 0:
        return results

    y_pred = (y_score >= 0.5).astype(int)
    try:
        results["balanced_accuracy"] = float(balanced_accuracy_score(y_true, y_pred))
    except ValueError:
        results["balanced_accuracy"] = float("nan")

    if len(np.unique(y_true)) > 1:
        try:
            results["auroc"] = float(roc_auc_score(y_true, y_score))
            results["auprc"] = float(average_precision_score(y_true, y_score))
        except ValueError:
            results["auroc"] = float("nan")
            results["auprc"] = float("nan")
    return results
