"""
Evaluation metrics for defect detection performance assessment.

Implements standard metrics for binary classification in anomaly detection:
- AUROC (Area Under the Receiver Operating Characteristic curve)
- F1-Score (harmonic mean of precision and recall)
- Precision (positive predictive value)
- Recall (true positive rate / sensitivity)
- Specificity (true negative rate)
- Confusion matrix
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def compute_auroc(
    y_true: np.ndarray,
    y_scores: np.ndarray,
) -> float:
    """
    Compute Area Under the Receiver Operating Characteristic curve.

    AUROC measures the model's ability to distinguish between normal
    and defective samples across all possible thresholds. A score of
    1.0 indicates perfect separation, while 0.5 indicates random guessing.

    Args:
        y_true: Ground truth labels (0 = normal, 1 = defective).
        y_scores: Anomaly scores (higher = more likely defective).

    Returns:
        AUROC score as a float.
    """
    return float(roc_auc_score(y_true, y_scores))


def compute_optimal_threshold(
    y_true: np.ndarray,
    y_scores: np.ndarray,
) -> Tuple[float, float, float]:
    """
    Find the optimal threshold that maximizes the F1-Score.

    Uses the ROC curve to find the threshold that gives the best
    trade-off between precision and recall.

    Args:
        y_true: Ground truth labels (0 = normal, 1 = defective).
        y_scores: Anomaly scores.

    Returns:
        Tuple of (optimal_threshold, f1_at_threshold, youden_index).
    """
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_scores)

    # Compute F1 for each threshold
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-10)

    # Find threshold with maximum F1
    best_idx = np.argmax(f1_scores)
    optimal_threshold = thresholds[best_idx]
    best_f1 = f1_scores[best_idx]

    # Youden's index (J = sensitivity + specificity - 1)
    fpr, tpr, roc_thresholds = roc_curve(y_true, y_scores)
    youden = tpr - fpr
    best_youden_idx = np.argmax(youden)
    youden_index = youden[best_youden_idx]

    return float(optimal_threshold), float(best_f1), float(youden_index)


def precision_recall_curve(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    pos_label: int = 1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute precision-recall pairs for different probability thresholds.

    Uses sklearn.metrics.precision_recall_curve internally, which handles
    the binary classification curve computation robustly.

    Args:
        y_true: Ground truth labels.
        y_scores: Anomaly scores.
        pos_label: The label of the positive class (defective).

    Returns:
        Tuple of (precisions, recalls, thresholds).
    """
    from sklearn.metrics import precision_recall_curve as sklearn_pr_curve

    precisions, recalls, thresholds = sklearn_pr_curve(
        y_true, y_scores, pos_label=pos_label
    )

    return precisions, recalls, thresholds


def compute_all_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_scores: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """
    Compute all evaluation metrics at once.

    Args:
        y_true: Ground truth labels (0 = normal, 1 = defective).
        y_pred: Predicted labels after thresholding.
        y_scores: Raw anomaly scores (required for AUROC).

    Returns:
        Dictionary of metric names to values.
    """
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "specificity": float(_compute_specificity(y_true, y_pred)),
    }

    if y_scores is not None:
        try:
            metrics["auroc"] = compute_auroc(y_true, y_scores)
        except Exception:
            metrics["auroc"] = 0.0

    return metrics


def _compute_specificity(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> float:
    """
    Compute specificity (true negative rate).

    Specificity measures the proportion of actual normal samples
    that are correctly identified.

    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.

    Returns:
        Specificity score.
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return tn / (tn + fp) if (tn + fp) > 0 else 0.0


def print_metrics_report(metrics: Dict[str, float]) -> None:
    """
    Print a formatted report of evaluation metrics.

    Args:
        metrics: Dictionary of metric names to values.
    """
    print("\n" + "=" * 50)
    print("Evaluation Metrics Report")
    print("=" * 50)

    for metric_name, value in metrics.items():
        print(f"{metric_name:15s}: {value:.4f}")

    print("=" * 50)
