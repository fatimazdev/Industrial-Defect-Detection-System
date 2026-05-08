"""
Threshold finder for optimal defect classification.

Determines the best anomaly score threshold by evaluating performance
on a validation set. Supports multiple strategies for finding the
optimal threshold.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import f1_score, precision_recall_curve, roc_curve
from tqdm import tqdm

from src.config import config
from src.evaluation.metrics import compute_all_metrics


class ThresholdFinder:
    """
    Finds the optimal anomaly score threshold for defect classification.

    Uses validation data (normal + defective samples) to determine
    the threshold that best separates normal from defective parts.

    Attributes:
        thresholds: Array of candidate thresholds evaluated.
        scores: Anomaly scores from validation set.
        labels: Ground truth labels from validation set.
        results: Dictionary mapping thresholds to metric values.
    """

    def __init__(self):
        """Initialize the threshold finder."""
        self.thresholds: Optional[np.ndarray] = None
        self.scores: Optional[np.ndarray] = None
        self.labels: Optional[np.ndarray] = None
        self.results: Dict[float, Dict[str, float]] = {}

    def fit(
        self,
        y_true: np.ndarray,
        y_scores: np.ndarray,
        num_thresholds: int = 100,
    ) -> "ThresholdFinder":
        """
        Evaluate all candidate thresholds on validation data.

        Args:
            y_true: Ground truth labels (0 = normal, 1 = defective).
            y_scores: Anomaly scores from the model.
            num_thresholds: Number of candidate thresholds to evaluate.

        Returns:
            Self for method chaining.
        """
        self.labels = y_true
        self.scores = y_scores

        # Generate candidate thresholds from score range
        min_score = y_scores.min()
        max_score = y_scores.max()
        self.thresholds = np.linspace(min_score, max_score, num_thresholds)

        # Evaluate each threshold
        print(f"Evaluating {num_thresholds} candidate thresholds...")
        for threshold in tqdm(self.thresholds, desc="Threshold Search"):
            y_pred = (y_scores > threshold).astype(int)
            metrics = compute_all_metrics(y_true, y_pred, y_scores)
            self.results[float(threshold)] = metrics

        return self

    def find_best_by_f1(self) -> Tuple[float, float]:
        """
        Find the threshold that maximizes F1-Score.

        Returns:
            Tuple of (best_threshold, best_f1_score).
        """
        best_threshold = None
        best_f1 = -1.0

        for threshold, metrics in self.results.items():
            f1 = metrics.get("f1_score", 0.0)
            if f1 > best_f1:
                best_f1 = f1
                best_threshold = threshold

        return float(best_threshold), float(best_f1)

    def find_best_by_youden(self) -> Tuple[float, float]:
        """
        Find the threshold that maximizes Youden's Index.

        Youden's Index = Sensitivity + Specificity - 1
        This balances true positive and true negative rates.

        Returns:
            Tuple of (best_threshold, youden_index).
        """
        fpr, tpr, thresholds = roc_curve(self.labels, self.scores)
        youden = tpr - fpr
        best_idx = np.argmax(youden)

        return float(thresholds[best_idx]), float(youden[best_idx])

    def find_best_by_precision_recall(self) -> Tuple[float, float]:
        """
        Find threshold that gives the best precision-recall trade-off.

        Uses the point on the PR curve closest to (1.0, 1.0).

        Returns:
            Tuple of (best_threshold, distance_to_perfect).
        """
        precisions, recalls, thresholds = precision_recall_curve(
            self.labels, self.scores
        )

        # Find point closest to (1.0, 1.0) in precision-recall space
        distances = np.sqrt((1 - precisions[:-1]) ** 2 + (1 - recalls[:-1]) ** 2)
        best_idx = np.argmin(distances)

        return float(thresholds[best_idx]), float(distances[best_idx])

    def get_summary(self) -> Dict[str, float]:
        """
        Get a summary of the best thresholds from all strategies.

        Returns:
            Dictionary with threshold strategy names and values.
        """
        summary = {}

        f1_thresh, f1_val = self.find_best_by_f1()
        summary["f1_optimal_threshold"] = f1_thresh
        summary["f1_at_threshold"] = f1_val

        youden_thresh, youden_val = self.find_best_by_youden()
        summary["youden_optimal_threshold"] = youden_thresh
        summary["youden_index"] = youden_val

        pr_thresh, pr_dist = self.find_best_by_precision_recall()
        summary["pr_optimal_threshold"] = pr_thresh
        summary["pr_distance_to_perfect"] = pr_dist

        return summary

    def plot_threshold_analysis(self, save_path: Optional[str] = None) -> None:
        """
        Plot threshold vs. various metrics for analysis.

        Args:
            save_path: Path to save the plot (optional).
        """
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        thresholds = sorted(self.results.keys())
        f1_scores = [self.results[t]["f1_score"] for t in thresholds]
        precisions = [self.results[t]["precision"] for t in thresholds]
        recalls = [self.results[t]["recall"] for t in thresholds]
        specificities = [self.results[t]["specificity"] for t in thresholds]

        fig, axes = plt.subplots(2, 1, figsize=(10, 8))

        # Plot 1: F1, Precision, Recall vs Threshold
        axes[0].plot(thresholds, f1_scores, label="F1-Score", linewidth=2)
        axes[0].plot(thresholds, precisions, label="Precision", linestyle="--")
        axes[0].plot(thresholds, recalls, label="Recall", linestyle="--")
        axes[0].set_xlabel("Threshold")
        axes[0].set_ylabel("Score")
        axes[0].set_title("Threshold vs. Performance Metrics")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # Plot 2: Specificity vs Threshold
        axes[1].plot(thresholds, specificities, label="Specificity", color="green")
        axes[1].set_xlabel("Threshold")
        axes[1].set_ylabel("Specificity")
        axes[1].set_title("Threshold vs. Specificity")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            import os
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"Threshold analysis plot saved to {save_path}")

        plt.show()
