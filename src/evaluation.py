"""Evaluation helpers for credit default model predictions."""

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .modeling import classify_probabilities


BASELINE_THRESHOLDS = (0.50, 0.30, 0.20, 0.10, 0.08, 0.05)
RANDOM_FOREST_THRESHOLDS = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30)


def calculate_classification_metrics(
    actual: Sequence[int] | np.ndarray | pd.Series,
    probabilities: Sequence[float] | np.ndarray | pd.Series,
    threshold: float = 0.5,
) -> dict[str, float | np.ndarray]:
    """Calculate ranking and classification metrics at one threshold."""
    predicted = classify_probabilities(probabilities, threshold)
    return {
        "roc_auc": roc_auc_score(actual, probabilities),
        "accuracy": accuracy_score(actual, predicted),
        "precision": precision_score(
            actual,
            predicted,
            zero_division=0,
        ),
        "recall": recall_score(
            actual,
            predicted,
            zero_division=0,
        ),
        "f1": f1_score(
            actual,
            predicted,
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(actual, predicted),
    }


def compare_thresholds(
    actual: Sequence[int] | np.ndarray | pd.Series,
    probabilities: Sequence[float] | np.ndarray | pd.Series,
    thresholds: Sequence[float] = BASELINE_THRESHOLDS,
) -> pd.DataFrame:
    """Compare accuracy, precision, recall, and F1 across thresholds."""
    rows = []

    for threshold in thresholds:
        predicted = classify_probabilities(probabilities, threshold)
        rows.append(
            {
                "threshold": threshold,
                "accuracy": accuracy_score(actual, predicted),
                "precision": precision_score(
                    actual,
                    predicted,
                    zero_division=0,
                ),
                "recall": recall_score(
                    actual,
                    predicted,
                    zero_division=0,
                ),
                "f1": f1_score(
                    actual,
                    predicted,
                    zero_division=0,
                ),
            }
        )

    return pd.DataFrame(rows)


def compare_models(
    actual: Sequence[int] | np.ndarray | pd.Series,
    baseline_probabilities: Sequence[float] | np.ndarray | pd.Series,
    weighted_probabilities: Sequence[float] | np.ndarray | pd.Series,
    random_forest_probabilities: Sequence[float] | np.ndarray | pd.Series,
) -> pd.DataFrame:
    """Build the three-model comparison table from the final notebook."""
    model_results = [
        (
            "Baseline Logistic (threshold=0.10)",
            baseline_probabilities,
            0.10,
        ),
        (
            "Weighted Logistic (threshold=0.50)",
            weighted_probabilities,
            0.50,
        ),
        (
            "Random Forest (threshold=0.10)",
            random_forest_probabilities,
            0.10,
        ),
    ]

    rows = []
    for model_name, probabilities, threshold in model_results:
        predicted = classify_probabilities(probabilities, threshold)
        rows.append(
            {
                "Model": model_name,
                "ROC-AUC": roc_auc_score(actual, probabilities),
                "Precision(Default)": precision_score(
                    actual,
                    predicted,
                    zero_division=0,
                ),
                "Recall(Default)": recall_score(
                    actual,
                    predicted,
                    zero_division=0,
                ),
                "F1-score(Default)": f1_score(
                    actual,
                    predicted,
                    zero_division=0,
                ),
            }
        )

    return pd.DataFrame(rows)


def calculate_brier_score(
    actual: Sequence[int] | np.ndarray | pd.Series,
    probabilities: Sequence[float] | np.ndarray | pd.Series,
) -> float:
    """Calculate the Brier score for predicted default probabilities."""
    return brier_score_loss(actual, probabilities)


def build_calibration_table(
    actual: Sequence[int] | np.ndarray | pd.Series,
    probabilities: Sequence[float] | np.ndarray | pd.Series,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Create the quantile calibration table used in the business analysis."""
    observed_default_rate, mean_predicted_probability = calibration_curve(
        actual,
        probabilities,
        n_bins=n_bins,
        strategy="quantile",
    )
    return pd.DataFrame(
        {
            "mean_predicted_probability": mean_predicted_probability,
            "observed_default_rate": observed_default_rate,
        }
    )
