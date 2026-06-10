"""Model evaluation: metrics, threshold analysis, and diagnostic plots.

All metrics are logged to MLflow by the caller; this module only computes and
returns them. Plots are saved to disk as PNG and returned as file paths.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.pipeline import Pipeline


def evaluate_model(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute classification metrics on the held-out test set.

    Metrics returned: roc_auc, f1 (macro), precision, recall, accuracy —
    all at *threshold* AND at the threshold that maximises F1.

    Args:
        pipeline: Fitted sklearn Pipeline.
        X_test: Test feature DataFrame.
        y_test: True binary labels.
        threshold: Decision threshold for positive class (default 0.5).

    Returns:
        Dict mapping metric name -> float value.
    """
    raise NotImplementedError("Implement in Session 8 training")


def plot_metrics(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    output_dir: Path,
) -> dict[str, Path]:
    """Generate and save confusion matrix and feature importance PNGs.

    Args:
        pipeline: Fitted sklearn Pipeline.
        X_test: Test feature DataFrame.
        y_test: True binary labels.
        output_dir: Directory where PNG files are written.

    Returns:
        Dict mapping plot name -> saved file path.
    """
    raise NotImplementedError("Implement in Session 8 training")
