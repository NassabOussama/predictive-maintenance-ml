"""Model evaluation: metrics, threshold analysis, and diagnostic plots.

All metrics are logged to MLflow by the caller; this module only computes and
returns them as a flat ``dict[str, float]`` (the shape ``mlflow.log_metrics``
consumes). Plots are saved to disk as PNG and returned as file paths.

Metrics are reported twice: at the operating ``threshold`` (default 0.5) and at
the threshold that maximises the positive-class F1, found by sweeping the
precision-recall curve. ROC-AUC is threshold-independent and computed once.
Precision, recall, and F1 use the positive (failure) class ``pos_label=1``; a
single ``f1_macro`` is added at the operating threshold as a balance check.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

logger = logging.getLogger(__name__)

#: PNG filenames written by :func:`plot_metrics` into ``output_dir``.
CONFUSION_MATRIX_FILENAME = "confusion_matrix.png"
FEATURE_IMPORTANCE_FILENAME = "feature_importance.png"

#: Raster resolution for saved figures.
PLOT_DPI = 150

#: Fixed operating threshold for the confusion matrix and default-threshold
#: metrics when no explicit threshold is supplied.
DEFAULT_THRESHOLD = 0.5


def _positive_scores(pipeline: Pipeline, X: pd.DataFrame) -> np.ndarray:
    """Return positive-class probabilities from *pipeline*.

    Args:
        pipeline: Fitted sklearn Pipeline whose final estimator must expose
            ``predict_proba``.
        X: Feature DataFrame to score.

    Returns:
        1-D array of ``P(failure)`` — column 1 of ``predict_proba``.

    Raises:
        AttributeError: If the pipeline's estimator has no ``predict_proba``.
            No fallback is attempted: all supported model families
            (LogReg, RandomForest, XGBoost) provide it.
    """
    if not hasattr(pipeline, "predict_proba"):
        raise AttributeError(
            "Pipeline estimator has no predict_proba; evaluate_model requires "
            "a probabilistic classifier (LogReg, RandomForest, or XGBoost)."
        )
    scores: np.ndarray = np.asarray(pipeline.predict_proba(X))[:, 1]
    return scores


def _metrics_at_threshold(
    y_true: pd.Series, scores: np.ndarray, threshold: float
) -> dict[str, float]:
    """Compute accuracy/precision/recall/F1 at a single decision *threshold*.

    Precision, recall, and F1 are for the positive class (``pos_label=1``);
    ``zero_division=0`` keeps degenerate splits from raising.

    Args:
        y_true: True binary labels.
        scores: Positive-class probabilities.
        threshold: Scores ``>= threshold`` are predicted positive.

    Returns:
        Dict with keys ``accuracy``, ``precision``, ``recall``, ``f1``.
    """
    y_pred = (scores >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def _best_f1_threshold(y_true: pd.Series, scores: np.ndarray) -> float:
    """Return the score threshold that maximises positive-class F1.

    Sweeps :func:`sklearn.metrics.precision_recall_curve`. Its ``precision``
    and ``recall`` arrays carry one trailing point (precision=1, recall=0) with
    no matching threshold, so they are truncated to align with ``thresholds``.

    Args:
        y_true: True binary labels.
        scores: Positive-class probabilities.

    Returns:
        The F1-optimal threshold, or :data:`DEFAULT_THRESHOLD` when no threshold
        yields a positive F1. That covers the degenerate single-class
        ``y_true``: with no positives, precision is zero at every threshold, so
        F1 is uniformly zero and no operating point is meaningfully "best".
    """
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    precision = precision[:-1]
    recall = recall[:-1]
    denom = precision + recall
    f1s = np.where(denom > 0, 2 * precision * recall / denom, 0.0)
    if not f1s.any():
        return DEFAULT_THRESHOLD
    return float(thresholds[int(np.argmax(f1s))])


def _extract_importances(estimator: object) -> np.ndarray | None:
    """Return a 1-D importance vector for *estimator*, or ``None``.

    Duck-typed across the three supported families:
    - Tree ensembles (RandomForest, XGBoost) expose ``feature_importances_``.
    - LogisticRegression exposes ``coef_``; its **absolute value** is used, so
      the returned vector conveys magnitude only — the sign (direction of the
      association with failure) is discarded.

    Args:
        estimator: The pipeline's final estimator.

    Returns:
        1-D float array aligned with the model's input features, or ``None``
        if the estimator advertises neither attribute.
    """
    if hasattr(estimator, "feature_importances_"):
        return np.asarray(estimator.feature_importances_, dtype=float)
    if hasattr(estimator, "coef_"):
        magnitudes: np.ndarray = np.abs(
            np.asarray(estimator.coef_, dtype=float)
        ).ravel()
        return magnitudes
    return None


def evaluate_model(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    threshold: float = DEFAULT_THRESHOLD,
) -> dict[str, float]:
    """Compute classification metrics on the held-out test set.

    ROC-AUC is computed once (threshold-independent). Accuracy, precision,
    recall, and F1 are reported both at *threshold* and at the F1-optimal
    threshold (``*_best`` keys), plus a single ``f1_macro`` at *threshold*.

    Args:
        pipeline: Fitted sklearn Pipeline; its estimator must have
            ``predict_proba``.
        X_test: Test feature DataFrame.
        y_test: True binary labels.
        threshold: Operating decision threshold for the positive class.

    Returns:
        Flat ``dict[str, float]`` with keys: ``roc_auc``; ``accuracy``,
        ``precision``, ``recall``, ``f1``, ``f1_macro`` (at *threshold*);
        ``best_threshold``; and ``accuracy_best``, ``precision_best``,
        ``recall_best``, ``f1_best`` (at the F1-optimal threshold).

    Raises:
        AttributeError: If the estimator lacks ``predict_proba``.
    """
    scores = _positive_scores(pipeline, X_test)

    at_threshold = _metrics_at_threshold(y_test, scores, threshold)
    best_threshold = _best_f1_threshold(y_test, scores)
    at_best = _metrics_at_threshold(y_test, scores, best_threshold)

    y_pred = (scores >= threshold).astype(int)
    f1_macro = float(f1_score(y_test, y_pred, average="macro", zero_division=0))

    return {
        "roc_auc": float(roc_auc_score(y_test, scores)),
        "accuracy": at_threshold["accuracy"],
        "precision": at_threshold["precision"],
        "recall": at_threshold["recall"],
        "f1": at_threshold["f1"],
        "f1_macro": f1_macro,
        "best_threshold": best_threshold,
        "accuracy_best": at_best["accuracy"],
        "precision_best": at_best["precision"],
        "recall_best": at_best["recall"],
        "f1_best": at_best["f1"],
    }


def _plot_confusion_matrix(y_true: pd.Series, y_pred: np.ndarray, path: Path) -> None:
    """Save a 2x2 confusion-matrix PNG to *path*.

    Args:
        y_true: True binary labels.
        y_pred: Predicted binary labels at the operating threshold.
        path: Destination PNG path.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    display = ConfusionMatrixDisplay(cm, display_labels=["no failure", "failure"])
    fig, ax = plt.subplots()
    display.plot(ax=ax, colorbar=False)
    ax.set_title("Confusion matrix")
    fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)


def _plot_feature_importance(
    names: np.ndarray, importances: np.ndarray, path: Path
) -> None:
    """Save a horizontal feature-importance bar chart to *path*.

    Bars are sorted ascending so the most important feature sits at the top.

    Args:
        names: Feature names, aligned with *importances*.
        importances: 1-D importance magnitudes.
        path: Destination PNG path.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = np.argsort(importances)
    sorted_names = np.asarray(names)[order]
    sorted_importances = importances[order]

    fig, ax = plt.subplots()
    positions = range(len(sorted_importances))
    ax.barh(list(positions), sorted_importances)
    ax.set_yticks(list(positions))
    ax.set_yticklabels(sorted_names)
    ax.set_xlabel("importance")
    ax.set_title("Feature importance")
    fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_metrics(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    output_dir: Path,
) -> dict[str, Path]:
    """Generate and save confusion matrix and feature importance PNGs.

    matplotlib is imported lazily (inside the plotting helpers) so that
    importing this module — and calling :func:`evaluate_model` — never pulls in
    a plotting dependency the serving image does not ship. The confusion matrix
    uses the fixed operating threshold :data:`DEFAULT_THRESHOLD`. Predictions
    are recomputed here, independently of :func:`evaluate_model`.

    Args:
        pipeline: Fitted sklearn Pipeline.
        X_test: Test feature DataFrame.
        y_test: True binary labels.
        output_dir: Directory where PNG files are written (created if absent).

    Returns:
        Dict mapping plot name to saved path. Always contains
        ``confusion_matrix``; contains ``feature_importance`` only if the
        estimator exposes importances.

    Raises:
        AttributeError: If the estimator lacks ``predict_proba``.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    scores = _positive_scores(pipeline, X_test)
    y_pred = (scores >= DEFAULT_THRESHOLD).astype(int)

    cm_path = output_dir / CONFUSION_MATRIX_FILENAME
    _plot_confusion_matrix(y_test, y_pred, cm_path)
    paths: dict[str, Path] = {"confusion_matrix": cm_path}

    importances = _extract_importances(pipeline[-1])
    if importances is None:
        logger.warning(
            "Estimator %s exposes no feature importances; skipping the "
            "feature-importance plot.",
            type(pipeline[-1]).__name__,
        )
        return paths

    feature_names = pipeline[:-1].get_feature_names_out()
    fi_path = output_dir / FEATURE_IMPORTANCE_FILENAME
    _plot_feature_importance(feature_names, importances, fi_path)
    paths["feature_importance"] = fi_path
    return paths
