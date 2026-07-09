"""Unit tests for src/models/evaluate.py."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.features import split_features_target
from src.models.evaluate import (
    DEFAULT_THRESHOLD,
    _best_f1_threshold,
    _extract_importances,
    _metrics_at_threshold,
    _positive_scores,
    evaluate_model,
    plot_metrics,
)
from src.models.train import train_model

#: Full key set that evaluate_model must return.
EXPECTED_KEYS = {
    "roc_auc",
    "accuracy",
    "precision",
    "recall",
    "f1",
    "f1_macro",
    "best_threshold",
    "accuracy_best",
    "precision_best",
    "recall_best",
    "f1_best",
}

#: Feature count entering the estimator (5 raw + 3 engineered + Type).
N_FEATURES = 9


# ---------------------------------------------------------------------------
# _metrics_at_threshold
# ---------------------------------------------------------------------------


def test_metrics_at_threshold_zero_predicts_all_positive_recall_one() -> None:
    """At threshold 0.0 every sample is positive: recall is 1, precision is base rate."""
    y_true = pd.Series([0, 0, 1, 1])
    scores = np.array([0.1, 0.4, 0.6, 0.9])
    metrics = _metrics_at_threshold(y_true, scores, 0.0)
    np.testing.assert_allclose(metrics["recall"], 1.0)
    np.testing.assert_allclose(metrics["precision"], 0.5)


def test_metrics_at_threshold_returns_expected_keys() -> None:
    """_metrics_at_threshold returns exactly the four metric keys as floats."""
    y_true = pd.Series([0, 1, 0, 1])
    scores = np.array([0.2, 0.8, 0.3, 0.7])
    metrics = _metrics_at_threshold(y_true, scores, 0.5)
    assert set(metrics) == {"accuracy", "precision", "recall", "f1"}
    assert all(isinstance(value, float) for value in metrics.values())


# ---------------------------------------------------------------------------
# _best_f1_threshold
# ---------------------------------------------------------------------------


def test_best_f1_threshold_in_unit_interval() -> None:
    """On separable scores the F1-optimal threshold is a probability in [0, 1]."""
    y_true = pd.Series([0, 0, 0, 1, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    threshold = _best_f1_threshold(y_true, scores)
    assert 0.0 <= threshold <= 1.0


def test_best_f1_threshold_single_class_returns_default() -> None:
    """A single-class y_true yields no usable thresholds: fall back to the default."""
    y_true = pd.Series([0, 0, 0, 0])
    scores = np.array([0.1, 0.2, 0.3, 0.4])
    assert _best_f1_threshold(y_true, scores) == DEFAULT_THRESHOLD


# ---------------------------------------------------------------------------
# _extract_importances
# ---------------------------------------------------------------------------


class _FakeTree:
    """Stand-in exposing feature_importances_ (RandomForest / XGBoost shape)."""

    feature_importances_ = np.array([0.1, 0.2, 0.3])


class _FakeLinear:
    """Stand-in exposing coef_ (LogisticRegression shape)."""

    coef_ = np.array([[-2.0, 1.0, -0.5]])


class _FakeOpaque:
    """Stand-in exposing neither importance attribute."""


def test_extract_importances_uses_feature_importances() -> None:
    """Tree-style estimators surface feature_importances_ verbatim."""
    importances = _extract_importances(_FakeTree())
    assert importances is not None
    np.testing.assert_allclose(importances, [0.1, 0.2, 0.3])


def test_extract_importances_uses_abs_coef() -> None:
    """Linear estimators surface |coef_|, discarding sign (magnitude only)."""
    importances = _extract_importances(_FakeLinear())
    assert importances is not None
    np.testing.assert_allclose(importances, [2.0, 1.0, 0.5])


def test_extract_importances_none_when_absent() -> None:
    """An estimator with neither attribute yields None (plot is skipped)."""
    assert _extract_importances(_FakeOpaque()) is None


def test_extract_importances_length_matches_feature_names(
    sample_raw_df: pd.DataFrame,
) -> None:
    """Importance vector length matches the estimator's input feature count."""
    x, y = split_features_target(sample_raw_df)
    for model_type in ("logreg", "random_forest"):
        pipeline = train_model(x, y, model_type)
        importances = _extract_importances(pipeline[-1])
        feature_names = pipeline[:-1].get_feature_names_out()
        assert importances is not None
        assert len(importances) == len(feature_names) == N_FEATURES


# ---------------------------------------------------------------------------
# _positive_scores
# ---------------------------------------------------------------------------


def test_positive_scores_missing_predict_proba_raises() -> None:
    """_positive_scores rejects an estimator without predict_proba, no fallback."""
    with pytest.raises(AttributeError, match="predict_proba"):
        _positive_scores(object(), pd.DataFrame({"a": [1.0]}))


# ---------------------------------------------------------------------------
# evaluate_model
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("model_type", ("logreg", "random_forest", "xgboost"))
def test_evaluate_model_returns_expected_keys(
    sample_raw_df: pd.DataFrame, model_type: str
) -> None:
    """evaluate_model returns exactly EXPECTED_KEYS, all values float."""
    x, y = split_features_target(sample_raw_df)
    pipeline = train_model(x, y, model_type)
    metrics = evaluate_model(pipeline, x, y)
    assert set(metrics) == EXPECTED_KEYS
    assert all(isinstance(value, float) for value in metrics.values())


def test_evaluate_model_roc_auc_in_unit_interval(
    sample_raw_df: pd.DataFrame,
) -> None:
    """ROC-AUC lies within [0, 1]."""
    x, y = split_features_target(sample_raw_df)
    pipeline = train_model(x, y, "logreg")
    assert 0.0 <= evaluate_model(pipeline, x, y)["roc_auc"] <= 1.0


def test_evaluate_model_threshold_zero_recall_one(
    sample_raw_df: pd.DataFrame,
) -> None:
    """A threshold of 0.0 flags every sample positive, so recall is 1.0."""
    x, y = split_features_target(sample_raw_df)
    pipeline = train_model(x, y, "logreg")
    metrics = evaluate_model(pipeline, x, y, threshold=0.0)
    np.testing.assert_allclose(metrics["recall"], 1.0)
    assert "f1_macro" in metrics


def test_evaluate_model_best_threshold_in_unit_interval(
    sample_raw_df: pd.DataFrame,
) -> None:
    """The reported best_threshold is a probability in [0, 1]."""
    x, y = split_features_target(sample_raw_df)
    pipeline = train_model(x, y, "logreg")
    assert 0.0 <= evaluate_model(pipeline, x, y)["best_threshold"] <= 1.0


# ---------------------------------------------------------------------------
# plot_metrics
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("model_type", ("logreg", "random_forest"))
def test_plot_metrics_writes_both_pngs(
    sample_raw_df: pd.DataFrame, tmp_path: Path, model_type: str
) -> None:
    """plot_metrics writes non-empty confusion-matrix and importance PNGs."""
    x, y = split_features_target(sample_raw_df)
    pipeline = train_model(x, y, model_type)
    paths = plot_metrics(pipeline, x, y, tmp_path)
    assert set(paths) == {"confusion_matrix", "feature_importance"}
    for path in paths.values():
        assert path.exists()
        assert path.stat().st_size > 0


def test_plot_metrics_creates_missing_output_dir(
    sample_raw_df: pd.DataFrame, tmp_path: Path
) -> None:
    """plot_metrics creates a nested output directory that does not yet exist."""
    x, y = split_features_target(sample_raw_df)
    pipeline = train_model(x, y, "logreg")
    output_dir = tmp_path / "nested" / "plots"
    paths = plot_metrics(pipeline, x, y, output_dir)
    assert output_dir.is_dir()
    assert paths["confusion_matrix"].exists()


def test_plot_metrics_skips_importance_when_unavailable(
    sample_raw_df: pd.DataFrame, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When no importances are available only the confusion matrix is produced."""
    monkeypatch.setattr(
        "src.models.evaluate._extract_importances", lambda _estimator: None
    )
    x, y = split_features_target(sample_raw_df)
    pipeline = train_model(x, y, "logreg")
    paths = plot_metrics(pipeline, x, y, tmp_path)
    assert set(paths) == {"confusion_matrix"}
    assert not (tmp_path / "feature_importance.png").exists()
