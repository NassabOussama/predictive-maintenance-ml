"""Unit tests for src/models/train.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from src.data.features import split_features_target
from src.models.train import (
    ESTIMATOR_STEP,
    MODEL_TYPES,
    _scale_pos_weight,
    train_model,
    tune_hyperparams,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def tune_xy() -> tuple[pd.DataFrame, pd.Series]:
    """Pre-split (X, y) sized for StratifiedKFold(n_splits=5) tuning.

    Thirty rows with 10 positives / 20 negatives, so every fold holds at
    least two samples of each class. ``X`` carries only the raw feature
    schema (no ID/sub-label/target columns), exactly as
    :func:`split_features_target` would emit, so it feeds the preprocessing
    pipeline directly. Numeric columns are seeded for determinism and the
    process temperature stays above the air temperature on every row.
    """
    n = 30
    rng = np.random.default_rng(42)
    air = rng.normal(298.5, 0.5, n)
    x = pd.DataFrame(
        {
            "Type": [["L", "M", "H"][i % 3] for i in range(n)],
            "Air temperature [K]": air,
            "Process temperature [K]": air + rng.uniform(8.0, 12.0, n),
            "Rotational speed [rpm]": rng.normal(1500.0, 100.0, n),
            "Torque [Nm]": rng.normal(40.0, 8.0, n),
            "Tool wear [min]": rng.integers(0, 250, n).astype(float),
        }
    )
    y = pd.Series([1] * 10 + [0] * 20, name="Machine failure")
    return x, y


# ---------------------------------------------------------------------------
# _scale_pos_weight
# ---------------------------------------------------------------------------


def test_scale_pos_weight_balanced_returns_ratio() -> None:
    """_scale_pos_weight returns negatives / positives."""
    y = pd.Series([1] * 10 + [0] * 20)
    np.testing.assert_allclose(_scale_pos_weight(y), 2.0)


def test_scale_pos_weight_no_positives_returns_one_point_zero() -> None:
    """_scale_pos_weight falls back to 1.0 when there are no positives."""
    y = pd.Series([0, 0, 0, 0])
    np.testing.assert_allclose(_scale_pos_weight(y), 1.0)


# ---------------------------------------------------------------------------
# train_model
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("model_type", MODEL_TYPES)
def test_train_model_returns_fitted_pipeline(
    sample_raw_df: pd.DataFrame, model_type: str
) -> None:
    """train_model returns a fitted Pipeline whose final step is the estimator."""
    x, y = split_features_target(sample_raw_df)
    pipeline = train_model(x, y, model_type)
    assert isinstance(pipeline, Pipeline)
    assert pipeline.steps[-1][0] == ESTIMATOR_STEP
    # A fitted pipeline predicts without raising.
    assert pipeline.predict(x).shape == (len(x),)


@pytest.mark.parametrize("model_type", MODEL_TYPES)
def test_train_model_predict_proba_within_unit_interval(
    sample_raw_df: pd.DataFrame, model_type: str
) -> None:
    """train_model output yields probabilities in [0, 1] with shape (n, 2)."""
    x, y = split_features_target(sample_raw_df)
    proba = train_model(x, y, model_type).predict_proba(x)
    assert proba.shape == (len(x), 2)
    assert proba.min() >= 0.0
    assert proba.max() <= 1.0


def test_train_model_unknown_type_raises(sample_raw_df: pd.DataFrame) -> None:
    """train_model raises ValueError for an unrecognised model_type."""
    x, y = split_features_target(sample_raw_df)
    with pytest.raises(ValueError, match="Unknown model_type"):
        train_model(x, y, "bogus")


def test_train_model_applies_param_overrides(sample_raw_df: pd.DataFrame) -> None:
    """train_model forwards params overrides onto the estimator."""
    x, y = split_features_target(sample_raw_df)
    pipeline = train_model(x, y, "logreg", params={"C": 0.5})
    np.testing.assert_allclose(pipeline.named_steps[ESTIMATOR_STEP].C, 0.5)


# ---------------------------------------------------------------------------
# tune_hyperparams
# ---------------------------------------------------------------------------


def test_tune_hyperparams_strips_model_prefix(
    tune_xy: tuple[pd.DataFrame, pd.Series],
) -> None:
    """tune_hyperparams returns bare param names with no 'model__' prefix."""
    x, y = tune_xy
    best = tune_hyperparams(x, y, "logreg")
    assert set(best) <= {"C"}
    assert all(not key.startswith("model__") for key in best)
    assert best["C"] in [0.01, 0.1, 1.0, 10.0]


def test_tune_hyperparams_unknown_type_raises(
    tune_xy: tuple[pd.DataFrame, pd.Series],
) -> None:
    """tune_hyperparams raises ValueError before fitting for an unknown model_type."""
    x, y = tune_xy
    with pytest.raises(ValueError, match="Unknown model_type"):
        tune_hyperparams(x, y, "bogus")


def test_tune_hyperparams_result_feeds_train_model(
    tune_xy: tuple[pd.DataFrame, pd.Series],
) -> None:
    """tune_hyperparams output is directly consumable by train_model."""
    x, y = tune_xy
    best = tune_hyperparams(x, y, "logreg")
    pipeline = train_model(x, y, "logreg", params=best)
    assert isinstance(pipeline, Pipeline)
    np.testing.assert_allclose(pipeline.named_steps[ESTIMATOR_STEP].C, best["C"])
    assert pipeline.predict_proba(x).shape == (len(x), 2)
