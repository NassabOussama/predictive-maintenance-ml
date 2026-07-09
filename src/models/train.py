"""Model training and hyperparameter tuning.

Supports three estimator families:
- LogisticRegression  (class_weight='balanced')
- RandomForestClassifier  (class_weight='balanced')
- XGBClassifier  (scale_pos_weight derived from label ratio)

All tuning uses stratified 5-fold CV; primary metric is ROC-AUC. Every
estimator is appended as the final step of the preprocessing Pipeline from
:func:`src.data.features.build_preprocessing_pipeline`, so the returned object
is a single fitted Pipeline that takes raw (post-split) features end to end.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.config import settings
from src.data.features import build_preprocessing_pipeline

#: Recognised ``model_type`` values accepted across this module.
MODEL_TYPES: tuple[str, ...] = ("logreg", "random_forest", "xgboost")

#: Name of the final estimator step inside the assembled Pipeline.
ESTIMATOR_STEP: str = "model"

#: Hyperparameter grids for :func:`tune_hyperparams`. Keys are bare estimator
#: parameter names; they are prefixed with ``model__`` before the grid search.
_PARAM_GRIDS: dict[str, dict[str, list[Any]]] = {
    "logreg": {"C": [0.01, 0.1, 1.0, 10.0]},
    "random_forest": {
        "n_estimators": [100, 200],
        "max_depth": [None, 10, 20],
    },
    "xgboost": {
        "n_estimators": [100, 200],
        "max_depth": [3, 5],
        "learning_rate": [0.05, 0.1],
    },
}


def _scale_pos_weight(y_train: pd.Series) -> float:
    """Return the XGBoost ``scale_pos_weight`` (negatives / positives).

    Args:
        y_train: Binary target Series.

    Returns:
        Ratio of negative to positive samples; ``1.0`` if there are no
        positives (degenerate, but avoids division by zero).
    """
    positives = int((y_train == 1).sum())
    negatives = int((y_train == 0).sum())
    return negatives / positives if positives else 1.0


def _build_estimator(
    model_type: str,
    params: dict[str, Any] | None,
    y_train: pd.Series,
) -> LogisticRegression | RandomForestClassifier | XGBClassifier:
    """Instantiate a class-imbalance-aware estimator for *model_type*.

    LogReg and RandomForest use ``class_weight='balanced'``; XGBoost uses
    ``scale_pos_weight`` derived from the training label ratio. The fixed
    random seed comes from :data:`src.config.settings`.

    Args:
        model_type: One of :data:`MODEL_TYPES`.
        params: Estimator hyperparameters overriding the defaults; may be None.
        y_train: Training target, used to derive XGBoost's positive weight.

    Returns:
        An unfitted estimator instance.

    Raises:
        ValueError: If *model_type* is not recognised.
    """
    overrides = dict(params or {})
    seed = settings.random_seed

    if model_type == "logreg":
        return LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=seed,
            **overrides,
        )
    if model_type == "random_forest":
        return RandomForestClassifier(
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
            **overrides,
        )
    if model_type == "xgboost":
        return XGBClassifier(
            scale_pos_weight=_scale_pos_weight(y_train),
            random_state=seed,
            eval_metric="logloss",
            n_jobs=-1,
            **overrides,
        )
    raise ValueError(
        f"Unknown model_type {model_type!r}; expected one of {MODEL_TYPES}."
    )


def _assemble_pipeline(
    model_type: str,
    params: dict[str, Any] | None,
    y_train: pd.Series,
) -> Pipeline:
    """Return an unfitted Pipeline: preprocessing steps + estimator.

    ``build_preprocessing_pipeline`` returns a fresh Pipeline on every call, so
    appending the estimator step mutates only this local instance.

    Args:
        model_type: One of :data:`MODEL_TYPES`.
        params: Estimator hyperparameters; may be None.
        y_train: Training target (for XGBoost's positive weight).

    Returns:
        Unfitted sklearn Pipeline with the estimator as the final step.

    Raises:
        ValueError: If *model_type* is not recognised.
    """
    pipeline = build_preprocessing_pipeline()
    estimator = _build_estimator(model_type, params, y_train)
    pipeline.steps.append((ESTIMATOR_STEP, estimator))
    return pipeline


def train_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_type: str,
    params: dict[str, Any] | None = None,
) -> Pipeline:
    """Fit a full sklearn Pipeline (preprocessing + estimator) on the training data.

    Args:
        X_train: Feature DataFrame (pre-split, post-engineering).
        y_train: Binary target Series.
        model_type: One of 'logreg', 'random_forest', 'xgboost'.
        params: Estimator hyperparameters; defaults to sensible baseline if None.

    Returns:
        Fitted sklearn Pipeline ready for inference.

    Raises:
        ValueError: If *model_type* is not recognised.
    """
    pipeline = _assemble_pipeline(model_type, params, y_train)
    pipeline.fit(X_train, y_train)
    return pipeline


def tune_hyperparams(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_type: str,
) -> dict[str, Any]:
    """Run GridSearchCV to find the best hyperparameters for *model_type*.

    Uses stratified 5-fold CV, scoring='roc_auc'.

    Args:
        X_train: Feature DataFrame.
        y_train: Binary target Series.
        model_type: One of 'logreg', 'random_forest', 'xgboost'.

    Returns:
        Dict of best hyperparameter values (ready to pass to :func:`train_model`).

    Raises:
        ValueError: If *model_type* is not recognised.
    """
    if model_type not in MODEL_TYPES:
        raise ValueError(
            f"Unknown model_type {model_type!r}; expected one of {MODEL_TYPES}."
        )

    pipeline = _assemble_pipeline(model_type, params=None, y_train=y_train)
    param_grid = {
        f"{ESTIMATOR_STEP}__{name}": values
        for name, values in _PARAM_GRIDS[model_type].items()
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=settings.random_seed)
    search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring="roc_auc",
        cv=cv,
        n_jobs=-1,
        refit=True,
    )
    search.fit(X_train, y_train)

    # Strip the ``model__`` prefix so results feed straight into train_model.
    prefix = f"{ESTIMATOR_STEP}__"
    return {
        key[len(prefix) :] if key.startswith(prefix) else key: value
        for key, value in search.best_params_.items()
    }
