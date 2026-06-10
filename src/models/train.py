"""Model training and hyperparameter tuning.

Supports three estimator families:
- LogisticRegression  (class_weight='balanced')
- RandomForestClassifier  (class_weight='balanced')
- XGBClassifier  (scale_pos_weight derived from label ratio)

All tuning uses stratified 5-fold CV; primary metric is ROC-AUC.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.pipeline import Pipeline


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
    ...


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
    """
    raise NotImplementedError("Implement in Session 8 training")
