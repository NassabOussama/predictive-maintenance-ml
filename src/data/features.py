"""Feature engineering pipeline for the AI4I 2020 dataset.

Transformations applied:
- Drop leakage columns: UDI, Product ID, TWF, HDF, PWF, OSF, RNF
- Ordinal-encode Type: L=0, M=1, H=2
- Derive temp_delta, power, tool_wear_torque
- StandardScaler on all numeric features (fitted on train split only)
"""

from __future__ import annotations

import pandas as pd
from sklearn.pipeline import Pipeline


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Apply the full feature engineering spec and return X, y.

    Args:
        df: Validated raw DataFrame from :func:`src.data.loader.load_raw`.

    Returns:
        Tuple of (feature DataFrame, binary target Series named 'Machine failure').

    Raises:
        ValueError: If a required source column is absent from *df*.
    """
    raise NotImplementedError("Implement in Session 7 feature engineering")


def make_preprocessing_pipeline() -> Pipeline:
    """Construct an unfitted sklearn Pipeline covering encoding and scaling.

    The pipeline is designed to be composed inside a larger estimator pipeline
    so that the scaler is always fitted on training data only.

    Returns:
        Unfitted sklearn Pipeline.
    """
    ...
