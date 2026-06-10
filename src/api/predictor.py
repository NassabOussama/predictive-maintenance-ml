"""Inference wrapper — loads the trained Pipeline once at API startup.

Designed to be instantiated as a module-level singleton so the model is
read from disk only once per process, not on every request.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


class Predictor:
    """Wraps a serialised sklearn Pipeline and exposes a predict interface."""

    def __init__(self, model_path: Path) -> None:
        """Load the serialised Pipeline artifact from *model_path*.

        Args:
            model_path: Path to the .pkl / .joblib model file.

        Raises:
            FileNotFoundError: If *model_path* does not exist.
        """
        ...

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        """Return per-row failure probabilities.

        Args:
            features: DataFrame whose columns match the raw API request fields
                before any feature engineering is applied.

        Returns:
            1-D float array of failure probabilities, length == len(features).
        """
        raise NotImplementedError("Implement in Session 12 API")

    @property
    def model_version(self) -> str:
        """Version string derived from the artifact filename stem.

        Returns:
            String in the form ``{model_type}__{timestamp}``.
        """
        raise NotImplementedError("Implement in Session 12 API")
