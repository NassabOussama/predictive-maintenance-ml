"""Inference wrapper — loads the trained Pipeline once at API startup.

Designed to be instantiated as a module-level singleton so the model is
read from disk only once per process, not on every request.

The champion artifact is a full sklearn Pipeline (``engineer -> preprocess ->
model``) fitted on the *raw* AI4I column names (``Air temperature [K]`` etc.).
The API speaks snake_case (``air_temperature_k`` etc.), so this wrapper owns the
translation: :data:`FIELD_TO_COLUMN` renames request fields back to the columns
the Pipeline was fitted on before inference.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.models.registry import load_metadata, load_model

#: Maps :class:`~src.api.schemas.PredictRequest` field names to the raw dataset
#: columns the fitted Pipeline expects. Keeping the map here (not in the web
#: layer) makes the Predictor the single owner of the model I/O contract.
FIELD_TO_COLUMN: dict[str, str] = {
    "type": "Type",
    "air_temperature_k": "Air temperature [K]",
    "process_temperature_k": "Process temperature [K]",
    "rotational_speed_rpm": "Rotational speed [rpm]",
    "torque_nm": "Torque [Nm]",
    "tool_wear_min": "Tool wear [min]",
}


class Predictor:
    """Wraps a serialised sklearn Pipeline and exposes a predict interface."""

    def __init__(self, model_path: Path) -> None:
        """Load the serialised Pipeline artifact from *model_path*.

        The ``model_version`` is resolved once here: from the ``.json`` sidecar
        that :mod:`src.models.registry` writes beside every artifact, falling
        back to the filename stem when no sidecar exists. The sidecar matters
        for the champion slot — ``best_model.pkl`` has a version-free stem, but
        its sidecar preserves the original run name (e.g. ``xgboost__...``).

        Args:
            model_path: Path to the .pkl / .joblib model file.

        Raises:
            FileNotFoundError: If *model_path* does not exist.
        """
        self._pipeline = load_model(model_path)
        self._model_version = self._resolve_version(model_path)

    @staticmethod
    def _resolve_version(model_path: Path) -> str:
        """Return the sidecar ``model_version``, or the filename stem if absent."""
        try:
            return str(load_metadata(model_path)["model_version"])
        except (FileNotFoundError, KeyError):
            return model_path.stem

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        """Return per-row failure probabilities.

        Args:
            features: DataFrame whose columns are the snake_case API request
                fields (see :data:`FIELD_TO_COLUMN`), one row per observation.

        Returns:
            1-D float array of positive-class (failure) probabilities, length
            ``== len(features)``.
        """
        model_input = features.rename(columns=FIELD_TO_COLUMN)
        proba = self._pipeline.predict_proba(model_input)
        return np.asarray(proba)[:, 1]

    @property
    def model_version(self) -> str:
        """Version string of the loaded artifact.

        Returns:
            The sidecar ``model_version`` (``{model_type}__{timestamp}``) when a
            sidecar is present, otherwise the artifact's filename stem.
        """
        return self._model_version
