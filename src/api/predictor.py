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

#: Operating threshold used when the sidecar carries no F1-optimal
#: ``best_threshold``. Matches :data:`src.models.evaluate.DEFAULT_THRESHOLD` and
#: the API contract's documented default.
FALLBACK_THRESHOLD: float = 0.5


class Predictor:
    """Wraps a serialised sklearn Pipeline and exposes a predict interface."""

    def __init__(self, model_path: Path) -> None:
        """Load the serialised Pipeline artifact from *model_path*.

        The sidecar that :mod:`src.models.registry` writes beside every artifact
        is read exactly once here, and both the ``model_version`` and the
        F1-optimal ``best_threshold`` are resolved from that single snapshot (a
        dual read could race against a concurrent promotion). The sidecar matters
        for the champion slot — ``best_model.pkl`` has a version-free stem, but
        its sidecar preserves the original run name (e.g. ``xgboost__...``) and
        the tuned operating threshold.

        Args:
            model_path: Path to the .pkl / .joblib model file.

        Raises:
            FileNotFoundError: If *model_path* does not exist.
        """
        self._pipeline = load_model(model_path)
        metadata = self._read_metadata(model_path)
        self._model_version = self._resolve_version(metadata, model_path)
        self._best_threshold = self._resolve_threshold(metadata)

    @staticmethod
    def _read_metadata(model_path: Path) -> dict[str, object]:
        """Return the sidecar contents, or an empty dict when no sidecar exists."""
        try:
            return load_metadata(model_path)
        except FileNotFoundError:
            return {}

    @staticmethod
    def _resolve_version(metadata: dict[str, object], model_path: Path) -> str:
        """Return the sidecar ``model_version``, or the filename stem if absent."""
        version = metadata.get("model_version")
        return str(version) if version is not None else model_path.stem

    @staticmethod
    def _resolve_threshold(metadata: dict[str, object]) -> float:
        """Return the sidecar's F1-optimal ``best_threshold``.

        Falls back to :data:`FALLBACK_THRESHOLD` whenever the value is
        unavailable or unusable — no sidecar, no ``metrics`` block, no
        ``best_threshold`` key, or a non-numeric value.
        """
        metrics = metadata.get("metrics")
        if not isinstance(metrics, dict):
            return FALLBACK_THRESHOLD
        try:
            return float(metrics["best_threshold"])
        except (KeyError, TypeError, ValueError):
            return FALLBACK_THRESHOLD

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

    @property
    def best_threshold(self) -> float:
        """Default operating threshold for the failure class.

        This is the F1-optimal threshold recorded in the sidecar at training
        time (Session 10's tuning), so the API serves at the tuned operating
        point rather than a naive 0.5. Callers may still override it per request.

        Returns:
            The sidecar ``metrics.best_threshold`` when present and numeric,
            otherwise :data:`FALLBACK_THRESHOLD`.
        """
        return self._best_threshold
