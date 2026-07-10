"""Unit tests for src/api/predictor.py."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from src.api.predictor import Predictor


def _sample_request_frame() -> pd.DataFrame:
    """Two rows of snake_case API fields, matching FIELD_TO_COLUMN keys."""
    return pd.DataFrame(
        {
            "type": ["M", "L"],
            "air_temperature_k": [298.1, 298.4],
            "process_temperature_k": [308.6, 308.9],
            "rotational_speed_rpm": [1551, 1408],
            "torque_nm": [42.8, 46.3],
            "tool_wear_min": [0, 3],
        }
    )


def test_predictor_raises_file_not_found_for_missing_model(
    tmp_path: Path,
) -> None:
    """Predictor.__init__ should raise FileNotFoundError when the path does not exist."""
    with pytest.raises(FileNotFoundError):
        Predictor(tmp_path / "missing.pkl")


def test_predictor_predict_proba_returns_1d_array(
    tmp_path: Path,
    trained_pipeline: Pipeline,
) -> None:
    """predict_proba should return a 1-D float array with one value per input row."""
    model_path = tmp_path / "xgboost__20260101T000000.pkl"
    joblib.dump(trained_pipeline, model_path)

    predictor = Predictor(model_path)
    frame = _sample_request_frame()
    proba = predictor.predict_proba(frame)

    assert isinstance(proba, np.ndarray)
    assert proba.ndim == 1
    assert proba.shape == (len(frame),)
    assert np.issubdtype(proba.dtype, np.floating)
    assert np.all((proba >= 0.0) & (proba <= 1.0))


def test_predictor_model_version_reads_sidecar_not_stem(
    tmp_path: Path,
    trained_pipeline: Pipeline,
) -> None:
    """model_version should come from the sidecar, even when the stem is generic.

    The champion slot is named best_model.pkl (version-free stem); its sidecar
    carries the real run version, and that is what must be reported.
    """
    model_path = tmp_path / "best_model.pkl"
    joblib.dump(trained_pipeline, model_path)
    model_path.with_suffix(".json").write_text(
        json.dumps({"model_version": "xgboost__20260710T153032"}),
        encoding="utf-8",
    )

    predictor = Predictor(model_path)

    assert predictor.model_version == "xgboost__20260710T153032"
    assert predictor.model_version != model_path.stem


def test_predictor_model_version_falls_back_to_stem_without_sidecar(
    tmp_path: Path,
    trained_pipeline: Pipeline,
) -> None:
    """model_version should fall back to the filename stem when no sidecar exists."""
    model_path = tmp_path / "random_forest__20260101T000000.pkl"
    joblib.dump(trained_pipeline, model_path)

    predictor = Predictor(model_path)

    assert predictor.model_version == "random_forest__20260101T000000"
