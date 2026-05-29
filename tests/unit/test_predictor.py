"""Unit tests for src/api/predictor.py."""

from __future__ import annotations

from pathlib import Path


def test_predictor_raises_file_not_found_for_missing_model(
    tmp_path: Path,
) -> None:
    """Predictor.__init__ should raise FileNotFoundError when the path does not exist."""
    ...


def test_predictor_predict_proba_returns_1d_array(
    tmp_path: Path,
    trained_pipeline,
) -> None:
    """predict_proba should return a 1-D float array with one value per input row."""
    ...


def test_predictor_model_version_matches_filename_stem(
    tmp_path: Path,
    trained_pipeline,
) -> None:
    """model_version should equal the filename stem of the loaded artifact."""
    ...
