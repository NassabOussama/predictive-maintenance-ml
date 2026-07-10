"""Shared pytest fixtures for unit and integration tests."""

from __future__ import annotations

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.api.main import app
from src.data.features import build_preprocessing_pipeline, split_features_target

# ---------------------------------------------------------------------------
# Raw / feature DataFrames
# ---------------------------------------------------------------------------


@pytest.fixture()
def sample_raw_df() -> pd.DataFrame:
    """Minimal raw DataFrame matching the AI4I 2020 column schema.

    Ten rows spanning all 14 raw columns, with a mix of L/M/H quality tiers
    and two failure rows (indices 6 and 8). Process temperature exceeds air
    temperature on every row and every numeric column has non-zero variance,
    so the StandardScaler in the preprocessing pipeline is well defined.
    """
    return pd.DataFrame(
        {
            "UDI": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            "Product ID": [
                "L47181",
                "L47182",
                "M14860",
                "M14861",
                "H29424",
                "L47183",
                "M14862",
                "H29425",
                "L47184",
                "M14863",
            ],
            "Type": ["L", "L", "M", "M", "H", "L", "M", "H", "L", "M"],
            "Air temperature [K]": [
                298.1,
                298.2,
                298.1,
                298.3,
                298.5,
                298.4,
                298.6,
                298.8,
                299.0,
                299.1,
            ],
            "Process temperature [K]": [
                308.6,
                308.5,
                308.8,
                308.7,
                309.2,
                308.9,
                309.5,
                309.1,
                310.0,
                309.6,
            ],
            "Rotational speed [rpm]": [
                1551,
                1408,
                1498,
                1433,
                1620,
                1509,
                1380,
                1701,
                1550,
                1490,
            ],
            "Torque [Nm]": [42.8, 46.3, 49.4, 39.5, 30.1, 40.2, 55.1, 28.6, 43.4, 50.0],
            "Tool wear [min]": [0, 3, 5, 7, 9, 108, 200, 14, 220, 42],
            "Machine failure": [0, 0, 0, 0, 0, 0, 1, 0, 1, 0],
            "TWF": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            "HDF": [0, 0, 0, 0, 0, 0, 1, 0, 0, 0],
            "PWF": [0, 0, 0, 0, 0, 0, 0, 0, 1, 0],
            "OSF": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            "RNF": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        }
    )


@pytest.fixture()
def sample_features_df() -> pd.DataFrame:
    """Feature-engineered DataFrame ready for model input (post build_features)."""
    ...


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


@pytest.fixture()
def trained_pipeline(sample_raw_df: pd.DataFrame) -> Pipeline:
    """A tiny, fully-fitted end-to-end Pipeline (engineer -> preprocess -> model).

    Built in-process from ``sample_raw_df`` rather than a committed binary, so
    there is no artifact blob in version control and the fit is deterministic
    (seed 42). Mirrors the champion's step layout — ``build_preprocessing_pipeline``
    with a ``"model"`` estimator appended — so it exercises the same raw-column
    contract the real artifact does, using a cheap LogisticRegression.
    """
    x, y = split_features_target(sample_raw_df)
    pipeline = build_preprocessing_pipeline()
    pipeline.steps.append(
        ("model", LogisticRegression(max_iter=1000, random_state=42)),
    )
    pipeline.fit(x, y)
    return pipeline


# ---------------------------------------------------------------------------
# API client
# ---------------------------------------------------------------------------


@pytest.fixture()
def test_client() -> TestClient:
    """Synchronous FastAPI test client (no real network required)."""
    return TestClient(app)
