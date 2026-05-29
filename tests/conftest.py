"""Shared pytest fixtures for unit and integration tests."""

from __future__ import annotations

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api.main import app

# ---------------------------------------------------------------------------
# Raw / feature DataFrames
# ---------------------------------------------------------------------------


@pytest.fixture()
def sample_raw_df() -> pd.DataFrame:
    """Minimal raw DataFrame matching the AI4I 2020 column schema."""
    ...


@pytest.fixture()
def sample_features_df() -> pd.DataFrame:
    """Feature-engineered DataFrame ready for model input (post build_features)."""
    ...


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


@pytest.fixture()
def trained_pipeline():
    """Fitted sklearn Pipeline loaded from a small fixture artifact.

    The fixture artifact lives in tests/fixtures/ and is intentionally tiny
    (trained on synthetic data) so the test suite stays fast.
    """
    ...


# ---------------------------------------------------------------------------
# API client
# ---------------------------------------------------------------------------


@pytest.fixture()
def test_client() -> TestClient:
    """Synchronous FastAPI test client (no real network required)."""
    return TestClient(app)
