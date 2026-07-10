"""Integration tests for the FastAPI prediction endpoints.

Uses httpx.AsyncClient with the ASGI app directly — no real network or
running server required. The real model loader (:func:`get_predictor`) is
overridden with a stub so these tests exercise the HTTP / response-shape wiring
without needing a serialised champion artifact on disk.
"""

from __future__ import annotations

from collections.abc import AsyncIterator

import numpy as np
import pandas as pd
import pytest
from httpx import ASGITransport, AsyncClient

from src.api.main import app, get_predictor

_SAMPLE_READING = {
    "type": "M",
    "air_temperature_k": 298.1,
    "process_temperature_k": 308.6,
    "rotational_speed_rpm": 1551,
    "torque_nm": 42.8,
    "tool_wear_min": 0,
}


class _StubPredictor:
    """Duck-typed stand-in for :class:`~src.api.predictor.Predictor`.

    Returns a fixed probability for every row so threshold behaviour is
    deterministic: with ``proba=0.6`` and ``best_threshold=0.9`` the default
    prediction is *no failure*, and a ``?threshold=0.5`` override flips it.
    """

    model_version = "stub__20260101T000000"
    best_threshold = 0.9

    def __init__(self, proba: float = 0.6) -> None:
        self._proba = proba

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        return np.full(len(frame), self._proba, dtype=float)


@pytest.fixture()
async def api_client() -> AsyncIterator[AsyncClient]:
    """Async client whose app serves predictions from a stub predictor."""
    app.dependency_overrides[get_predictor] = _StubPredictor
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        yield client
    app.dependency_overrides.clear()


async def test_health_returns_ok(api_client: AsyncClient) -> None:
    """GET /health returns 200 with status ok, the model version, and the default threshold."""
    response = await api_client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_version"] == "stub__20260101T000000"
    assert body["default_threshold"] == pytest.approx(0.9)


async def test_predict_returns_failure_probability(api_client: AsyncClient) -> None:
    """POST /predict returns a probability in [0, 1] and defaults to the model's best_threshold."""
    response = await api_client.post("/predict", json=_SAMPLE_READING)

    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["failure_probability"] <= 1.0
    assert body["model_version"] == "stub__20260101T000000"
    # No ?threshold given → served at the stub's best_threshold, not 0.5.
    assert body["threshold_used"] == pytest.approx(0.9)
    # 0.6 < 0.9 → not a failure at the default operating point.
    assert body["predicted_failure"] is False


async def test_predict_threshold_override_flips_prediction(
    api_client: AsyncClient,
) -> None:
    """A ?threshold override is echoed in threshold_used and changes the decision."""
    response = await api_client.post(
        "/predict", params={"threshold": 0.5}, json=_SAMPLE_READING
    )

    assert response.status_code == 200
    body = response.json()
    assert body["threshold_used"] == pytest.approx(0.5)
    # 0.6 >= 0.5 → now a failure.
    assert body["predicted_failure"] is True


async def test_predict_threshold_out_of_range_returns_422(
    api_client: AsyncClient,
) -> None:
    """A ?threshold outside [0, 1] is rejected by Pydantic query validation."""
    response = await api_client.post(
        "/predict", params={"threshold": 1.5}, json=_SAMPLE_READING
    )

    assert response.status_code == 422


async def test_predict_batch_returns_one_result_per_item(
    api_client: AsyncClient,
) -> None:
    """POST /predict/batch returns exactly as many predictions as items sent."""
    items = [_SAMPLE_READING, _SAMPLE_READING, _SAMPLE_READING]
    response = await api_client.post("/predict/batch", json={"items": items})

    assert response.status_code == 200
    predictions = response.json()["predictions"]
    assert len(predictions) == len(items)
    assert all(p["threshold_used"] == pytest.approx(0.9) for p in predictions)


async def test_predict_batch_empty_returns_empty(api_client: AsyncClient) -> None:
    """An empty batch short-circuits to an empty prediction list."""
    response = await api_client.post("/predict/batch", json={"items": []})

    assert response.status_code == 200
    assert response.json()["predictions"] == []
