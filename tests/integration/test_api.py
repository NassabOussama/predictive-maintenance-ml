"""Integration tests for the FastAPI prediction endpoints.

Uses httpx.AsyncClient with the ASGI app directly — no real network or
running server required.
"""

from __future__ import annotations

import pytest
from httpx import ASGITransport, AsyncClient

from src.api.main import app


@pytest.mark.skip(reason="Endpoint implementation comes in Session 12")
@pytest.mark.asyncio
async def test_health_returns_ok() -> None:
    """GET /health should return HTTP 200 with status='ok'."""
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


@pytest.mark.asyncio
async def test_predict_returns_failure_probability() -> None:
    """POST /predict should return a failure_probability float in [0, 1]."""
    ...


@pytest.mark.asyncio
async def test_predict_batch_returns_one_result_per_item() -> None:
    """POST /predict/batch should return exactly as many predictions as items sent."""
    ...
