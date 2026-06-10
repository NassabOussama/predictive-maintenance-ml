"""FastAPI application — entry point for the prediction service.

Routes:
    GET  /health           — liveness probe
    POST /predict          — single-observation inference
    POST /predict/batch    — batch inference
"""

from __future__ import annotations

from fastapi import FastAPI

from src.api.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    HealthResponse,
    PredictRequest,
    PredictResponse,
)

app = FastAPI(
    title="Predictive Maintenance API",
    version="0.1.0",
    description="Binary machine-failure prediction backed by scikit-learn / XGBoost.",
)


@app.get("/health", response_model=HealthResponse, tags=["meta"])
async def health() -> HealthResponse:
    """Return API liveness status and the currently loaded model version."""
    raise NotImplementedError("Implement in Session 12 API")


@app.post("/predict", response_model=PredictResponse, tags=["inference"])
async def predict(request: PredictRequest) -> PredictResponse:
    """Predict failure probability for a single sensor reading."""
    raise NotImplementedError("Implement in Session 12 API")


@app.post("/predict/batch", response_model=BatchPredictResponse, tags=["inference"])
async def predict_batch(request: BatchPredictRequest) -> BatchPredictResponse:
    """Predict failure probabilities for a batch of sensor readings."""
    raise NotImplementedError("Implement in Session 12 API")
