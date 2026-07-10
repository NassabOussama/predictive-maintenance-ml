"""FastAPI application — entry point for the prediction service.

Routes:
    GET  /health           — liveness probe
    POST /predict          — single-observation inference
    POST /predict/batch    — batch inference

The model is loaded lazily as a per-process singleton (see :func:`get_predictor`)
rather than at import time, so importing ``app`` never touches disk — test
collection and CI can import the app without the (gitignored) champion artifact
present.

Serving threshold: by default the API predicts at the champion's F1-optimal
``best_threshold`` (from the sidecar, resolved by :class:`Predictor`), not a
naive 0.5. Callers may override it per request with ``?threshold=``.
"""

from __future__ import annotations

from functools import lru_cache

import pandas as pd
from fastapi import Depends, FastAPI, Query

from src.api.predictor import Predictor
from src.api.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    HealthResponse,
    PredictRequest,
    PredictResponse,
)
from src.config import settings

app = FastAPI(
    title="Predictive Maintenance API",
    version="0.1.0",
    description="Binary machine-failure prediction backed by scikit-learn / XGBoost.",
)


@lru_cache(maxsize=1)
def get_predictor() -> Predictor:
    """Return the process-wide :class:`Predictor`, loading the model on first use.

    Cached so the artifact is read from disk once per process, not per request.
    Wired in as a FastAPI dependency so tests can substitute a stub via
    ``app.dependency_overrides[get_predictor]`` without a real model file. The
    path is read from :data:`~src.config.settings` at call time, honouring any
    ``MODEL_PATH`` override set before the first request.
    """
    return Predictor(settings.model_path)


def _predict_many(
    items: list[PredictRequest], predictor: Predictor, threshold: float
) -> list[PredictResponse]:
    """Score *items* at a single *threshold* and build one response per row.

    Args:
        items: Request rows to score. An empty list short-circuits to ``[]``,
            avoiding a zero-row DataFrame into the Pipeline.
        predictor: The loaded inference wrapper.
        threshold: Decision threshold applied uniformly to every row; a
            probability ``>= threshold`` is labelled a failure.

    Returns:
        One :class:`PredictResponse` per input item, in order.
    """
    if not items:
        return []
    frame = pd.DataFrame([item.model_dump() for item in items])
    probabilities = predictor.predict_proba(frame)
    return [
        PredictResponse(
            failure_probability=float(probability),
            predicted_failure=bool(probability >= threshold),
            threshold_used=threshold,
            model_version=predictor.model_version,
        )
        for probability in probabilities
    ]


@app.get("/health", response_model=HealthResponse, tags=["meta"])
async def health(
    predictor: Predictor = Depends(get_predictor),
) -> HealthResponse:
    """Return API liveness status, the loaded model version, and its default threshold.

    A failure to load the model surfaces here as a 500 — that is the intended
    observability signal for a prediction service whose liveness depends on a
    loadable artifact.
    """
    return HealthResponse(
        status="ok",
        model_version=predictor.model_version,
        default_threshold=predictor.best_threshold,
    )


@app.post("/predict", response_model=PredictResponse, tags=["inference"])
async def predict(
    request: PredictRequest,
    threshold: float | None = Query(
        None,
        ge=0.0,
        le=1.0,
        description="Override the decision threshold; defaults to the model's "
        "F1-optimal best_threshold.",
    ),
    predictor: Predictor = Depends(get_predictor),
) -> PredictResponse:
    """Predict failure probability for a single sensor reading."""
    effective_threshold = (
        threshold if threshold is not None else predictor.best_threshold
    )
    return _predict_many([request], predictor, effective_threshold)[0]


@app.post("/predict/batch", response_model=BatchPredictResponse, tags=["inference"])
async def predict_batch(
    request: BatchPredictRequest,
    threshold: float | None = Query(
        None,
        ge=0.0,
        le=1.0,
        description="Override the decision threshold, applied uniformly to the "
        "whole batch; defaults to the model's F1-optimal best_threshold.",
    ),
    predictor: Predictor = Depends(get_predictor),
) -> BatchPredictResponse:
    """Predict failure probabilities for a batch of sensor readings."""
    effective_threshold = (
        threshold if threshold is not None else predictor.best_threshold
    )
    return BatchPredictResponse(
        predictions=_predict_many(request.items, predictor, effective_threshold)
    )
