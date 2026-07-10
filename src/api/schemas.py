"""Pydantic request / response models for the prediction API.

Matches the API contract defined in CLAUDE.md.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    """Single-observation prediction request."""

    type: str = Field(..., description="Machine quality tier: 'L', 'M', or 'H'")
    air_temperature_k: float = Field(..., description="Air temperature in Kelvin")
    process_temperature_k: float = Field(
        ..., description="Process temperature in Kelvin"
    )
    rotational_speed_rpm: float = Field(..., description="Rotational speed in RPM")
    torque_nm: float = Field(..., description="Torque in Newton-metres")
    tool_wear_min: float = Field(..., description="Tool wear time in minutes")


class PredictResponse(BaseModel):
    """Single-observation prediction response."""

    failure_probability: float
    predicted_failure: bool
    threshold_used: float
    model_version: str


class BatchPredictRequest(BaseModel):
    """Batch prediction request — list of sensor readings."""

    items: list[PredictRequest]


class BatchPredictResponse(BaseModel):
    """Batch prediction response — one entry per input item."""

    predictions: list[PredictResponse]


class HealthResponse(BaseModel):
    """Health-check response."""

    status: str
    model_version: str
    default_threshold: float
