"""Unit tests for src/api/schemas.py."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.api.schemas import BatchPredictRequest, PredictRequest

_VALID_PAYLOAD: dict[str, object] = {
    "type": "M",
    "air_temperature_k": 298.1,
    "process_temperature_k": 308.6,
    "rotational_speed_rpm": 1551,
    "torque_nm": 42.8,
    "tool_wear_min": 0,
}


def test_predict_request_valid_payload_accepted() -> None:
    """PredictRequest should parse a fully valid sensor reading dict."""
    request = PredictRequest(**_VALID_PAYLOAD)

    assert request.type == "M"
    assert request.air_temperature_k == 298.1
    assert request.rotational_speed_rpm == 1551.0


def test_predict_request_missing_field_raises_validation_error() -> None:
    """PredictRequest should raise ValidationError when a required field is absent."""
    payload = {k: v for k, v in _VALID_PAYLOAD.items() if k != "torque_nm"}

    with pytest.raises(ValidationError):
        PredictRequest(**payload)


def test_predict_request_invalid_type_field_raises_validation_error() -> None:
    """PredictRequest should raise ValidationError for a non-string type field."""
    payload = {**_VALID_PAYLOAD, "type": ["M"]}

    with pytest.raises(ValidationError):
        PredictRequest(**payload)


def test_batch_predict_request_empty_items_accepted() -> None:
    """BatchPredictRequest should accept an empty items list without error."""
    request = BatchPredictRequest(items=[])

    assert request.items == []
