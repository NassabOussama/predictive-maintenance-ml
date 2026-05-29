"""Single source of truth for all runtime configuration.

All paths and external service addresses are read from environment variables
(or a .env file). Nothing is hardcoded.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables / .env file."""

    # MLflow
    mlflow_tracking_uri: str = Field(default="sqlite:///mlruns/mlflow.db")
    mlflow_experiment_name: str = Field(default="predictive-maintenance")

    # API
    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=8000)
    model_path: Path = Field(default=Path("models/registry/best_model.pkl"))

    # Data
    raw_data_path: Path = Field(default=Path("data/raw/ai4i2020.csv"))
    processed_data_path: Path = Field(default=Path("data/processed/features.parquet"))

    # Training
    random_seed: int = Field(default=42)

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )


settings = Settings()
