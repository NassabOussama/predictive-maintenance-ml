"""Single source of truth for all runtime configuration.

All paths and external service addresses are read from environment variables
(or a .env file). Paths are anchored to the project root so they resolve the
same way regardless of the process's current working directory (notebooks in
``notebooks/``, scripts in ``scripts/``, the API in ``src/api/``, etc.).
"""

from __future__ import annotations

from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Parent of src/ is the repo root — resolved at import time, independent of cwd.
PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Application settings loaded from environment variables / .env file."""

    # MLflow
    mlflow_tracking_uri: str = Field(default="sqlite:///mlruns/mlflow.db")
    mlflow_experiment_name: str = Field(default="predictive-maintenance")

    # API
    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=8000)
    model_path: Path = Field(default=PROJECT_ROOT / "models/registry/best_model.pkl")

    # Data
    raw_data_path: Path = Field(default=PROJECT_ROOT / "data/raw/ai4i2020.csv")
    processed_data_path: Path = Field(
        default=PROJECT_ROOT / "data/processed/features.parquet"
    )
    # Overrides the content hash used for the MLflow dataset_version tag. Leave
    # unset to have src.tracking hash the raw CSV instead.
    dataset_version: str | None = Field(default=None)

    # Training
    random_seed: int = Field(default=42)

    @field_validator("raw_data_path", "processed_data_path", "model_path", mode="after")
    @classmethod
    def _anchor_to_project_root(cls, value: Path) -> Path:
        """Resolve relative path overrides against PROJECT_ROOT, leave absolutes as-is."""
        return value if value.is_absolute() else (PROJECT_ROOT / value).resolve()

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )


settings = Settings()
