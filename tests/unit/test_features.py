"""Unit tests for src/data/features.py."""

from __future__ import annotations

import pandas as pd


def test_build_features_returns_expected_columns(
    sample_raw_df: pd.DataFrame,
) -> None:
    """build_features should produce all engineered columns in the output."""
    ...


def test_build_features_drops_leakage_columns(
    sample_raw_df: pd.DataFrame,
) -> None:
    """build_features should drop UDI, Product ID, and failure-mode sub-labels."""
    ...


def test_build_features_encodes_type_ordinally(
    sample_raw_df: pd.DataFrame,
) -> None:
    """Type column should be encoded as integers L=0, M=1, H=2."""
    ...


def test_build_features_missing_column_raises_value_error() -> None:
    """build_features should raise ValueError when a required source column is absent."""
    ...
