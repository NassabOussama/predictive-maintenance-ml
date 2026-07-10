"""Unit tests for src/data/loader.py."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.data.loader import REQUIRED_COLUMNS, load_raw, validate_schema


def _write_csv(df: pd.DataFrame, path: Path) -> Path:
    """Write *df* to *path* as CSV and return the path."""
    df.to_csv(path, index=False)
    return path


class TestLoadRaw:
    """Tests for :func:`load_raw`."""

    def test_load_raw_valid_csv_returns_all_columns(
        self, sample_raw_df: pd.DataFrame, tmp_path: Path
    ) -> None:
        csv_path = _write_csv(sample_raw_df, tmp_path / "ai4i2020.csv")

        loaded = load_raw(csv_path)

        assert list(loaded.columns) == list(sample_raw_df.columns)
        assert len(loaded) == len(sample_raw_df)

    def test_load_raw_valid_csv_roundtrips_values(
        self, sample_raw_df: pd.DataFrame, tmp_path: Path
    ) -> None:
        csv_path = _write_csv(sample_raw_df, tmp_path / "ai4i2020.csv")

        loaded = load_raw(csv_path)

        pd.testing.assert_frame_equal(loaded, sample_raw_df)

    def test_load_raw_str_path_returns_dataframe(
        self, sample_raw_df: pd.DataFrame, tmp_path: Path
    ) -> None:
        csv_path = _write_csv(sample_raw_df, tmp_path / "ai4i2020.csv")

        loaded = load_raw(str(csv_path))

        assert isinstance(loaded, pd.DataFrame)
        assert len(loaded) == len(sample_raw_df)

    def test_load_raw_infers_numeric_dtypes(
        self, sample_raw_df: pd.DataFrame, tmp_path: Path
    ) -> None:
        csv_path = _write_csv(sample_raw_df, tmp_path / "ai4i2020.csv")

        loaded = load_raw(csv_path)

        assert pd.api.types.is_float_dtype(loaded["Air temperature [K]"])
        assert pd.api.types.is_integer_dtype(loaded["Machine failure"])
        assert pd.api.types.is_object_dtype(loaded["Type"])

    def test_load_raw_missing_file_raises_file_not_found(self, tmp_path: Path) -> None:
        missing = tmp_path / "absent.csv"

        with pytest.raises(FileNotFoundError, match=r"No raw dataset at"):
            load_raw(missing)

    def test_load_raw_missing_file_names_the_path(self, tmp_path: Path) -> None:
        missing = tmp_path / "absent.csv"

        with pytest.raises(FileNotFoundError) as excinfo:
            load_raw(missing)

        assert "absent.csv" in str(excinfo.value)

    def test_load_raw_empty_csv_returns_empty_frame(self, tmp_path: Path) -> None:
        csv_path = tmp_path / "headers_only.csv"
        csv_path.write_text(",".join(sorted(REQUIRED_COLUMNS)) + "\n", encoding="utf-8")

        loaded = load_raw(csv_path)

        assert loaded.empty
        assert set(loaded.columns) == set(REQUIRED_COLUMNS)


class TestValidateSchema:
    """Tests for :func:`validate_schema`."""

    def test_validate_schema_complete_columns_returns_same_object(
        self, sample_raw_df: pd.DataFrame
    ) -> None:
        result = validate_schema(sample_raw_df)

        assert result is sample_raw_df

    def test_validate_schema_extra_columns_passes(
        self, sample_raw_df: pd.DataFrame
    ) -> None:
        augmented = sample_raw_df.assign(unexpected_column=1)

        assert validate_schema(augmented) is augmented

    def test_validate_schema_missing_column_raises_value_error(
        self, sample_raw_df: pd.DataFrame
    ) -> None:
        incomplete = sample_raw_df.drop(columns=["Torque [Nm]"])

        with pytest.raises(ValueError, match=r"Missing required columns"):
            validate_schema(incomplete)

    def test_validate_schema_missing_column_names_that_column(
        self, sample_raw_df: pd.DataFrame
    ) -> None:
        incomplete = sample_raw_df.drop(columns=["Torque [Nm]"])

        with pytest.raises(ValueError) as excinfo:
            validate_schema(incomplete)

        assert "Torque [Nm]" in str(excinfo.value)

    def test_validate_schema_multiple_missing_reported_sorted(
        self, sample_raw_df: pd.DataFrame
    ) -> None:
        incomplete = sample_raw_df.drop(columns=["Torque [Nm]", "HDF", "UDI"])

        with pytest.raises(ValueError) as excinfo:
            validate_schema(incomplete)

        assert "['HDF', 'Torque [Nm]', 'UDI']" in str(excinfo.value)

    def test_validate_schema_empty_frame_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match=r"Missing required columns"):
            validate_schema(pd.DataFrame())

    @pytest.mark.parametrize("column", sorted(REQUIRED_COLUMNS))
    def test_validate_schema_each_required_column_is_enforced(
        self, sample_raw_df: pd.DataFrame, column: str
    ) -> None:
        incomplete = sample_raw_df.drop(columns=[column])

        with pytest.raises(ValueError, match=r"Missing required columns"):
            validate_schema(incomplete)
