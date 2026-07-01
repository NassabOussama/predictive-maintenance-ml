"""Unit tests for src/data/features.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from src.data.features import (
    ENGINEERED_COLS,
    ID_COLS,
    SUB_LABEL_COLS,
    TARGET_COL,
    build_engineered_features,
    build_preprocessing_pipeline,
    compute_power,
    compute_temp_delta,
    compute_tool_wear_torque,
    split_features_target,
)

# ---------------------------------------------------------------------------
# compute_temp_delta
# ---------------------------------------------------------------------------


def test_compute_temp_delta_correct_values() -> None:
    """compute_temp_delta returns process minus air temperature."""
    df = pd.DataFrame(
        {
            "Air temperature [K]": [300.5, 298.0],
            "Process temperature [K]": [310.5, 309.0],
        }
    )
    np.testing.assert_allclose(
        compute_temp_delta(df).to_numpy(), np.array([10.0, 11.0])
    )


def test_compute_temp_delta_missing_column_raises() -> None:
    """compute_temp_delta raises ValueError when a temperature column is absent."""
    df = pd.DataFrame({"Air temperature [K]": [300.0]})
    with pytest.raises(ValueError, match="Missing required columns"):
        compute_temp_delta(df)


# ---------------------------------------------------------------------------
# compute_power
# ---------------------------------------------------------------------------


def test_compute_power_correct_value() -> None:
    """compute_power returns torque * angular velocity (2*pi*rpm/60) in Watts."""
    df = pd.DataFrame(
        {
            "Rotational speed [rpm]": [1500, 600],
            "Torque [Nm]": [40.0, 10.0],
        }
    )
    expected = np.array([2000 * np.pi, 200 * np.pi])
    np.testing.assert_allclose(compute_power(df).to_numpy(), expected)


def test_compute_power_missing_column_raises() -> None:
    """compute_power raises ValueError when torque or rotational speed is absent."""
    df = pd.DataFrame({"Torque [Nm]": [40.0]})
    with pytest.raises(ValueError, match="Missing required columns"):
        compute_power(df)


# ---------------------------------------------------------------------------
# compute_tool_wear_torque
# ---------------------------------------------------------------------------


def test_compute_tool_wear_torque_correct_values() -> None:
    """compute_tool_wear_torque returns tool wear times torque."""
    df = pd.DataFrame(
        {
            "Tool wear [min]": [100, 200],
            "Torque [Nm]": [40.0, 10.0],
        }
    )
    np.testing.assert_allclose(
        compute_tool_wear_torque(df).to_numpy(), np.array([4000.0, 2000.0])
    )


def test_compute_tool_wear_torque_missing_column_raises() -> None:
    """compute_tool_wear_torque raises ValueError when wear or torque is absent."""
    df = pd.DataFrame({"Tool wear [min]": [100]})
    with pytest.raises(ValueError, match="Missing required columns"):
        compute_tool_wear_torque(df)


# ---------------------------------------------------------------------------
# build_engineered_features
# ---------------------------------------------------------------------------


def test_build_engineered_features_adds_expected_columns(
    sample_raw_df: pd.DataFrame,
) -> None:
    """build_engineered_features appends the 3 engineered columns to the originals."""
    out = build_engineered_features(sample_raw_df)
    assert list(out.columns) == list(sample_raw_df.columns) + ENGINEERED_COLS


def test_build_engineered_features_does_not_mutate_input(
    sample_raw_df: pd.DataFrame,
) -> None:
    """build_engineered_features must not mutate the caller's DataFrame."""
    before = sample_raw_df.copy(deep=True)
    out = build_engineered_features(sample_raw_df)
    assert all(col not in sample_raw_df.columns for col in ENGINEERED_COLS)
    pd.testing.assert_frame_equal(sample_raw_df, before)
    # Mutating the output must not reach back into the input.
    out.loc[out.index[0], "Torque [Nm]"] = -999.0
    pd.testing.assert_frame_equal(sample_raw_df, before)


def test_build_engineered_features_values_match_compute_helpers(
    sample_raw_df: pd.DataFrame,
) -> None:
    """Engineered columns equal the standalone compute_* helper outputs."""
    out = build_engineered_features(sample_raw_df)
    np.testing.assert_allclose(
        out["temp_delta"].to_numpy(), compute_temp_delta(sample_raw_df).to_numpy()
    )
    np.testing.assert_allclose(
        out["power"].to_numpy(), compute_power(sample_raw_df).to_numpy()
    )
    np.testing.assert_allclose(
        out["tool_wear_torque"].to_numpy(),
        compute_tool_wear_torque(sample_raw_df).to_numpy(),
    )


# ---------------------------------------------------------------------------
# split_features_target
# ---------------------------------------------------------------------------


def test_split_features_target_returns_x_and_y(
    sample_raw_df: pd.DataFrame,
) -> None:
    """split_features_target returns an (X frame, y series) with aligned shapes."""
    x, y = split_features_target(sample_raw_df)
    assert isinstance(x, pd.DataFrame)
    assert isinstance(y, pd.Series)
    assert x.shape == (10, 6)
    assert y.shape == (10,)


def test_split_features_target_x_excludes_leakage_and_id_columns(
    sample_raw_df: pd.DataFrame,
) -> None:
    """X drops target, IDs, and failure-mode sub-labels but keeps Type."""
    x, _ = split_features_target(sample_raw_df)
    dropped = {TARGET_COL, *ID_COLS, *SUB_LABEL_COLS}
    assert dropped.isdisjoint(x.columns)
    assert "Type" in x.columns


def test_split_features_target_y_is_machine_failure(
    sample_raw_df: pd.DataFrame,
) -> None:
    """y is exactly the Machine failure column."""
    _, y = split_features_target(sample_raw_df)
    assert y.name == TARGET_COL
    pd.testing.assert_series_equal(y, sample_raw_df[TARGET_COL])


def test_split_features_target_missing_target_raises() -> None:
    """split_features_target raises ValueError when the target column is absent."""
    df = pd.DataFrame({"Type": ["L"], "Torque [Nm]": [40.0]})
    with pytest.raises(ValueError, match="Missing required columns"):
        split_features_target(df)


def test_split_features_target_lenient_when_id_columns_absent() -> None:
    """split_features_target works when ID/sub-label columns are not present."""
    df = pd.DataFrame(
        {
            "Type": ["L", "M"],
            "Air temperature [K]": [298.1, 298.2],
            "Process temperature [K]": [308.6, 308.7],
            "Rotational speed [rpm]": [1551, 1408],
            "Torque [Nm]": [42.8, 46.3],
            "Tool wear [min]": [0, 3],
            "Machine failure": [0, 1],
        }
    )
    x, y = split_features_target(df)
    assert list(x.columns) == [
        "Type",
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
    ]
    assert y.tolist() == [0, 1]


# ---------------------------------------------------------------------------
# build_preprocessing_pipeline
# ---------------------------------------------------------------------------


def test_build_preprocessing_pipeline_returns_pipeline_instance() -> None:
    """build_preprocessing_pipeline returns an sklearn Pipeline."""
    assert isinstance(build_preprocessing_pipeline(), Pipeline)


def test_build_preprocessing_pipeline_fit_transform_runs(
    sample_raw_df: pd.DataFrame,
) -> None:
    """The pipeline fits and transforms synthetic data without error."""
    x, _ = split_features_target(sample_raw_df)
    transformed = build_preprocessing_pipeline().fit_transform(x)
    assert transformed.shape[0] == len(x)


def test_build_preprocessing_pipeline_output_shape(
    sample_raw_df: pd.DataFrame,
) -> None:
    """Transformed output has 9 columns: 1 encoded Type + 8 scaled numerics."""
    x, _ = split_features_target(sample_raw_df)
    transformed = build_preprocessing_pipeline().fit_transform(x)
    assert transformed.shape == (10, 9)


def test_build_preprocessing_pipeline_type_l_maps_to_zero(
    sample_raw_df: pd.DataFrame,
) -> None:
    """Ordinal Type lands in output column 0 with L=0.0 and H=2.0."""
    x, _ = split_features_target(sample_raw_df)
    transformed = build_preprocessing_pipeline().fit_transform(x)
    # Fixture row 0 is Type 'L'; row 4 is Type 'H'.
    assert transformed[0, 0] == 0.0
    assert transformed[4, 0] == 2.0


def test_build_preprocessing_pipeline_unknown_type_raises(
    sample_raw_df: pd.DataFrame,
) -> None:
    """Fitting on an unseen Type category raises (handle_unknown='error')."""
    x, _ = split_features_target(sample_raw_df)
    x = x.copy()
    x.loc[x.index[0], "Type"] = "X"
    with pytest.raises(ValueError, match="unknown categories"):
        build_preprocessing_pipeline().fit(x)


def test_build_preprocessing_pipeline_scales_numerics_to_unit_variance(
    sample_raw_df: pd.DataFrame,
) -> None:
    """StandardScaler yields ~zero-mean, ~unit-variance numeric columns."""
    x, _ = split_features_target(sample_raw_df)
    transformed = build_preprocessing_pipeline().fit_transform(x)
    numerics = transformed[:, 1:]  # columns 1-8 are the scaled numerics
    np.testing.assert_allclose(numerics.mean(axis=0), np.zeros(8), atol=1e-9)
    np.testing.assert_allclose(numerics.std(axis=0), np.ones(8), atol=1e-9)
