"""Feature engineering for the AI4I 2020 Predictive Maintenance Dataset.

Defines the column-name constants, pure helpers for the three engineered
features (temp_delta, power, tool_wear_torque), the leakage/ID drop step,
the train/target split, and a sklearn Pipeline that bundles engineering,
ordinal encoding of Type, and StandardScaler over the numeric columns.

The pipeline is unfitted: callers must fit it on the training split only,
then apply to validation/test, so the scaler never sees held-out data.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OrdinalEncoder, StandardScaler

SUB_LABEL_COLS: list[str] = ["TWF", "HDF", "PWF", "OSF", "RNF"]
ID_COLS: list[str] = ["UDI", "Product ID"]
RAW_NUMERIC_COLS: list[str] = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
CATEGORICAL_COLS: list[str] = ["Type"]
TARGET_COL: str = "Machine failure"
QUALITY_ORDER: list[str] = ["L", "M", "H"]

ENGINEERED_COLS: list[str] = ["temp_delta", "power", "tool_wear_torque"]
NUMERIC_FEATURES: list[str] = RAW_NUMERIC_COLS + ENGINEERED_COLS


def _require_columns(df: pd.DataFrame, required: list[str]) -> None:
    """Raise ``ValueError`` if any of *required* are absent from *df*.

    Parameters
    ----------
    df:
        DataFrame whose columns are being validated.
    required:
        Column names that must be present.

    Raises
    ------
    ValueError
        If one or more required columns are missing, naming each one.
    """
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def compute_temp_delta(df: pd.DataFrame) -> pd.Series:
    """Return process minus air temperature, a thermal-stress proxy.

    Parameters
    ----------
    df:
        DataFrame containing ``Air temperature [K]`` and
        ``Process temperature [K]`` columns.

    Returns
    -------
    pandas.Series
        Difference (process - air) in Kelvin, aligned to *df*'s index.

    Raises
    ------
    ValueError
        If either temperature column is missing.
    """
    _require_columns(df, ["Air temperature [K]", "Process temperature [K]"])
    return df["Process temperature [K]"] - df["Air temperature [K]"]


def compute_power(df: pd.DataFrame) -> pd.Series:
    """Return mechanical power in Watts from torque and rotational speed.

    Computed as ``Torque [Nm] * (Rotational speed [rpm] * 2π / 60)``.

    Parameters
    ----------
    df:
        DataFrame containing ``Torque [Nm]`` and ``Rotational speed [rpm]``.

    Returns
    -------
    pandas.Series
        Mechanical power in Watts, aligned to *df*'s index.

    Raises
    ------
    ValueError
        If either source column is missing.
    """
    _require_columns(df, ["Torque [Nm]", "Rotational speed [rpm]"])
    angular_velocity = df["Rotational speed [rpm]"] * 2 * np.pi / 60
    return df["Torque [Nm]"] * angular_velocity


def compute_tool_wear_torque(df: pd.DataFrame) -> pd.Series:
    """Return the interaction term ``Tool wear [min] * Torque [Nm]``.

    Captures wear accumulated under load — high torque with a worn tool
    is a stronger failure signal than either feature alone.

    Parameters
    ----------
    df:
        DataFrame containing ``Tool wear [min]`` and ``Torque [Nm]``.

    Returns
    -------
    pandas.Series
        Product of tool wear and torque, aligned to *df*'s index.

    Raises
    ------
    ValueError
        If either source column is missing.
    """
    _require_columns(df, ["Tool wear [min]", "Torque [Nm]"])
    return df["Tool wear [min]"] * df["Torque [Nm]"]


def build_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of *df* with the three engineered columns appended.

    The input is not mutated. Engineered columns added: ``temp_delta``,
    ``power``, ``tool_wear_torque``. Raw columns are preserved so the
    downstream ColumnTransformer can scale them.

    Parameters
    ----------
    df:
        DataFrame containing the raw numeric columns required by the
        three ``compute_*`` helpers.

    Returns
    -------
    pandas.DataFrame
        A new DataFrame with the engineered columns added.

    Raises
    ------
    ValueError
        If any source column required by the engineered features is missing.
    """
    out = df.copy()
    out["temp_delta"] = compute_temp_delta(df)
    out["power"] = compute_power(df)
    out["tool_wear_torque"] = compute_tool_wear_torque(df)
    return out


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Drop leakage/ID columns and split into feature frame and target series.

    Removes ``UDI``, ``Product ID``, the failure-mode sub-labels
    (``TWF``/``HDF``/``PWF``/``OSF``/``RNF``), and the target column from
    *df*, returning the remaining columns as ``X`` and the target as ``y``.
    The target column must be present; ID and sub-label columns are dropped
    if present and silently ignored if not.

    Parameters
    ----------
    df:
        Raw (validated) DataFrame from :func:`src.data.loader.load_raw`.

    Returns
    -------
    tuple[pandas.DataFrame, pandas.Series]
        ``(X, y)`` where ``X`` has no target/ID/sub-label columns and
        ``y`` is the binary ``Machine failure`` series.

    Raises
    ------
    ValueError
        If the target column ``Machine failure`` is absent from *df*.
    """
    _require_columns(df, [TARGET_COL])
    drop_cols = [TARGET_COL, *ID_COLS, *SUB_LABEL_COLS]
    existing = [col for col in drop_cols if col in df.columns]
    x = df.drop(columns=existing)
    y = df[TARGET_COL]
    return x, y


def _engineered_feature_names(
    _transformer: FunctionTransformer, input_features: Sequence[str]
) -> list[str]:
    """Return the column names emitted by :func:`build_engineered_features`.

    ``FunctionTransformer`` calls this to advertise its output schema. The
    engineering step keeps every input column and appends the three
    engineered ones, so the output names are the inputs followed by
    ``ENGINEERED_COLS``.

    Parameters
    ----------
    _transformer:
        The calling ``FunctionTransformer`` (unused; required by the API).
    input_features:
        Names of the columns entering the transformer.

    Returns
    -------
    list[str]
        Input feature names followed by the engineered column names.
    """
    return list(input_features) + ENGINEERED_COLS


def build_preprocessing_pipeline() -> Pipeline:
    """Return an unfitted sklearn Pipeline: engineering -> encode + scale.

    The pipeline expects an input frame already stripped of leakage/ID
    columns and the target (see :func:`split_features_target`). It performs:

    1. ``FunctionTransformer`` wrapping :func:`build_engineered_features`
       to append ``temp_delta``, ``power``, ``tool_wear_torque``.
    2. ``ColumnTransformer`` ordinal-encoding ``Type`` with the explicit
       order ``L < M < H`` and ``StandardScaler``-ing all eight numeric
       columns (5 raw + 3 engineered). ``remainder="drop"`` makes the
       kept-column set explicit.

    Returns
    -------
    sklearn.pipeline.Pipeline
        Unfitted pipeline. Fit on the training split only so the scaler
        never sees held-out data.
    """
    # feature_names_out advertises the true output schema (inputs + 3
    # engineered columns). Required since sklearn >=1.5, which errors when a
    # FunctionTransformer's DataFrame output disagrees with the names it
    # declares. Keeps pipeline.get_feature_names_out() accurate for SHAP,
    # MLflow logging, and feature-importance reporting.
    engineer = FunctionTransformer(
        func=build_engineered_features,
        feature_names_out=_engineered_feature_names,
        validate=False,
    )
    # TODO Session 12: revisit handle_unknown for production-time tolerance (use_encoded_value=-1)
    preprocess = ColumnTransformer(
        transformers=[
            (
                "type_ord",
                OrdinalEncoder(categories=[QUALITY_ORDER], handle_unknown="error"),
                CATEGORICAL_COLS,
            ),
            ("num", StandardScaler(), NUMERIC_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return Pipeline(steps=[("engineer", engineer), ("preprocess", preprocess)])
