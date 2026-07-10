"""Raw data loading and schema validation for the AI4I 2020 dataset."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS: frozenset[str] = frozenset(
    {
        "UDI",
        "Product ID",
        "Type",
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
        "Machine failure",
        "TWF",
        "HDF",
        "PWF",
        "OSF",
        "RNF",
    }
)


def load_raw(path: Path | str) -> pd.DataFrame:
    """Load the raw AI4I 2020 CSV from disk.

    Args:
        path: Filesystem path to the raw CSV file.

    Returns:
        DataFrame with all original columns, dtypes as inferred by pandas.

    Raises:
        FileNotFoundError: If *path* does not exist.
    """
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"No raw dataset at {csv_path}")
    return pd.read_csv(csv_path)


def validate_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Assert that *df* contains all expected AI4I 2020 columns.

    Extra columns are permitted; only absences are an error.

    Args:
        df: Raw DataFrame to validate.

    Returns:
        The same DataFrame unchanged if validation passes.

    Raises:
        ValueError: If one or more required columns are missing.
    """
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    return df
