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
    """
    ...


def validate_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Assert that *df* contains all expected AI4I 2020 columns.

    Args:
        df: Raw DataFrame to validate.

    Returns:
        The same DataFrame unchanged if validation passes.

    Raises:
        ValueError: If one or more required columns are missing.
    """
    ...
