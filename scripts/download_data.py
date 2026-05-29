"""Download the AI4I 2020 Predictive Maintenance Dataset from the UCI ML repository.

Usage:
    python scripts/download_data.py
"""

from __future__ import annotations

from pathlib import Path


def download_dataset(output_path: Path) -> None:
    """Fetch the AI4I 2020 CSV from UCI and write it to *output_path*.

    Args:
        output_path: Destination path for the downloaded CSV file.
            Parent directories are created if they do not exist.
    """
    ...


if __name__ == "__main__":
    from src.config import settings

    download_dataset(settings.raw_data_path)
