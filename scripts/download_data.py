"""Download the AI4I 2020 Predictive Maintenance Dataset from the UCI ML repository.

Fetches the dataset zip from UCI, extracts the CSV, verifies its SHA256 hash to
catch corruption, and writes it to the path defined in ``settings.raw_data_path``.
The download is idempotent: if the target CSV already exists it is left untouched.

Usage:
    python -m scripts.download_data
"""

from __future__ import annotations

import hashlib
import io
import zipfile
from pathlib import Path

import requests

DATASET_URL = (
    "https://archive.ics.uci.edu/static/public/601/"
    "ai4i+2020+predictive+maintenance+dataset.zip"
)

# Expected SHA256 of the extracted CSV. Leave empty until you have run the
# download once: the script prints the computed hash, which you then paste here.
# Once set, every subsequent download is verified against it to catch corruption.
EXPECTED_SHA256 = "dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e"

DOWNLOAD_TIMEOUT_SECONDS = 60


def compute_sha256(data: bytes) -> str:
    """Return the hexadecimal SHA256 digest of *data*.

    Args:
        data: Raw bytes to hash.

    Returns:
        The lowercase hex-encoded SHA256 digest.
    """
    return hashlib.sha256(data).hexdigest()


def _extract_csv_bytes(zip_bytes: bytes) -> bytes:
    """Return the bytes of the single CSV member inside a zip archive.

    Args:
        zip_bytes: The raw bytes of the downloaded zip file.

    Returns:
        The raw bytes of the first ``.csv`` member found in the archive.

    Raises:
        FileNotFoundError: If the archive contains no ``.csv`` member.
    """
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as archive:
        csv_names = [
            name for name in archive.namelist() if name.lower().endswith(".csv")
        ]
        if not csv_names:
            raise FileNotFoundError(
                f"No .csv member found in archive; contents: {archive.namelist()}"
            )
        return archive.read(csv_names[0])


def download_dataset(
    output_path: Path,
    *,
    url: str = DATASET_URL,
    expected_sha256: str = EXPECTED_SHA256,
) -> Path:
    """Fetch the AI4I 2020 CSV from UCI and write it to *output_path*.

    The function is idempotent: if *output_path* already exists, the download is
    skipped. Otherwise the zip is fetched, the CSV extracted, its SHA256 verified
    (when *expected_sha256* is set), and the bytes written to disk. Parent
    directories are created as needed.

    Args:
        output_path: Destination path for the downloaded CSV file.
        url: Source URL of the dataset zip archive.
        expected_sha256: Expected SHA256 of the extracted CSV. When non-empty the
            computed digest must match or a ``ValueError`` is raised. When empty,
            the computed digest is printed instead so it can be recorded.

    Returns:
        The path the CSV was written to (or already existed at).

    Raises:
        ValueError: If *expected_sha256* is set and does not match the download.
        requests.HTTPError: If the HTTP request returns an error status.
        FileNotFoundError: If the archive contains no CSV member.
    """
    if output_path.exists():
        print(f"[skip] Dataset already present at {output_path} — nothing to do.")
        return output_path

    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[download] Fetching dataset from {url}")
    response = requests.get(url, timeout=DOWNLOAD_TIMEOUT_SECONDS)
    response.raise_for_status()
    print(f"[download] Received {len(response.content):,} bytes.")

    print("[extract] Reading CSV from zip archive.")
    csv_bytes = _extract_csv_bytes(response.content)

    print("[verify] Computing SHA256 of extracted CSV.")
    digest = compute_sha256(csv_bytes)
    if expected_sha256:
        if digest != expected_sha256:
            raise ValueError(
                "SHA256 mismatch — download may be corrupt.\n"
                f"  expected: {expected_sha256}\n"
                f"  actual:   {digest}"
            )
        print(f"[verify] SHA256 OK: {digest}")
    else:
        print(
            "[verify] No EXPECTED_SHA256 set. Computed digest below — paste it "
            "into the constant to enable integrity checks:\n"
            f"         {digest}"
        )

    output_path.write_bytes(csv_bytes)
    print(f"[done] Wrote {len(csv_bytes):,} bytes to {output_path}")
    return output_path


if __name__ == "__main__":
    from src.config import settings

    download_dataset(settings.raw_data_path)
