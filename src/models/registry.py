"""Model serialisation and champion promotion.

Artifacts are joblib-serialised sklearn Pipelines written to ``models/registry/``.
Filenames follow the MLflow run-name convention — ``{model_type}__{timestamp}`` —
so lexical sort equals chronological sort.

Every ``.pkl`` is paired with a ``.json`` sidecar holding the metadata the
artifact itself cannot express: the git SHA that produced it, when it was saved,
and the metrics it was selected on. The sidecar is what lets the API report a
``model_version`` after promotion: :func:`promote_model` copies an artifact to
the champion slot (``best_model.pkl``), a filename that carries no version, but
copies the sidecar alongside it so the original version string survives.
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
from sklearn.pipeline import Pipeline

from src.config import PROJECT_ROOT

logger = logging.getLogger(__name__)

#: Extensions for the serialised pipeline and its metadata sidecar.
ARTIFACT_SUFFIX = ".pkl"
METADATA_SUFFIX = ".json"

#: zlib level passed to ``joblib.dump``. 3 trades ~2x size for negligible time.
COMPRESS_LEVEL = 3

#: UTC timestamp used in artifact filenames; matches the MLflow run naming.
TIMESTAMP_FORMAT = "%Y%m%dT%H%M%S"

#: Seconds to wait on the ``git rev-parse`` subprocess before giving up.
_GIT_TIMEOUT = 5


def _timestamp(moment: datetime) -> str:
    """Format *moment* as the compact UTC stamp used in artifact filenames."""
    return moment.strftime(TIMESTAMP_FORMAT)


def _git_sha() -> str | None:
    """Return the current commit SHA, or ``None`` when it cannot be determined.

    Best-effort by design: a released container has no ``.git`` directory and no
    ``git`` binary, and neither is a reason to fail a model save.
    """
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
            timeout=_GIT_TIMEOUT,
        )
    except (OSError, subprocess.SubprocessError):
        logger.debug("Could not resolve git SHA; recording None.", exc_info=True)
        return None
    return completed.stdout.strip() or None


def _metadata_path(artifact_path: Path) -> Path:
    """Return the sidecar path that pairs with *artifact_path*."""
    return artifact_path.with_suffix(METADATA_SUFFIX)


def _unique_path(base: Path) -> Path:
    """Return *base*, or the first free ``{stem}-{n}`` variant if it is taken.

    Two saves inside the same second would otherwise collide and the second
    would silently overwrite a just-trained model.
    """
    if not base.exists():
        return base

    counter = 1
    while True:
        candidate = base.with_name(f"{base.stem}-{counter}{base.suffix}")
        if not candidate.exists():
            logger.warning(
                "Artifact %s already exists; saving as %s instead.",
                base.name,
                candidate.name,
            )
            return candidate
        counter += 1


def _validate_model_type(model_type: str) -> None:
    """Reject *model_type* values that would escape or corrupt the filename.

    Backslash is rejected explicitly rather than left to ``Path.name``, which is
    platform-dependent: on Windows it is a separator, but on POSIX it is an
    ordinary filename character and ``Path("a\\\\b").name`` returns it unchanged.
    The explicit check makes an artifact written on one platform valid on both.
    """
    if (
        not model_type
        or model_type != Path(model_type).name
        or "." in model_type
        or "\\" in model_type
    ):
        raise ValueError(
            f"model_type must be a bare filename component, got {model_type!r}"
        )


def save_model(
    pipeline: Pipeline,
    model_type: str,
    output_dir: Path,
    *,
    metrics: dict[str, float] | None = None,
) -> Path:
    """Serialise *pipeline* to a timestamped joblib artifact and write its sidecar.

    Filename format: ``{model_type}__{timestamp}.pkl``. If that name is taken —
    two saves within the same second — a ``-1``, ``-2``, … suffix is appended
    rather than overwriting the existing artifact.

    Args:
        pipeline: Fitted sklearn Pipeline to serialise.
        model_type: Short label used in the filename (e.g. ``'xgboost'``).
        output_dir: Directory under which the artifact is written (created if
            absent).
        metrics: Optional selection metrics recorded in the sidecar, so a
            champion comparison never has to round-trip through MLflow.

    Returns:
        Path to the newly created ``.pkl`` file.

    Raises:
        ValueError: If *model_type* is empty or not a bare filename component.
    """
    _validate_model_type(model_type)
    output_dir.mkdir(parents=True, exist_ok=True)

    now = datetime.now(UTC)
    artifact_path = _unique_path(
        output_dir / f"{model_type}__{_timestamp(now)}{ARTIFACT_SUFFIX}"
    )
    joblib.dump(pipeline, artifact_path, compress=COMPRESS_LEVEL)

    # model_version is read back off the final path, so a collision-suffixed
    # artifact reports the name it actually landed under.
    metadata: dict[str, Any] = {
        "model_version": artifact_path.stem,
        "model_type": model_type,
        "saved_at_utc": now.isoformat(),
        "git_sha": _git_sha(),
        "metrics": metrics or {},
    }
    _metadata_path(artifact_path).write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )

    logger.info("Saved %s to %s", model_type, artifact_path)
    return artifact_path


def load_model(path: Path) -> Pipeline:
    """Deserialise a joblib Pipeline artifact from disk.

    Args:
        path: Path to the ``.pkl`` file.

    Returns:
        Fitted sklearn Pipeline.

    Raises:
        FileNotFoundError: If *path* does not exist.
        TypeError: If the artifact does not deserialise to a Pipeline.
    """
    if not path.exists():
        raise FileNotFoundError(f"No model artifact at {path}")

    obj = joblib.load(path)
    if not isinstance(obj, Pipeline):
        raise TypeError(
            f"Expected a sklearn Pipeline at {path}, got {type(obj).__name__}"
        )
    return obj


def load_metadata(artifact_path: Path) -> dict[str, Any]:
    """Read the ``.json`` sidecar that pairs with *artifact_path*.

    By convention callers pass the ``.pkl`` path; the sidecar is derived from it.

    Args:
        artifact_path: Path to the ``.pkl`` file, not to the sidecar itself.

    Returns:
        Sidecar contents: ``model_version``, ``model_type``, ``saved_at_utc``,
        ``git_sha``, ``metrics``.

    Raises:
        FileNotFoundError: If the sidecar does not exist.
    """
    metadata_path = _metadata_path(artifact_path)
    if not metadata_path.exists():
        raise FileNotFoundError(f"No metadata sidecar at {metadata_path}")

    metadata: dict[str, Any] = json.loads(metadata_path.read_text(encoding="utf-8"))
    return metadata


def promote_model(artifact_path: Path, target_path: Path) -> Path:
    """Copy an artifact and its sidecar into the champion slot.

    The sidecar is copied verbatim, so ``best_model.json`` keeps the *original*
    ``model_version`` (e.g. ``xgboost__20240601T143022``). That is what the API
    reports at ``/health`` and on every prediction — the champion filename alone
    could not tell you which run produced it.

    The two copies are deliberately not atomic: a crash between them leaves the
    champion ``.pkl`` beside a stale ``.json``. Promotion runs offline in
    ``scripts/run_pipeline.py``, never on the serving path, so the simpler
    implementation is preferred over temp-file-and-rename.

    Args:
        artifact_path: Path to the ``.pkl`` artifact being promoted.
        target_path: Champion slot to write, e.g. ``settings.model_path``.

    Returns:
        *target_path*, for chaining.

    Raises:
        FileNotFoundError: If *artifact_path* does not exist.
        ValueError: If *artifact_path* and *target_path* are the same file.
    """
    if not artifact_path.exists():
        raise FileNotFoundError(f"No model artifact at {artifact_path}")
    if artifact_path.resolve() == target_path.resolve():
        raise ValueError(f"Cannot promote {artifact_path} onto itself")

    target_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(artifact_path, target_path)

    source_metadata = _metadata_path(artifact_path)
    if source_metadata.exists():
        shutil.copy2(source_metadata, _metadata_path(target_path))
    else:
        logger.warning(
            "No sidecar beside %s; %s will have no model_version.",
            artifact_path.name,
            target_path.name,
        )

    logger.info("Promoted %s to %s", artifact_path.name, target_path)
    return target_path
