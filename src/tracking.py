"""MLflow experiment tracking: run configuration, logging, and champion registration.

This module is the project's only import of ``mlflow``. It never trains,
evaluates, or selects a champion — the caller hands it everything it logs.

Provenance (``model_version``, ``model_type``, ``git_sha``) and metrics are read
from the ``.json`` sidecar that :func:`src.models.registry.save_model` writes
beside every artifact, so a tracked run and the ``.pkl`` on disk can never
disagree about which commit produced which model.

Call :func:`configure_tracking` once before logging anything. The logging
functions deliberately do not self-configure: a caller that has already pointed
MLflow at a temporary store (a test, a notebook) keeps it.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
from sklearn.pipeline import Pipeline

from src.config import PROJECT_ROOT, settings
from src.models.registry import load_metadata

logger = logging.getLogger(__name__)

#: MLflow Model Registry entry that champions are registered under.
REGISTERED_MODEL_NAME = "predictive-maintenance"

#: Run-relative artifact subdirectories.
PIPELINE_ARTIFACT_PATH = "pipeline"
PLOT_ARTIFACT_PATH = "plots"

#: mlflow >=3 defaults sklearn logging to skops, which refuses to serialise the
#: first-party functions our preprocessing FunctionTransformer wraps unless each
#: is named in ``skops_trusted_types``. cloudpickle captures them by value, and
#: matches the joblib pickle ``registry.save_model`` already writes for the same
#: Pipeline — so this adds no trust assumption the champion artifact lacks.
SERIALIZATION_FORMAT = "cloudpickle"

#: Characters of the sha256 hex digest kept for the ``dataset_version`` tag.
HASH_PREFIX_LENGTH = 12

#: Tag value used when the dataset version cannot be determined.
UNKNOWN_VERSION = "unknown"

#: Bytes per read when hashing the dataset; keeps a large CSV out of memory.
_HASH_CHUNK_SIZE = 65_536

#: Backend-store scheme whose parent directory MLflow will not create itself.
_SQLITE_PREFIX = "sqlite:///"


def _ensure_sqlite_parent(tracking_uri: str) -> None:
    """Create the directory holding a SQLite backend store, if it is one.

    MLflow creates the ``.db`` file on demand but not the directory above it, so
    the default ``sqlite:///mlruns/mlflow.db`` fails on a fresh clone where
    ``mlruns/`` is gitignored and therefore absent. Relative paths are anchored
    to :data:`src.config.PROJECT_ROOT`, matching how ``Settings`` resolves paths,
    so the store lands in the same place regardless of the caller's cwd.

    Non-SQLite URIs (``file://``, ``http://``) are left alone.
    """
    if not tracking_uri.startswith(_SQLITE_PREFIX):
        return

    db_path = Path(tracking_uri[len(_SQLITE_PREFIX) :])
    if not db_path.is_absolute():
        db_path = PROJECT_ROOT / db_path
    db_path.parent.mkdir(parents=True, exist_ok=True)


def configure_tracking(
    tracking_uri: str | None = None,
    experiment_name: str | None = None,
) -> str:
    """Point MLflow at the backend store and experiment; return the experiment ID.

    Idempotent — safe to call once per process or once per run. Both arguments
    default to the values in :data:`src.config.settings`, so production callers
    pass nothing and tests pass a temporary store.

    Args:
        tracking_uri: Backend store URI. Defaults to ``MLFLOW_TRACKING_URI``.
        experiment_name: Experiment to log under, created if absent. Defaults to
            ``MLFLOW_EXPERIMENT_NAME``.

    Returns:
        The experiment ID, as MLflow's opaque string identifier.
    """
    uri = tracking_uri or settings.mlflow_tracking_uri
    name = experiment_name or settings.mlflow_experiment_name

    _ensure_sqlite_parent(uri)
    mlflow.set_tracking_uri(uri)
    experiment = mlflow.set_experiment(name)

    logger.info("MLflow tracking to %s, experiment %r", uri, name)
    experiment_id: str = experiment.experiment_id
    return experiment_id


def dataset_version(path: Path) -> str:
    """Return a short sha256 content hash identifying the dataset file at *path*.

    The file is read in chunks, so hashing a large CSV never loads it into
    memory. This is a pure content hash: the ``DATASET_VERSION`` override is
    applied by :func:`log_training_run`, not here.

    Args:
        path: Dataset file to hash, typically ``settings.raw_data_path``.

    Returns:
        The first :data:`HASH_PREFIX_LENGTH` hex characters of the digest.

    Raises:
        FileNotFoundError: If *path* does not exist.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_HASH_CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()[:HASH_PREFIX_LENGTH]


def _resolve_dataset_version(explicit: str | None) -> str:
    """Resolve the ``dataset_version`` tag by precedence, never raising.

    Order: an explicit argument, then the ``DATASET_VERSION`` environment
    variable, then a content hash of the raw CSV. The raw data is gitignored and
    absent in CI, so a missing file degrades to :data:`UNKNOWN_VERSION` rather
    than failing the run — this tag is provenance metadata, not a tracked value,
    and losing it must not cost a training run that already succeeded.
    """
    if explicit:
        return explicit
    if settings.dataset_version:
        return settings.dataset_version

    raw_path = settings.raw_data_path
    if not raw_path.exists():
        logger.warning(
            "No dataset at %s and DATASET_VERSION unset; tagging run %r.",
            raw_path,
            UNKNOWN_VERSION,
        )
        return UNKNOWN_VERSION
    return dataset_version(raw_path)


def log_training_run(
    pipeline: Pipeline,
    artifact_path: Path,
    params: dict[str, Any],
    *,
    plot_paths: Mapping[str, Path] | None = None,
    metrics: Mapping[str, float] | None = None,
    dataset_version_tag: str | None = None,
) -> str:
    """Log one training run — params, metrics, plots, Pipeline — and return its run ID.

    The run is named after the artifact's ``model_version`` (i.e. the ``.pkl``
    stem, ``{model_type}__{timestamp}``), so an MLflow run and the file on disk
    share one identifier. Call :func:`configure_tracking` first.

    *pipeline* and *artifact_path* are both required because each has a distinct
    job: the in-memory estimator is what ``mlflow.sklearn`` serialises into the
    MLmodel flavour that :func:`register_champion` and model serving need, while
    the path is read only for its metadata sidecar.

    Args:
        pipeline: The fitted Pipeline, logged under :data:`PIPELINE_ARTIFACT_PATH`.
        artifact_path: Path to the ``.pkl`` written by ``save_model``; its
            sidecar supplies the run name, ``model_type``, and ``git_sha``.
        params: Hyperparameters, e.g. the output of ``tune_hyperparams``.
        plot_paths: Diagnostic PNGs to attach, e.g. the output of
            ``plot_metrics``. Values are logged under :data:`PLOT_ARTIFACT_PATH`;
            keys are ignored (each file keeps its own name).
        metrics: Overrides the sidecar's metrics. Pass this only when logging a
            pipeline that was never saved; otherwise the sidecar is the single
            source of truth.
        dataset_version_tag: Overrides the resolved ``dataset_version`` tag.

    Returns:
        The MLflow run ID of the newly created run.

    Raises:
        FileNotFoundError: If the sidecar, or any file in *plot_paths*, is
            missing. MLflow backend errors propagate unchanged.
    """
    metadata = load_metadata(artifact_path)
    resolved_metrics = (
        dict(metrics) if metrics is not None else dict(metadata.get("metrics") or {})
    )
    if not resolved_metrics:
        logger.warning(
            "Logging run %s with no metrics; champion selection cannot rank it.",
            metadata["model_version"],
        )

    tags = {
        "model_type": metadata["model_type"],
        "git_sha": metadata.get("git_sha") or UNKNOWN_VERSION,
        "dataset_version": _resolve_dataset_version(dataset_version_tag),
    }

    with mlflow.start_run(run_name=metadata["model_version"]) as run:
        mlflow.set_tags(tags)
        mlflow.log_params(params)
        mlflow.log_metrics(resolved_metrics)
        mlflow.sklearn.log_model(
            pipeline,
            name=PIPELINE_ARTIFACT_PATH,
            serialization_format=SERIALIZATION_FORMAT,
        )

        for plot_path in (plot_paths or {}).values():
            mlflow.log_artifact(str(plot_path), artifact_path=PLOT_ARTIFACT_PATH)

        run_id: str = run.info.run_id

    logger.info("Logged run %s (%s)", metadata["model_version"], run_id)
    return run_id


def register_champion(run_id: str, name: str = REGISTERED_MODEL_NAME) -> int:
    """Register the Pipeline logged under *run_id* as a new champion version.

    This is the MLflow Model Registry, which exists for browsing and lineage in
    the MLflow UI. It is *not* what the API loads: serving reads the champion
    ``.pkl`` written by ``registry.promote_model``. The two promotion paths
    coexist because they serve different consumers, and the caller
    (``scripts/run_pipeline.py``) owns the policy that decides when either fires.

    Args:
        run_id: Run whose logged pipeline is being promoted.
        name: Registered-model name; created on first registration.

    Returns:
        The new version number, monotonically increasing from 1.
    """
    model_uri = f"runs:/{run_id}/{PIPELINE_ARTIFACT_PATH}"
    model_version = mlflow.register_model(model_uri=model_uri, name=name)

    version = int(model_version.version)
    logger.info("Registered %s version %d from run %s", name, version, run_id)
    return version
