"""Unit tests for src/tracking.py."""

from __future__ import annotations

import hashlib
import logging
import re
from collections.abc import Iterator
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import pytest
from mlflow.tracking import MlflowClient
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src import tracking
from src.config import settings
from src.data.features import split_features_target
from src.models.registry import load_metadata, save_model
from src.models.train import train_model
from src.tracking import (
    HASH_PREFIX_LENGTH,
    PIPELINE_ARTIFACT_PATH,
    PLOT_ARTIFACT_PATH,
    REGISTERED_MODEL_NAME,
    UNKNOWN_VERSION,
    _ensure_sqlite_parent,
    _resolve_dataset_version,
    configure_tracking,
    dataset_version,
    log_training_run,
    register_champion,
)

#: Experiment every run in this module is logged under.
EXPERIMENT_NAME = "test-tracking"

#: Metrics threaded through save_model into the sidecar, then read back by MLflow.
SAMPLE_METRICS = {
    "roc_auc": 0.9812,
    "f1": 0.7143,
    "precision": 0.8021,
    "recall": 0.6444,
    "accuracy": 0.9701,
}

#: Hyperparameters logged verbatim; MLflow stringifies every value.
SAMPLE_PARAMS = {"n_estimators": 300, "max_depth": 6, "learning_rate": 0.05}

#: Passed explicitly so the shared run never touches the dataset_version resolver.
EXPLICIT_DATASET_VERSION = "explicit-ds-v1"

#: A PNG magic number is enough — nothing here decodes the image.
PNG_BYTES = b"\x89PNG\r\n\x1a\n"


@pytest.fixture(scope="module")
def fitted_pipeline() -> Pipeline:
    """Minimal fitted Pipeline: tracking's contract is 'a Pipeline', nothing more."""
    rng = np.random.default_rng(42)
    x = rng.normal(size=(60, 4))
    y = (x[:, 0] + x[:, 1] > 0).astype(int)
    return Pipeline([("scale", StandardScaler()), ("model", LogisticRegression())]).fit(
        x, y
    )


def _sqlite_uri(directory: Path) -> str:
    """Build a SQLite backend-store URI rooted at *directory*.

    SQLite, not ``file://``: MLflow 3.14 raises on the filesystem backend rather
    than merely warning, and production already defaults to ``sqlite:///``. Tests
    therefore exercise the same backend the pipeline actually runs against.

    ``as_posix()`` keeps the Windows drive letter usable — a raw ``str(path)``
    would embed backslashes that SQLAlchemy cannot parse.
    """
    return f"sqlite:///{(directory / 'mlflow.db').as_posix()}"


@pytest.fixture(scope="module")
def mlflow_store(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Shared SQLite backend store for the whole module."""
    return _sqlite_uri(tmp_path_factory.mktemp("mlruns"))


@pytest.fixture(scope="module")
def saved_artifact(
    tmp_path_factory: pytest.TempPathFactory, fitted_pipeline: Pipeline
) -> Path:
    """A saved .pkl plus its sidecar — the provenance source log_training_run reads."""
    return save_model(
        fitted_pipeline,
        "xgboost",
        tmp_path_factory.mktemp("registry"),
        metrics=SAMPLE_METRICS,
    )


@pytest.fixture(scope="module")
def plot_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A stand-in diagnostic PNG for the artifact-logging assertions."""
    path = tmp_path_factory.mktemp("figures") / "confusion_matrix.png"
    path.write_bytes(PNG_BYTES)
    return path


@pytest.fixture(scope="module")
def logged_run(
    mlflow_store: str,
    fitted_pipeline: Pipeline,
    saved_artifact: Path,
    plot_path: Path,
) -> str:
    """One real run, shared by every read-only assertion.

    ``log_model`` costs ~2.8s per call, so the nine tests that only interrogate
    run state share this single run rather than each paying for their own.
    """
    configure_tracking(mlflow_store, EXPERIMENT_NAME)
    return log_training_run(
        fitted_pipeline,
        saved_artifact,
        SAMPLE_PARAMS,
        plot_paths={"confusion_matrix": plot_path},
        dataset_version_tag=EXPLICIT_DATASET_VERSION,
    )


@pytest.fixture(scope="module")
def client(mlflow_store: str) -> MlflowClient:
    """Reads always go through an explicit tracking URI, never MLflow global state."""
    return MlflowClient(tracking_uri=mlflow_store)


@pytest.fixture(autouse=True)
def _reset_mlflow(mlflow_store: str) -> Iterator[None]:
    """Re-point MLflow at the shared store before each test; never leak an active run.

    Without the re-point, a test that calls ``configure_tracking`` on its own
    store silently poisons the next one. Without the teardown, a test that raises
    inside ``start_run`` strands a RUNNING run. Together they also guarantee no
    test can write ``mlruns/`` into the repository.
    """
    mlflow.set_tracking_uri(mlflow_store)
    yield
    while mlflow.active_run() is not None:
        mlflow.end_run()


# ---------------------------------------------------------------------------
# _ensure_sqlite_parent
# ---------------------------------------------------------------------------


def test_ensure_sqlite_parent_creates_absolute_parent(tmp_path: Path) -> None:
    """MLflow creates the .db file but never the directory above it."""
    db_path = tmp_path / "nested" / "deep" / "mlflow.db"

    _ensure_sqlite_parent(f"sqlite:///{db_path.as_posix()}")

    assert db_path.parent.is_dir()


def test_ensure_sqlite_parent_anchors_relative_path_to_project_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A relative store resolves against PROJECT_ROOT, not the caller's cwd."""
    monkeypatch.setattr(tracking, "PROJECT_ROOT", tmp_path)

    _ensure_sqlite_parent("sqlite:///mlruns/mlflow.db")

    assert (tmp_path / "mlruns").is_dir()


@pytest.mark.parametrize(
    "uri",
    ["file:///c:/tmp/store", "http://localhost:5000", "postgresql://user@host/db"],
)
def test_ensure_sqlite_parent_ignores_non_sqlite_uris(
    uri: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only SQLite needs its parent made; other schemes must not touch the disk."""
    monkeypatch.setattr(tracking, "PROJECT_ROOT", tmp_path)

    _ensure_sqlite_parent(uri)

    assert list(tmp_path.iterdir()) == []


# ---------------------------------------------------------------------------
# configure_tracking
# ---------------------------------------------------------------------------


def test_configure_tracking_creates_named_experiment(tmp_path: Path) -> None:
    """A brand-new experiment is created on demand and its ID returned."""
    uri = _sqlite_uri(tmp_path)

    experiment_id = configure_tracking(uri, "brand-new-experiment")

    assert experiment_id
    experiment = MlflowClient(tracking_uri=uri).get_experiment(experiment_id)
    assert experiment.name == "brand-new-experiment"


def test_configure_tracking_defaults_come_from_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Omitted arguments fall back to Settings, the single source of truth."""
    uri = _sqlite_uri(tmp_path)
    monkeypatch.setattr(settings, "mlflow_tracking_uri", uri)
    monkeypatch.setattr(settings, "mlflow_experiment_name", "from-settings")

    experiment_id = configure_tracking()

    assert mlflow.get_tracking_uri() == uri
    experiment = MlflowClient(tracking_uri=uri).get_experiment(experiment_id)
    assert experiment.name == "from-settings"


def test_configure_tracking_creates_sqlite_parent_directory(tmp_path: Path) -> None:
    """The default sqlite:///mlruns/mlflow.db store works on a fresh clone."""
    db_path = tmp_path / "store" / "mlflow.db"

    configure_tracking(f"sqlite:///{db_path.as_posix()}", "sqlite-experiment")

    assert db_path.parent.is_dir()


def test_configure_tracking_is_idempotent(tmp_path: Path) -> None:
    """Calling twice re-uses the experiment rather than creating a second one."""
    uri = _sqlite_uri(tmp_path)

    first = configure_tracking(uri, "repeated-experiment")
    second = configure_tracking(uri, "repeated-experiment")

    assert first == second


# ---------------------------------------------------------------------------
# dataset_version
# ---------------------------------------------------------------------------


def test_dataset_version_matches_sha256_prefix(tmp_path: Path) -> None:
    """The tag is the leading hex of a plain sha256 over the file's bytes."""
    csv_path = tmp_path / "data.csv"
    payload = b"col_a,col_b\n1,2\n3,4\n"
    csv_path.write_bytes(payload)
    expected = hashlib.sha256(payload).hexdigest()[:HASH_PREFIX_LENGTH]

    assert dataset_version(csv_path) == expected


def test_dataset_version_truncates_to_hash_prefix_length(tmp_path: Path) -> None:
    """A 64-char digest is truncated to the documented width."""
    csv_path = tmp_path / "data.csv"
    csv_path.write_bytes(b"payload")

    assert len(dataset_version(csv_path)) == HASH_PREFIX_LENGTH


def test_dataset_version_chunked_read_matches_whole_file_hash(tmp_path: Path) -> None:
    """A file spanning several chunks hashes identically to a single-shot read."""
    csv_path = tmp_path / "big.csv"
    payload = b"x" * (tracking._HASH_CHUNK_SIZE * 2 + 7)
    csv_path.write_bytes(payload)
    expected = hashlib.sha256(payload).hexdigest()[:HASH_PREFIX_LENGTH]

    assert dataset_version(csv_path) == expected


def test_dataset_version_is_content_addressed(tmp_path: Path) -> None:
    """Equal bytes hash equally; one flipped byte does not."""
    same_a = tmp_path / "a.csv"
    same_b = tmp_path / "b.csv"
    different = tmp_path / "c.csv"
    same_a.write_bytes(b"col\n1\n")
    same_b.write_bytes(b"col\n1\n")
    different.write_bytes(b"col\n2\n")

    assert dataset_version(same_a) == dataset_version(same_b)
    assert dataset_version(same_a) != dataset_version(different)


def test_dataset_version_missing_file_raises_file_not_found(tmp_path: Path) -> None:
    """Hashing is a pure function of a file that must exist; callers guard it."""
    with pytest.raises(FileNotFoundError):
        dataset_version(tmp_path / "absent.csv")


# ---------------------------------------------------------------------------
# _resolve_dataset_version
# ---------------------------------------------------------------------------


def test_resolve_dataset_version_explicit_argument_wins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An explicit tag outranks the environment variable."""
    monkeypatch.setattr(settings, "dataset_version", "from-env")

    assert _resolve_dataset_version("explicit") == "explicit"


def test_resolve_dataset_version_env_var_beats_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """DATASET_VERSION pins the tag without the CSV ever being read."""
    csv_path = tmp_path / "raw.csv"
    csv_path.write_bytes(b"col\n1\n")
    monkeypatch.setattr(settings, "dataset_version", "ai4i2020-v1")
    monkeypatch.setattr(settings, "raw_data_path", csv_path)

    assert _resolve_dataset_version(None) == "ai4i2020-v1"


def test_resolve_dataset_version_falls_back_to_content_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With nothing pinned, the raw CSV is hashed."""
    csv_path = tmp_path / "raw.csv"
    csv_path.write_bytes(b"col\n1\n")
    monkeypatch.setattr(settings, "dataset_version", None)
    monkeypatch.setattr(settings, "raw_data_path", csv_path)

    assert _resolve_dataset_version(None) == dataset_version(csv_path)


def test_resolve_dataset_version_missing_dataset_returns_unknown_and_warns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The carve-out: a lost provenance tag warns, it does not kill the run.

    data/raw/ is gitignored and absent in CI, and dataset_version is metadata
    rather than a tracked value, so this degrades instead of raising.
    """
    monkeypatch.setattr(settings, "dataset_version", None)
    monkeypatch.setattr(settings, "raw_data_path", tmp_path / "absent.csv")

    with caplog.at_level(logging.WARNING, logger="src.tracking"):
        resolved = _resolve_dataset_version(None)

    assert resolved == UNKNOWN_VERSION
    assert "DATASET_VERSION unset" in caplog.text


# ---------------------------------------------------------------------------
# log_training_run
# ---------------------------------------------------------------------------


def test_log_training_run_returns_a_retrievable_run_id(
    logged_run: str, client: MlflowClient
) -> None:
    """The returned ID identifies a run that the backend store can hand back."""
    assert client.get_run(logged_run).info.run_id == logged_run


def test_log_training_run_names_run_after_artifact_stem(
    logged_run: str, client: MlflowClient, saved_artifact: Path
) -> None:
    """Run name is the sidecar's model_version, so run and .pkl share an identifier."""
    run = client.get_run(logged_run)

    assert run.data.tags["mlflow.runName"] == saved_artifact.stem


def test_log_training_run_logs_params_stringified(
    logged_run: str, client: MlflowClient
) -> None:
    """MLflow stores every param value as a string; all of them must survive."""
    params = client.get_run(logged_run).data.params

    assert params == {key: str(value) for key, value in SAMPLE_PARAMS.items()}


def test_log_training_run_reads_metrics_from_sidecar(
    logged_run: str, client: MlflowClient
) -> None:
    """Metrics were never passed to log_training_run — they came off the sidecar."""
    metrics = client.get_run(logged_run).data.metrics

    assert metrics == pytest.approx(SAMPLE_METRICS)


def test_log_training_run_tags_model_type_from_sidecar(
    logged_run: str, client: MlflowClient
) -> None:
    """model_type is provenance, taken from the sidecar rather than a parameter."""
    assert client.get_run(logged_run).data.tags["model_type"] == "xgboost"


def test_log_training_run_tags_git_sha_from_sidecar(
    logged_run: str, client: MlflowClient, saved_artifact: Path
) -> None:
    """The tagged SHA is the sidecar's, verbatim — the run and artifact agree."""
    expected = load_metadata(saved_artifact)["git_sha"]
    tag = client.get_run(logged_run).data.tags["git_sha"]

    assert tag == expected
    assert re.fullmatch(r"[0-9a-f]{40}", tag)


def test_log_training_run_tags_explicit_dataset_version(
    logged_run: str, client: MlflowClient
) -> None:
    """An explicit dataset_version_tag reaches the run untouched."""
    tags = client.get_run(logged_run).data.tags

    assert tags["dataset_version"] == EXPLICIT_DATASET_VERSION


def test_log_training_run_logs_plots_under_plot_artifact_path(
    logged_run: str, client: MlflowClient
) -> None:
    """Plot files land in the plots/ subdirectory, keyed by their own filename."""
    artifacts = client.list_artifacts(logged_run, PLOT_ARTIFACT_PATH)

    assert {Path(item.path).name for item in artifacts} == {"confusion_matrix.png"}


def test_log_training_run_pipeline_resolves_via_runs_uri(logged_run: str) -> None:
    """The runs:/ URI is the real contract — it is what register_champion consumes.

    On MLflow >= 3 the model is a separate LoggedModel entity rather than a run
    artifact, so it does *not* appear in ``list_artifacts``. Asserting through
    the URI is what survives that relocation.
    """
    loaded = mlflow.sklearn.load_model(f"runs:/{logged_run}/{PIPELINE_ARTIFACT_PATH}")

    assert isinstance(loaded, Pipeline)
    assert list(loaded.named_steps) == ["scale", "model"]


def test_log_training_run_links_exactly_one_logged_model(
    logged_run: str, client: MlflowClient
) -> None:
    """One run logs one model; a second log_model call would be a silent bug."""
    model_outputs = client.get_run(logged_run).outputs.model_outputs

    assert len(model_outputs) == 1


def test_log_training_run_explicit_metrics_override_sidecar(
    mlflow_store: str,
    client: MlflowClient,
    fitted_pipeline: Pipeline,
    saved_artifact: Path,
) -> None:
    """metrics= is the escape hatch for a pipeline that was never saved."""
    configure_tracking(mlflow_store, EXPERIMENT_NAME)

    run_id = log_training_run(
        fitted_pipeline,
        saved_artifact,
        SAMPLE_PARAMS,
        metrics={"roc_auc": 0.5},
        dataset_version_tag=EXPLICIT_DATASET_VERSION,
    )

    assert client.get_run(run_id).data.metrics == {"roc_auc": 0.5}


def test_log_training_run_without_metrics_warns_and_still_logs(
    tmp_path: Path,
    mlflow_store: str,
    client: MlflowClient,
    fitted_pipeline: Pipeline,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """An unrankable run is a smell worth warning about, not an error."""
    artifact = save_model(fitted_pipeline, "logreg", tmp_path / "registry")
    configure_tracking(mlflow_store, EXPERIMENT_NAME)

    with caplog.at_level(logging.WARNING, logger="src.tracking"):
        run_id = log_training_run(
            fitted_pipeline,
            artifact,
            SAMPLE_PARAMS,
            dataset_version_tag=EXPLICIT_DATASET_VERSION,
        )

    assert client.get_run(run_id).data.metrics == {}
    assert "no metrics" in caplog.text


def test_log_training_run_missing_plot_raises_and_marks_run_failed(
    tmp_path: Path,
    mlflow_store: str,
    client: MlflowClient,
    fitted_pipeline: Pipeline,
    saved_artifact: Path,
) -> None:
    """A missing plot fails loudly, and the run is finalised rather than stranded."""
    configure_tracking(mlflow_store, EXPERIMENT_NAME)

    with pytest.raises(FileNotFoundError):
        log_training_run(
            fitted_pipeline,
            saved_artifact,
            SAMPLE_PARAMS,
            plot_paths={"confusion_matrix": tmp_path / "absent.png"},
            dataset_version_tag=EXPLICIT_DATASET_VERSION,
        )

    failed_run = mlflow.last_active_run()
    assert failed_run is not None
    assert client.get_run(failed_run.info.run_id).info.status == "FAILED"


def test_log_training_run_missing_sidecar_raises_before_creating_run(
    tmp_path: Path,
    mlflow_store: str,
    client: MlflowClient,
    fitted_pipeline: Pipeline,
) -> None:
    """Provenance is read first, so an orphan artifact never opens an empty run."""
    configure_tracking(mlflow_store, EXPERIMENT_NAME)
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    assert experiment is not None
    orphan = tmp_path / "orphan.pkl"
    orphan.write_bytes(b"not a real artifact")

    before = len(client.search_runs([experiment.experiment_id]))
    with pytest.raises(FileNotFoundError):
        log_training_run(fitted_pipeline, orphan, SAMPLE_PARAMS)
    after = len(client.search_runs([experiment.experiment_id]))

    assert after == before


# ---------------------------------------------------------------------------
# register_champion
# ---------------------------------------------------------------------------


def test_register_champion_first_registration_is_version_one(logged_run: str) -> None:
    """A registered-model name is created on first use, starting at version 1."""
    assert register_champion(logged_run, name="champion-first") == 1


def test_register_champion_versions_increment(logged_run: str) -> None:
    """Re-registering the same run under one name yields a second version."""
    name = "champion-incrementing"

    assert register_champion(logged_run, name=name) == 1
    assert register_champion(logged_run, name=name) == 2


def test_register_champion_returns_int_not_mlflow_string(logged_run: str) -> None:
    """MLflow reports version as a str; the caller compares numbers."""
    version = register_champion(logged_run, name="champion-typed")

    assert isinstance(version, int)


def test_register_champion_defaults_to_registered_model_name(
    logged_run: str, client: MlflowClient
) -> None:
    """Omitting name registers under the project-wide champion entry."""
    version = register_champion(logged_run)

    assert version == 1
    assert client.get_registered_model(REGISTERED_MODEL_NAME).name == (
        REGISTERED_MODEL_NAME
    )


def test_log_training_run_real_pipeline_round_trips(
    tmp_path: Path, sample_raw_df: pd.DataFrame
) -> None:
    """The production Pipeline — FunctionTransformer and all — logs and reloads.

    The other tests here log a bare ``StandardScaler`` + ``LogisticRegression``,
    which every serialisation format handles. Only the real preprocessing
    Pipeline carries first-party functions, and mlflow>=3's default ``skops``
    format refuses those. Regression test for that default.
    """
    features, target = split_features_target(sample_raw_df)
    pipeline = train_model(features, target, "logreg")

    configure_tracking(_sqlite_uri(tmp_path), "round-trip")
    artifact_path = save_model(
        pipeline, "logreg", tmp_path / "registry", metrics={"roc_auc": 0.9}
    )

    run_id = log_training_run(
        pipeline, artifact_path, {"C": 1.0}, dataset_version_tag="ds-v1"
    )

    reloaded = mlflow.sklearn.load_model(f"runs:/{run_id}/{PIPELINE_ARTIFACT_PATH}")
    assert reloaded.predict(features).shape == (len(features),)
