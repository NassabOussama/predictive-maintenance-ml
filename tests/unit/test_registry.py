"""Unit tests for src/models/registry.py."""

from __future__ import annotations

import json
import logging
import re
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data.features import split_features_target
from src.models import registry
from src.models.registry import (
    _git_sha,
    _metadata_path,
    _timestamp,
    _unique_path,
    _validate_model_type,
    load_metadata,
    load_model,
    promote_model,
    save_model,
)
from src.models.train import train_model

#: Keys every sidecar must carry.
EXPECTED_SIDECAR_KEYS = {
    "model_version",
    "model_type",
    "saved_at_utc",
    "git_sha",
    "metrics",
}

#: Selection metrics threaded through save_model into the sidecar.
SAMPLE_METRICS = {"roc_auc": 0.9812, "f1": 0.7143}

#: Stamp pinned by monkeypatching _timestamp, to force a same-second collision.
FROZEN_STAMP = "20260708T120000"

#: A plausible 40-char commit SHA, used where the real one would be nondeterministic.
FAKE_SHA = "0123456789abcdef0123456789abcdef01234567"


@pytest.fixture
def fitted_pipeline() -> Pipeline:
    """Minimal fitted Pipeline: registry's contract is 'a Pipeline', nothing more."""
    rng = np.random.default_rng(42)
    x = rng.normal(size=(60, 4))
    y = (x[:, 0] + x[:, 1] > 0).astype(int)
    return Pipeline([("scale", StandardScaler()), ("model", LogisticRegression())]).fit(
        x, y
    )


@pytest.fixture
def sample_x() -> np.ndarray:
    """Feature matrix matching :func:`fitted_pipeline`, for prediction comparisons."""
    return np.random.default_rng(7).normal(size=(20, 4))


@pytest.fixture
def saved_artifact(tmp_path: Path, fitted_pipeline: Pipeline) -> Path:
    """A saved .pkl plus its sidecar, for the load_* and promote_* tests."""
    return save_model(
        fitted_pipeline, "logreg", tmp_path / "registry", metrics=SAMPLE_METRICS
    )


def _completed(stdout: str) -> subprocess.CompletedProcess[str]:
    """Build a successful CompletedProcess carrying *stdout*."""
    return subprocess.CompletedProcess(
        args=["git", "rev-parse", "HEAD"], returncode=0, stdout=stdout, stderr=""
    )


# ---------------------------------------------------------------------------
# _timestamp
# ---------------------------------------------------------------------------


def test_timestamp_formats_compact_utc_stamp() -> None:
    """_timestamp renders an aware datetime as {YYYYMMDD}T{HHMMSS}."""
    moment = datetime(2026, 7, 8, 12, 0, 0, tzinfo=UTC)
    assert _timestamp(moment) == FROZEN_STAMP


def test_timestamp_does_not_convert_timezone() -> None:
    """_timestamp formats the fields it is handed; the caller owes it UTC."""
    naive = datetime(2026, 7, 8, 12, 0, 0)  # deliberately naive
    assert _timestamp(naive) == FROZEN_STAMP


# ---------------------------------------------------------------------------
# _metadata_path
# ---------------------------------------------------------------------------


def test_metadata_path_swaps_pkl_for_json() -> None:
    """The sidecar pairs with the artifact by extension alone."""
    assert _metadata_path(Path("a/logreg__20260708T120000.pkl")).name == (
        "logreg__20260708T120000.json"
    )


def test_metadata_path_preserves_collision_suffix() -> None:
    """A -1 collision suffix belongs to the stem and survives the swap."""
    assert _metadata_path(Path("a/logreg__20260708T120000-1.pkl")).name == (
        "logreg__20260708T120000-1.json"
    )


# ---------------------------------------------------------------------------
# _validate_model_type
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("model_type", ("logreg", "random_forest", "xgboost"))
def test_validate_model_type_accepts_known_types(model_type: str) -> None:
    """The three supported model types are bare filename components."""
    _validate_model_type(model_type)


@pytest.mark.parametrize(
    "model_type", ("", "../evil", "sub/dir", "a\\b", "has.dot", ".")
)
def test_validate_model_type_rejects_unsafe_values(model_type: str) -> None:
    """Empty, traversing, separated, or dotted values are refused."""
    with pytest.raises(ValueError, match="bare filename component"):
        _validate_model_type(model_type)


# ---------------------------------------------------------------------------
# _unique_path
# ---------------------------------------------------------------------------


def test_unique_path_returns_base_when_free(tmp_path: Path) -> None:
    """An unused path is handed back untouched."""
    base = tmp_path / "logreg__20260708T120000.pkl"
    assert _unique_path(base) == base


def test_unique_path_appends_one_when_taken(tmp_path: Path) -> None:
    """A taken base yields the -1 variant."""
    base = tmp_path / "logreg__20260708T120000.pkl"
    base.touch()
    assert _unique_path(base).name == "logreg__20260708T120000-1.pkl"


def test_unique_path_appends_two_when_one_also_taken(tmp_path: Path) -> None:
    """Counting continues past the first free slot."""
    base = tmp_path / "logreg__20260708T120000.pkl"
    base.touch()
    (tmp_path / "logreg__20260708T120000-1.pkl").touch()
    assert _unique_path(base).name == "logreg__20260708T120000-2.pkl"


# ---------------------------------------------------------------------------
# _git_sha
# ---------------------------------------------------------------------------


@pytest.mark.skipif(shutil.which("git") is None, reason="git not on PATH")
def test_git_sha_real_repo_returns_forty_hex_chars() -> None:
    """Against the real repo the argv is correct and yields a full SHA.

    Mocked tests cannot catch a typo in the git subcommand; only this one can.
    """
    sha = _git_sha()
    assert sha is not None
    assert re.fullmatch(r"[0-9a-f]{40}", sha)


def test_git_sha_strips_trailing_newline(monkeypatch: pytest.MonkeyPatch) -> None:
    """git appends a newline; the recorded SHA must not carry it."""
    monkeypatch.setattr(
        registry.subprocess, "run", lambda *a, **k: _completed(f"{FAKE_SHA}\n")
    )
    assert _git_sha() == FAKE_SHA


def test_git_sha_empty_stdout_returns_none(monkeypatch: pytest.MonkeyPatch) -> None:
    """Blank output (detached or degenerate worktree) records None, not ''."""
    monkeypatch.setattr(registry.subprocess, "run", lambda *a, **k: _completed("\n"))
    assert _git_sha() is None


def test_git_sha_missing_binary_returns_none(monkeypatch: pytest.MonkeyPatch) -> None:
    """No git on PATH (a slim container) is not a reason to fail a save."""

    def _raise(*_args: Any, **_kwargs: Any) -> Any:
        raise FileNotFoundError("git")

    monkeypatch.setattr(registry.subprocess, "run", _raise)
    assert _git_sha() is None


def test_git_sha_not_a_repo_returns_none(monkeypatch: pytest.MonkeyPatch) -> None:
    """A non-zero exit (not a git repository) records None."""

    def _raise(*_args: Any, **_kwargs: Any) -> Any:
        raise subprocess.CalledProcessError(128, ["git", "rev-parse", "HEAD"])

    monkeypatch.setattr(registry.subprocess, "run", _raise)
    assert _git_sha() is None


def test_git_sha_timeout_returns_none(monkeypatch: pytest.MonkeyPatch) -> None:
    """A hung git invocation is abandoned, not propagated."""

    def _raise(*_args: Any, **_kwargs: Any) -> Any:
        raise subprocess.TimeoutExpired(["git", "rev-parse", "HEAD"], 5)

    monkeypatch.setattr(registry.subprocess, "run", _raise)
    assert _git_sha() is None


# ---------------------------------------------------------------------------
# save_model
# ---------------------------------------------------------------------------


def test_save_model_writes_pkl_artifact(
    tmp_path: Path, fitted_pipeline: Pipeline
) -> None:
    """save_model returns an existing .pkl path."""
    path = save_model(fitted_pipeline, "logreg", tmp_path)
    assert path.exists()
    assert path.suffix == ".pkl"


def test_save_model_filename_embeds_type_and_timestamp(
    tmp_path: Path, fitted_pipeline: Pipeline
) -> None:
    """Filename follows the MLflow run-name convention {model_type}__{timestamp}."""
    path = save_model(fitted_pipeline, "xgboost", tmp_path)
    assert re.fullmatch(r"xgboost__\d{8}T\d{6}", path.stem)


def test_save_model_creates_missing_output_dir(
    tmp_path: Path, fitted_pipeline: Pipeline
) -> None:
    """A nested, non-existent output_dir is created rather than raising."""
    nested = tmp_path / "models" / "registry"
    path = save_model(fitted_pipeline, "logreg", nested)
    assert path.parent == nested


def test_save_model_sidecar_has_expected_keys(saved_artifact: Path) -> None:
    """The sidecar carries exactly the five documented keys."""
    sidecar = json.loads(
        saved_artifact.with_suffix(".json").read_text(encoding="utf-8")
    )
    assert set(sidecar) == EXPECTED_SIDECAR_KEYS


def test_save_model_sidecar_model_version_matches_artifact_stem(
    saved_artifact: Path,
) -> None:
    """model_version is read back off the final path, never off the intended name."""
    assert load_metadata(saved_artifact)["model_version"] == saved_artifact.stem


def test_save_model_without_metrics_records_empty_dict(
    tmp_path: Path, fitted_pipeline: Pipeline
) -> None:
    """Omitting metrics yields {} in the sidecar, not null."""
    path = save_model(fitted_pipeline, "logreg", tmp_path)
    assert load_metadata(path)["metrics"] == {}


def test_save_model_records_metrics_verbatim(saved_artifact: Path) -> None:
    """Selection metrics round-trip through JSON without loss."""
    assert load_metadata(saved_artifact)["metrics"] == SAMPLE_METRICS


def test_save_model_records_git_sha(
    tmp_path: Path, fitted_pipeline: Pipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The sidecar git_sha is whatever _git_sha resolved, verbatim."""
    monkeypatch.setattr(registry, "_git_sha", lambda: FAKE_SHA)
    path = save_model(fitted_pipeline, "logreg", tmp_path)
    assert load_metadata(path)["git_sha"] == FAKE_SHA


def test_save_model_same_second_collision_does_not_overwrite(
    tmp_path: Path, fitted_pipeline: Pipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two saves in one second produce two artifacts, the second suffixed -1."""
    monkeypatch.setattr(registry, "_timestamp", lambda _moment: FROZEN_STAMP)

    first = save_model(fitted_pipeline, "logreg", tmp_path)
    second = save_model(fitted_pipeline, "logreg", tmp_path)

    assert first.stem == f"logreg__{FROZEN_STAMP}"
    assert second.stem == f"logreg__{FROZEN_STAMP}-1"
    assert first.exists() and second.exists()
    assert load_metadata(second)["model_version"] == second.stem


def test_save_model_invalid_model_type_raises_and_writes_nothing(
    tmp_path: Path, fitted_pipeline: Pipeline
) -> None:
    """Validation precedes mkdir, so a bad model_type leaves no directory behind."""
    output_dir = tmp_path / "registry"
    with pytest.raises(ValueError, match="bare filename component"):
        save_model(fitted_pipeline, "../evil", output_dir)
    assert not output_dir.exists()


# ---------------------------------------------------------------------------
# load_model
# ---------------------------------------------------------------------------


def test_load_model_round_trip_predicts_identically(
    saved_artifact: Path, fitted_pipeline: Pipeline, sample_x: np.ndarray
) -> None:
    """joblib is lossless: probabilities must match bit for bit, not approximately."""
    loaded = load_model(saved_artifact)
    np.testing.assert_array_equal(
        loaded.predict_proba(sample_x)[:, 1],
        fitted_pipeline.predict_proba(sample_x)[:, 1],
    )


def test_load_model_round_trip_preserves_pipeline_steps(
    saved_artifact: Path, fitted_pipeline: Pipeline
) -> None:
    """A truncated pipeline could still predict; assert the step names survive."""
    assert list(load_model(saved_artifact).named_steps) == list(
        fitted_pipeline.named_steps
    )


@pytest.mark.parametrize("model_type", ("logreg", "random_forest", "xgboost"))
def test_save_load_round_trips_real_training_pipeline(
    sample_raw_df: pd.DataFrame, tmp_path: Path, model_type: str
) -> None:
    """A real ColumnTransformer + estimator artifact pickles and reloads intact."""
    x, y = split_features_target(sample_raw_df)
    pipeline = train_model(x, y, model_type)

    path = save_model(pipeline, model_type, tmp_path)
    loaded = load_model(path)

    np.testing.assert_array_equal(
        loaded.predict_proba(x)[:, 1], pipeline.predict_proba(x)[:, 1]
    )


def test_load_model_missing_file_raises_file_not_found(tmp_path: Path) -> None:
    """A path that does not exist fails loudly before joblib is consulted."""
    with pytest.raises(FileNotFoundError, match="No model artifact"):
        load_model(tmp_path / "absent.pkl")


def test_load_model_non_pipeline_artifact_raises_type_error(tmp_path: Path) -> None:
    """joblib returns whatever was pickled; the guard catches a wrong artifact early."""
    path = tmp_path / "junk.pkl"
    joblib.dump({"not": "a pipeline"}, path)
    with pytest.raises(TypeError, match="Expected a sklearn Pipeline"):
        load_model(path)


# ---------------------------------------------------------------------------
# load_metadata
# ---------------------------------------------------------------------------


def test_load_metadata_reads_sidecar_from_artifact_path(saved_artifact: Path) -> None:
    """Callers pass the .pkl path; the sidecar is derived from it."""
    assert load_metadata(saved_artifact)["model_type"] == "logreg"


def test_load_metadata_missing_sidecar_raises_file_not_found(tmp_path: Path) -> None:
    """An artifact with no sidecar cannot report a model_version."""
    path = tmp_path / "orphan.pkl"
    path.touch()
    with pytest.raises(FileNotFoundError, match="No metadata sidecar"):
        load_metadata(path)


# ---------------------------------------------------------------------------
# promote_model
# ---------------------------------------------------------------------------


def test_promote_model_copies_artifact_and_sidecar(
    saved_artifact: Path, tmp_path: Path
) -> None:
    """Promotion writes both files into the champion slot."""
    champion = tmp_path / "champion" / "best_model.pkl"
    returned = promote_model(saved_artifact, champion)

    assert returned == champion
    assert champion.exists()
    assert champion.with_suffix(".json").exists()


def test_promote_model_champion_keeps_original_model_version(
    saved_artifact: Path, tmp_path: Path
) -> None:
    """best_model.pkl carries no version; the copied sidecar is what preserves it."""
    champion = tmp_path / "champion" / "best_model.pkl"
    promote_model(saved_artifact, champion)

    assert load_metadata(champion)["model_version"] == saved_artifact.stem
    assert load_metadata(champion)["metrics"] == SAMPLE_METRICS


def test_promote_model_champion_predicts_identically(
    saved_artifact: Path,
    tmp_path: Path,
    fitted_pipeline: Pipeline,
    sample_x: np.ndarray,
) -> None:
    """The promoted copy is the same model, not merely the same size."""
    champion = tmp_path / "champion" / "best_model.pkl"
    promote_model(saved_artifact, champion)

    np.testing.assert_array_equal(
        load_model(champion).predict_proba(sample_x)[:, 1],
        fitted_pipeline.predict_proba(sample_x)[:, 1],
    )


def test_promote_model_creates_missing_target_parents(
    saved_artifact: Path, tmp_path: Path
) -> None:
    """A champion slot nested under absent directories is created on demand."""
    champion = tmp_path / "deep" / "nested" / "best_model.pkl"
    assert not champion.parent.exists()
    promote_model(saved_artifact, champion)
    assert champion.exists()


def test_promote_model_overwrites_existing_champion(
    saved_artifact: Path, tmp_path: Path, fitted_pipeline: Pipeline
) -> None:
    """Re-promoting replaces the incumbent champion and its sidecar."""
    champion = tmp_path / "champion" / "best_model.pkl"
    promote_model(saved_artifact, champion)

    newer = save_model(
        fitted_pipeline, "xgboost", tmp_path / "registry2", metrics={"roc_auc": 0.99}
    )
    promote_model(newer, champion)

    assert load_metadata(champion)["model_version"] == newer.stem
    assert load_metadata(champion)["model_type"] == "xgboost"


def test_promote_model_missing_artifact_raises_file_not_found(tmp_path: Path) -> None:
    """Nothing is created when the source artifact is absent."""
    champion = tmp_path / "champion" / "best_model.pkl"
    with pytest.raises(FileNotFoundError, match="No model artifact"):
        promote_model(tmp_path / "ghost.pkl", champion)
    assert not champion.parent.exists()


def test_promote_model_onto_itself_raises_value_error(saved_artifact: Path) -> None:
    """Self-promotion is refused before shutil raises SameFileError."""
    with pytest.raises(ValueError, match="onto itself"):
        promote_model(saved_artifact, saved_artifact)


def test_promote_model_without_sidecar_copies_pkl_and_warns(
    tmp_path: Path, fitted_pipeline: Pipeline, caplog: pytest.LogCaptureFixture
) -> None:
    """A sidecar-less artifact still promotes, but the missing version is flagged."""
    orphan = tmp_path / "orphan.pkl"
    joblib.dump(fitted_pipeline, orphan)
    champion = tmp_path / "champion" / "best_model.pkl"

    with caplog.at_level(logging.WARNING, logger="src.models.registry"):
        promote_model(orphan, champion)

    assert champion.exists()
    assert not champion.with_suffix(".json").exists()
    assert [r for r in caplog.records if r.levelno == logging.WARNING]
