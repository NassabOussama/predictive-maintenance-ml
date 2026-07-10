"""Unit tests for scripts/run_pipeline.py."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from scripts import run_pipeline as rp
from scripts.run_pipeline import (
    SELECTION_METRIC,
    Candidate,
    incumbent_score,
    main,
    run_pipeline,
    select_champion,
)


def _candidate(
    model_type: str = "logreg",
    score: float = 0.9,
    *,
    artifact_path: Path | None = None,
    run_id: str = "run-abc",
) -> Candidate:
    """Build a Candidate with a given selection score."""
    return Candidate(
        model_type=model_type,
        params={},
        metrics={SELECTION_METRIC: score, "f1": 0.5},
        artifact_path=artifact_path
        or Path(f"/models/{model_type}__20240601T000000.pkl"),
        run_id=run_id,
    )


class TestCandidate:
    """Tests for the :class:`Candidate` value object."""

    def test_score_reads_the_selection_metric(self) -> None:
        assert _candidate(score=0.77).score == 0.77

    def test_model_version_is_the_artifact_stem(self) -> None:
        candidate = _candidate(artifact_path=Path("/m/xgboost__20240601T143022.pkl"))

        assert candidate.model_version == "xgboost__20240601T143022"

    def test_score_missing_metric_raises_key_error(self) -> None:
        candidate = Candidate(
            model_type="logreg",
            params={},
            metrics={"f1": 0.5},
            artifact_path=Path("/m/logreg__x.pkl"),
            run_id="r",
        )

        with pytest.raises(KeyError):
            _ = candidate.score


class TestSelectChampion:
    """Tests for :func:`select_champion`."""

    def test_select_champion_returns_highest_score(self) -> None:
        low = _candidate("logreg", 0.80)
        high = _candidate("xgboost", 0.95)
        mid = _candidate("random_forest", 0.90)

        assert select_champion([low, high, mid]) is high

    def test_select_champion_single_candidate_returns_it(self) -> None:
        only = _candidate("logreg", 0.5)

        assert select_champion([only]) is only

    def test_select_champion_tie_returns_earliest(self) -> None:
        first = _candidate("logreg", 0.90)
        second = _candidate("xgboost", 0.90)

        assert select_champion([first, second]) is first

    def test_select_champion_empty_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match=r"zero candidates"):
            select_champion([])


class TestIncumbentScore:
    """Tests for :func:`incumbent_score`."""

    def _champion(self, tmp_path: Path, metadata: dict[str, Any] | None) -> Path:
        """Write a champion .pkl, plus its sidecar when *metadata* is given."""
        champion = tmp_path / "best_model.pkl"
        champion.write_bytes(b"not-a-real-pickle")
        if metadata is not None:
            (tmp_path / "best_model.json").write_text(
                json.dumps(metadata), encoding="utf-8"
            )
        return champion

    def test_incumbent_score_reads_roc_auc_from_sidecar(self, tmp_path: Path) -> None:
        champion = self._champion(tmp_path, {"metrics": {SELECTION_METRIC: 0.9812}})

        assert incumbent_score(champion) == pytest.approx(0.9812)

    def test_incumbent_score_no_champion_returns_none(self, tmp_path: Path) -> None:
        assert incumbent_score(tmp_path / "absent.pkl") is None

    def test_incumbent_score_missing_sidecar_returns_none(self, tmp_path: Path) -> None:
        champion = self._champion(tmp_path, None)

        assert incumbent_score(champion) is None

    def test_incumbent_score_sidecar_without_metrics_returns_none(
        self, tmp_path: Path
    ) -> None:
        champion = self._champion(tmp_path, {"model_version": "logreg__x"})

        assert incumbent_score(champion) is None

    def test_incumbent_score_metrics_without_roc_auc_returns_none(
        self, tmp_path: Path
    ) -> None:
        champion = self._champion(tmp_path, {"metrics": {"f1": 0.4}})

        assert incumbent_score(champion) is None

    def test_incumbent_score_null_metrics_returns_none(self, tmp_path: Path) -> None:
        champion = self._champion(tmp_path, {"metrics": None})

        assert incumbent_score(champion) is None

    def test_incumbent_score_missing_sidecar_warns(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        champion = self._champion(tmp_path, None)

        with caplog.at_level(logging.WARNING):
            incumbent_score(champion)

        assert "no sidecar" in caplog.text

    def test_incumbent_score_coerces_int_to_float(self, tmp_path: Path) -> None:
        champion = self._champion(tmp_path, {"metrics": {SELECTION_METRIC: 1}})

        result = incumbent_score(champion)

        assert isinstance(result, float)
        assert result == 1.0


@pytest.fixture()
def stub_pipeline(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    """Replace every collaborator of run_pipeline with a recording stub.

    Keeps these tests unit-scoped: no MLflow backend, no GridSearchCV, no disk
    artifacts beyond the champion slot under *tmp_path*.
    """
    calls: dict[str, Any] = {
        "configure_tracking": 0,
        "tuned": [],
        "trained": [],
        "saved": [],
        "logged": [],
        "promoted": [],
        "registered": [],
        "plotted": [],
    }
    # roc_auc by model_type; xgboost wins unless a test overrides this.
    scores = {"logreg": 0.80, "random_forest": 0.90, "xgboost": 0.95}

    frame = pd.DataFrame({"a": [0.0, 1.0]})
    target = pd.Series([0, 1], name="Machine failure")

    monkeypatch.setattr(
        rp.settings, "model_path", tmp_path / "registry" / "best_model.pkl"
    )
    monkeypatch.setattr(rp.settings, "random_seed", 42)

    def fake_configure_tracking() -> str:
        calls["configure_tracking"] += 1
        return "0"

    def fake_load_split(*, seed: int) -> tuple[Any, Any, Any, Any]:
        calls["seed"] = seed
        return frame, frame, target, target

    def fake_tune(X: Any, y: Any, model_type: str) -> dict[str, Any]:
        calls["tuned"].append(model_type)
        return {"C": 1.0}

    def fake_train(X: Any, y: Any, model_type: str, params: Any) -> str:
        calls["trained"].append((model_type, params))
        return f"pipeline-{model_type}"

    def fake_evaluate(
        pipeline: Any, X: Any, y: Any, threshold: float
    ) -> dict[str, float]:
        calls["threshold"] = threshold
        model_type = str(pipeline).removeprefix("pipeline-")
        return {SELECTION_METRIC: scores[model_type], "f1": 0.5}

    def fake_plot(pipeline: Any, X: Any, y: Any, output_dir: Path) -> dict[str, Path]:
        calls["plotted"].append(output_dir)
        return {"confusion_matrix": output_dir / "confusion_matrix.png"}

    def fake_save(
        pipeline: Any, model_type: str, output_dir: Path, *, metrics: Any = None
    ) -> Path:
        calls["saved"].append((model_type, metrics))
        artifact = output_dir / f"{model_type}__20240601T000000.pkl"
        artifact.parent.mkdir(parents=True, exist_ok=True)
        artifact.write_bytes(b"stub")
        return artifact

    def fake_log(
        pipeline: Any, artifact_path: Path, params: Any, *, plot_paths: Any = None
    ) -> str:
        calls["logged"].append((artifact_path.stem, params, plot_paths))
        return f"run-{artifact_path.stem}"

    def fake_promote(artifact_path: Path, target_path: Path) -> Path:
        calls["promoted"].append((artifact_path.name, target_path.name))
        return target_path

    def fake_register(run_id: str) -> int:
        calls["registered"].append(run_id)
        return 7

    monkeypatch.setattr(rp, "configure_tracking", fake_configure_tracking)
    monkeypatch.setattr(rp, "load_split", fake_load_split)
    monkeypatch.setattr(rp, "tune_hyperparams", fake_tune)
    monkeypatch.setattr(rp, "train_model", fake_train)
    monkeypatch.setattr(rp, "evaluate_model", fake_evaluate)
    monkeypatch.setattr(rp, "plot_metrics", fake_plot)
    monkeypatch.setattr(rp, "save_model", fake_save)
    monkeypatch.setattr(rp, "log_training_run", fake_log)
    monkeypatch.setattr(rp, "promote_model", fake_promote)
    monkeypatch.setattr(rp, "register_champion", fake_register)

    calls["scores"] = scores
    calls["tmp_path"] = tmp_path
    return calls


class TestRunPipelineValidation:
    """Argument validation happens before any collaborator is touched."""

    def test_run_pipeline_empty_model_types_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match=r"at least one model"):
            run_pipeline([])

    def test_run_pipeline_unknown_model_type_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match=r"Unknown model_types \['catboost'\]"):
            run_pipeline(["logreg", "catboost"])

    @pytest.mark.parametrize("threshold", [0.0, 1.0, -0.1, 1.5])
    def test_run_pipeline_threshold_out_of_range_raises_value_error(
        self, threshold: float
    ) -> None:
        with pytest.raises(ValueError, match=r"threshold must lie in \(0, 1\)"):
            run_pipeline(["logreg"], threshold=threshold)

    def test_run_pipeline_invalid_args_never_configures_tracking(
        self, stub_pipeline: dict[str, Any]
    ) -> None:
        with pytest.raises(ValueError):
            run_pipeline([])

        assert stub_pipeline["configure_tracking"] == 0


class TestRunPipelineOrchestration:
    """The happy path: every model trained, best one promoted."""

    def test_run_pipeline_trains_every_model_type(
        self, stub_pipeline: dict[str, Any]
    ) -> None:
        summary = run_pipeline(["logreg", "random_forest", "xgboost"])

        assert [c.model_type for c in summary.candidates] == [
            "logreg",
            "random_forest",
            "xgboost",
        ]

    def test_run_pipeline_configures_tracking_once(
        self, stub_pipeline: dict[str, Any]
    ) -> None:
        run_pipeline(["logreg", "xgboost"])

        assert stub_pipeline["configure_tracking"] == 1

    def test_run_pipeline_selects_highest_roc_auc_as_champion(
        self, stub_pipeline: dict[str, Any]
    ) -> None:
        summary = run_pipeline(["logreg", "random_forest", "xgboost"])

        assert summary.champion.model_type == "xgboost"
        assert summary.champion.score == pytest.approx(0.95)

    def test_run_pipeline_passes_metrics_into_the_sidecar(
        self, stub_pipeline: dict[str, Any]
    ) -> None:
        run_pipeline(["logreg"])

        model_type, metrics = stub_pipeline["saved"][0]
        assert model_type == "logreg"
        assert metrics[SELECTION_METRIC] == pytest.approx(0.80)

    def test_run_pipeline_does_not_override_metrics_when_logging(
        self, stub_pipeline: dict[str, Any]
    ) -> None:
        # The sidecar is the single source of truth; log_training_run must read
        # metrics from it rather than be handed a second copy.
        run_pipeline(["logreg"])

        _stem, params, plot_paths = stub_pipeline["logged"][0]
        assert params == {"C": 1.0}
        assert plot_paths is not None

    def test_run_pipeline_gives_each_model_its_own_plot_dir(
        self, stub_pipeline: dict[str, Any]
    ) -> None:
        run_pipeline(["logreg", "xgboost"])

        dirs = stub_pipeline["plotted"]
        assert dirs[0] != dirs[1]
        assert dirs[0].name == "logreg"
        assert dirs[1].name == "xgboost"

    def test_run_pipeline_forwards_the_configured_seed(
        self, stub_pipeline: dict[str, Any]
    ) -> None:
        run_pipeline(["logreg"])

        assert stub_pipeline["seed"] == 42

    def test_run_pipeline_forwards_the_threshold(
        self, stub_pipeline: dict[str, Any]
    ) -> None:
        run_pipeline(["logreg"], threshold=0.3)

        assert stub_pipeline["threshold"] == pytest.approx(0.3)

    def test_run_pipeline_tune_false_skips_grid_search(
        self, stub_pipeline: dict[str, Any]
    ) -> None:
        run_pipeline(["logreg"], tune=False)

        assert stub_pipeline["tuned"] == []

    def test_run_pipeline_tune_false_trains_with_baseline_params(
        self, stub_pipeline: dict[str, Any]
    ) -> None:
        run_pipeline(["logreg"], tune=False)

        _model_type, params = stub_pipeline["trained"][0]
        assert params is None

    def test_run_pipeline_tune_true_trains_with_tuned_params(
        self, stub_pipeline: dict[str, Any]
    ) -> None:
        run_pipeline(["logreg"], tune=True)

        _model_type, params = stub_pipeline["trained"][0]
        assert params == {"C": 1.0}

    def test_run_pipeline_model_failure_aborts_the_run(
        self, stub_pipeline: dict[str, Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def exploding_train(X: Any, y: Any, model_type: str, params: Any) -> str:
            if model_type == "random_forest":
                raise RuntimeError("fit blew up")
            return f"pipeline-{model_type}"

        monkeypatch.setattr(rp, "train_model", exploding_train)

        with pytest.raises(RuntimeError, match=r"fit blew up"):
            run_pipeline(["logreg", "random_forest", "xgboost"])

        assert stub_pipeline["promoted"] == []


class TestRunPipelinePromotion:
    """Champion promotion is gated on beating the incumbent."""

    def _write_incumbent(self, tmp_path: Path, roc_auc: float) -> None:
        champion = tmp_path / "registry" / "best_model.pkl"
        champion.parent.mkdir(parents=True, exist_ok=True)
        champion.write_bytes(b"incumbent")
        (champion.parent / "best_model.json").write_text(
            json.dumps({"metrics": {SELECTION_METRIC: roc_auc}}), encoding="utf-8"
        )

    def test_run_pipeline_no_incumbent_promotes_unconditionally(
        self, stub_pipeline: dict[str, Any]
    ) -> None:
        summary = run_pipeline(["logreg"])

        assert summary.incumbent_score is None
        assert summary.promoted is True
        assert stub_pipeline["promoted"] == [
            ("logreg__20240601T000000.pkl", "best_model.pkl")
        ]

    def test_run_pipeline_beats_incumbent_promotes(
        self, stub_pipeline: dict[str, Any]
    ) -> None:
        self._write_incumbent(stub_pipeline["tmp_path"], 0.90)

        summary = run_pipeline(["xgboost"])  # scores 0.95

        assert summary.incumbent_score == pytest.approx(0.90)
        assert summary.promoted is True

    def test_run_pipeline_loses_to_incumbent_does_not_promote(
        self, stub_pipeline: dict[str, Any]
    ) -> None:
        self._write_incumbent(stub_pipeline["tmp_path"], 0.99)

        summary = run_pipeline(["xgboost"])  # scores 0.95

        assert summary.promoted is False
        assert stub_pipeline["promoted"] == []
        assert stub_pipeline["registered"] == []

    def test_run_pipeline_ties_incumbent_does_not_promote(
        self, stub_pipeline: dict[str, Any]
    ) -> None:
        # Strictly-greater: an equal score is not an improvement.
        self._write_incumbent(stub_pipeline["tmp_path"], 0.95)

        summary = run_pipeline(["xgboost"])  # scores 0.95

        assert summary.promoted is False
        assert stub_pipeline["promoted"] == []

    def test_run_pipeline_registers_champion_only_on_promotion(
        self, stub_pipeline: dict[str, Any]
    ) -> None:
        summary = run_pipeline(["logreg", "random_forest", "xgboost"])

        assert stub_pipeline["registered"] == [summary.champion.run_id]

    def test_run_pipeline_registers_nothing_when_not_promoted(
        self, stub_pipeline: dict[str, Any]
    ) -> None:
        self._write_incumbent(stub_pipeline["tmp_path"], 0.99)

        run_pipeline(["logreg", "random_forest", "xgboost"])

        assert stub_pipeline["registered"] == []

    def test_run_pipeline_logs_every_model_even_when_not_promoted(
        self, stub_pipeline: dict[str, Any]
    ) -> None:
        self._write_incumbent(stub_pipeline["tmp_path"], 0.99)

        run_pipeline(["logreg", "random_forest", "xgboost"])

        assert len(stub_pipeline["logged"]) == 3


class TestMain:
    """CLI wiring and exit codes."""

    def test_main_no_args_trains_all_models(
        self, stub_pipeline: dict[str, Any]
    ) -> None:
        assert main([]) == 0
        assert stub_pipeline["tuned"] == list(rp.MODEL_TYPES)

    def test_main_models_flag_limits_training(
        self, stub_pipeline: dict[str, Any]
    ) -> None:
        assert main(["--models", "xgboost"]) == 0
        assert stub_pipeline["tuned"] == ["xgboost"]

    def test_main_no_tune_flag_skips_grid_search(
        self, stub_pipeline: dict[str, Any]
    ) -> None:
        assert main(["--models", "logreg", "--no-tune"]) == 0
        assert stub_pipeline["tuned"] == []

    def test_main_threshold_flag_is_forwarded(
        self, stub_pipeline: dict[str, Any]
    ) -> None:
        assert main(["--models", "logreg", "--threshold", "0.25"]) == 0
        assert stub_pipeline["threshold"] == pytest.approx(0.25)

    def test_main_pipeline_failure_returns_exit_code_one(
        self, stub_pipeline: dict[str, Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def boom(*args: Any, **kwargs: Any) -> None:
            raise RuntimeError("pipeline exploded")

        monkeypatch.setattr(rp, "run_pipeline", boom)

        assert main([]) == 1

    def test_main_pipeline_failure_logs_the_traceback(
        self,
        stub_pipeline: dict[str, Any],
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        def boom(*args: Any, **kwargs: Any) -> None:
            raise RuntimeError("pipeline exploded")

        monkeypatch.setattr(rp, "run_pipeline", boom)

        with caplog.at_level(logging.ERROR):
            main([])

        assert "Pipeline failed" in caplog.text
        assert "pipeline exploded" in caplog.text

    def test_main_unknown_model_exits_with_argparse_error(self) -> None:
        with pytest.raises(SystemExit) as excinfo:
            main(["--models", "catboost"])

        assert excinfo.value.code == 2
