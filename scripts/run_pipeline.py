"""End-to-end pipeline runner: load → engineer → train → evaluate → register.

This module owns champion-selection policy. No other module decides which
model gets served: ``src.models.registry`` knows how to promote an artifact and
``src.tracking`` knows how to register one, but *when* either fires is decided
here.

Usage:
    python scripts/run_pipeline.py
    python scripts/run_pipeline.py --no-tune
    python scripts/run_pipeline.py --models xgboost --threshold 0.3
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import settings
from src.data.features import split_features_target
from src.data.loader import load_raw, validate_schema
from src.models.evaluate import DEFAULT_THRESHOLD, evaluate_model, plot_metrics
from src.models.registry import load_metadata, promote_model, save_model
from src.models.train import MODEL_TYPES, train_model, tune_hyperparams
from src.tracking import configure_tracking, log_training_run, register_champion

logger = logging.getLogger(__name__)

SELECTION_METRIC = "roc_auc"
TEST_SIZE = 0.2
PLOTS_DIRNAME = "plots"


@dataclass(frozen=True)
class Candidate:
    """One trained model: its scores, its artifact on disk, and its MLflow run."""

    model_type: str
    params: dict[str, Any]
    metrics: dict[str, float]
    artifact_path: Path
    run_id: str

    @property
    def model_version(self) -> str:
        """The shared identifier of the artifact and its MLflow run."""
        return self.artifact_path.stem

    @property
    def score(self) -> float:
        """The value this candidate is ranked on."""
        return self.metrics[SELECTION_METRIC]


@dataclass(frozen=True)
class RunSummary:
    """The outcome of one full pipeline execution."""

    candidates: tuple[Candidate, ...]
    champion: Candidate
    incumbent_score: float | None
    promoted: bool


def load_split(*, seed: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Load and validate the raw CSV, drop leakage columns, split 80/20 stratified.

    Args:
        seed: Random seed for the split, so train/test membership is reproducible.

    Returns:
        ``(X_train, X_test, y_train, y_test)``. Feature engineering is *not*
        applied here — it lives inside the training Pipeline, so it is fitted on
        the training fold only and never leaks test statistics.
    """
    frame = validate_schema(load_raw(settings.raw_data_path))
    features, target = split_features_target(frame)

    X_train, X_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=TEST_SIZE,
        stratify=target,
        random_state=seed,
    )
    logger.info(
        "Loaded %d rows; split %d train / %d test (%.2f%% positive)",
        len(frame),
        len(X_train),
        len(X_test),
        100 * target.mean(),
    )
    return X_train, X_test, y_train, y_test


def train_candidate(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_type: str,
    *,
    tune: bool,
    threshold: float,
    registry_dir: Path,
    plots_root: Path,
) -> Candidate:
    """Tune, train, evaluate, plot, save, and log one model; return its Candidate.

    Args:
        X_train: Training features.
        y_train: Training target.
        X_test: Held-out test features.
        y_test: Held-out test target.
        model_type: One of :data:`src.models.train.MODEL_TYPES`.
        tune: Run GridSearchCV first. When False, the estimator's baseline
            hyperparameters are used and no search is performed.
        threshold: Operating decision threshold for the reported metrics.
        registry_dir: Directory the ``.pkl`` artifact is written to.
        plots_root: Parent directory for this model's diagnostic PNGs.

    Returns:
        A :class:`Candidate` bound to the artifact and MLflow run just created.
    """
    logger.info("Training %s (tune=%s)", model_type, tune)
    params = tune_hyperparams(X_train, y_train, model_type) if tune else {}
    pipeline = train_model(X_train, y_train, model_type, params or None)

    metrics = evaluate_model(pipeline, X_test, y_test, threshold)

    # Each model writes fixed plot filenames, so they need separate directories
    # or the last model would overwrite the others' PNGs.
    plot_paths = plot_metrics(pipeline, X_test, y_test, plots_root / model_type)

    # evaluate before save: metrics ride into the sidecar here, and
    # log_training_run reads them back out of it. Passing metrics= there too
    # would let the run and the artifact on disk disagree.
    artifact_path = save_model(pipeline, model_type, registry_dir, metrics=metrics)
    run_id = log_training_run(pipeline, artifact_path, params, plot_paths=plot_paths)

    logger.info(
        "%s scored %s=%.4f", model_type, SELECTION_METRIC, metrics[SELECTION_METRIC]
    )
    return Candidate(
        model_type=model_type,
        params=params,
        metrics=metrics,
        artifact_path=artifact_path,
        run_id=run_id,
    )


def incumbent_score(champion_path: Path) -> float | None:
    """Read the serving champion's selection metric from its sidecar.

    Args:
        champion_path: The champion slot, e.g. ``settings.model_path``.

    Returns:
        The incumbent's ``roc_auc``, or None when there is no champion yet, no
        sidecar beside it, or no ranked metric in that sidecar. A None result
        means "nothing to beat" and promotion proceeds unconditionally.
    """
    if not champion_path.exists():
        logger.info(
            "No champion at %s; first promotion is unconditional.", champion_path
        )
        return None

    try:
        metadata = load_metadata(champion_path)
    except FileNotFoundError:
        logger.warning(
            "Champion %s has no sidecar; treating it as unranked.", champion_path.name
        )
        return None

    score = (metadata.get("metrics") or {}).get(SELECTION_METRIC)
    if score is None:
        logger.warning(
            "Champion %s has no %s in its sidecar; treating it as unranked.",
            champion_path.name,
            SELECTION_METRIC,
        )
        return None
    return float(score)


def select_champion(candidates: Sequence[Candidate]) -> Candidate:
    """Return the highest-scoring candidate.

    Ties resolve to the earliest candidate, so the order of ``model_types``
    breaks them deterministically.

    Args:
        candidates: Candidates produced by this run; must be non-empty.

    Returns:
        The candidate with the greatest :attr:`Candidate.score`.

    Raises:
        ValueError: If *candidates* is empty.
    """
    if not candidates:
        raise ValueError("Cannot select a champion from zero candidates")
    return max(candidates, key=lambda candidate: candidate.score)


def run_pipeline(
    model_types: Sequence[str] = MODEL_TYPES,
    *,
    tune: bool = True,
    threshold: float = DEFAULT_THRESHOLD,
) -> RunSummary:
    """Execute the full pipeline and promote the champion if it beats the incumbent.

    Every model is trained, evaluated, and logged to MLflow. Only the best of
    them is compared against the current champion, and only if it wins on
    :data:`SELECTION_METRIC` does it overwrite ``settings.model_path`` and gain
    a Model Registry version. A model that raises aborts the whole run: a
    champion picked from the survivors would silently not be the best of the
    set that was asked for.

    Args:
        model_types: Models to train, in tie-breaking order.
        tune: Run GridSearchCV per model. False trains baselines only.
        threshold: Operating decision threshold for reported metrics.

    Returns:
        A :class:`RunSummary` describing every candidate and the promotion.

    Raises:
        ValueError: If *model_types* is empty or names an unknown model, or if
            *threshold* is not strictly between 0 and 1.
    """
    if not model_types:
        raise ValueError("model_types must name at least one model")
    unknown = sorted(set(model_types) - set(MODEL_TYPES))
    if unknown:
        raise ValueError(
            f"Unknown model_types {unknown}; expected one of {MODEL_TYPES}"
        )
    if not 0.0 < threshold < 1.0:
        raise ValueError(f"threshold must lie in (0, 1), got {threshold}")

    configure_tracking()
    X_train, X_test, y_train, y_test = load_split(seed=settings.random_seed)

    registry_dir = settings.model_path.parent
    plots_root = registry_dir / PLOTS_DIRNAME

    candidates = tuple(
        train_candidate(
            X_train,
            y_train,
            X_test,
            y_test,
            model_type,
            tune=tune,
            threshold=threshold,
            registry_dir=registry_dir,
            plots_root=plots_root,
        )
        for model_type in model_types
    )

    champion = select_champion(candidates)
    incumbent = incumbent_score(settings.model_path)
    promoted = incumbent is None or champion.score > incumbent

    if promoted:
        promote_model(champion.artifact_path, settings.model_path)
        version = register_champion(champion.run_id)
        logger.info(
            "Promoted %s (%s=%.4f) as registry version %d",
            champion.model_version,
            SELECTION_METRIC,
            champion.score,
            version,
        )
    else:
        logger.info(
            "Champion %s (%s=%.4f) did not beat the incumbent (%.4f); nothing promoted",
            champion.model_version,
            SELECTION_METRIC,
            champion.score,
            incumbent,
        )

    return RunSummary(
        candidates=candidates,
        champion=champion,
        incumbent_score=incumbent,
        promoted=promoted,
    )


def _build_parser() -> argparse.ArgumentParser:
    """Return the command-line parser for this script."""
    parser = argparse.ArgumentParser(
        prog="run_pipeline",
        description="Train every model, then promote the champion if it improves on the incumbent.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=MODEL_TYPES,
        default=list(MODEL_TYPES),
        metavar="MODEL",
        help=f"Models to train (default: all of {', '.join(MODEL_TYPES)}).",
    )
    parser.add_argument(
        "--no-tune",
        dest="tune",
        action="store_false",
        help="Skip GridSearchCV and train baseline hyperparameters only.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help=f"Operating decision threshold (default: {DEFAULT_THRESHOLD}).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point.

    Args:
        argv: Argument vector; defaults to ``sys.argv[1:]``.

    Returns:
        ``0`` on success, ``1`` if the pipeline raised.
    """
    args = _build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    try:
        summary = run_pipeline(args.models, tune=args.tune, threshold=args.threshold)
    except Exception:
        logger.exception("Pipeline failed")
        return 1

    for candidate in summary.candidates:
        marker = "*" if candidate is summary.champion else " "
        logger.info(
            "%s %-14s %s=%.4f",
            marker,
            candidate.model_type,
            SELECTION_METRIC,
            candidate.score,
        )
    logger.info(
        "Champion %s %s",
        summary.champion.model_version,
        "promoted" if summary.promoted else "not promoted",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
