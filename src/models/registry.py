"""Model serialisation and registry helpers.

Artifacts are stored as joblib files under models/registry/.
Filenames embed the model type and ISO timestamp for easy sorting.
"""

from __future__ import annotations

from pathlib import Path

from sklearn.pipeline import Pipeline


def save_model(pipeline: Pipeline, model_type: str, output_dir: Path) -> Path:
    """Serialise *pipeline* to a joblib file and return the saved path.

    Filename format: ``{model_type}__{timestamp}.pkl``

    Args:
        pipeline: Fitted sklearn Pipeline to serialise.
        model_type: Short label used in the filename (e.g. 'xgboost').
        output_dir: Directory under which the artifact is written.

    Returns:
        Path to the newly created .pkl file.
    """
    raise NotImplementedError("Implement in Session 8 training")


def load_model(path: Path) -> Pipeline:
    """Deserialise a joblib Pipeline artifact from disk.

    Args:
        path: Absolute path to the .pkl file.

    Returns:
        Fitted sklearn Pipeline.

    Raises:
        FileNotFoundError: If *path* does not exist.
    """
    ...
