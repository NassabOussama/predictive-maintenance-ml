"""End-to-end pipeline runner: load → engineer → train → evaluate → register.

Usage:
    python scripts/run_pipeline.py
"""

from __future__ import annotations


def run_pipeline() -> None:
    """Execute the full ML pipeline in sequence.

    Steps:
        1. Load and validate raw CSV data.
        2. Build the feature-engineered dataset.
        3. Train and tune LogReg, RandomForest, and XGBoost models.
        4. Evaluate all candidates on the held-out test set.
        5. Register the champion (highest ROC-AUC) to the model registry.

    All runs are tracked in MLflow under the experiment defined by
    ``MLFLOW_EXPERIMENT_NAME``.
    """
    ...


if __name__ == "__main__":
    run_pipeline()
