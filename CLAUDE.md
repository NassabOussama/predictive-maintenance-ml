# CLAUDE.md — Predictive Maintenance ML Pipeline

## Project identity

**Repo:** `predictive-maintenance-ml`
**Author:** Oussama Nassab — Master's student, UQAR
**Portfolio role:** MLOps showcase (Project 2). Complements Project 1 (surface-roughness-ml) which focused on deep learning / computer vision. This project focuses on classical ML, tabular data, and production engineering.
**Dataset:** AI4I 2020 Predictive Maintenance Dataset (UCI) — binary classification, predict machine failure.

---

## Hard rules — always follow these

1. **Python 3.12 only.** No walrus operators in places that confuse older linters; use them freely elsewhere.
2. **Virtual environment assumed.** Never suggest `pip install` without `--break-system-packages` if outside a venv. Inside venv: plain `pip install`.
3. **No Jupyter in `src/`.** Notebooks live in `notebooks/`. All importable code lives in `src/`.
4. **Type hints on every function signature.** Use `from __future__ import annotations` at the top of every module.
5. **Docstrings on every public function/class.** One-line summary + Args/Returns for anything non-trivial.
6. **No hardcoded paths.** All paths flow from `src/config.py` (a Pydantic `BaseSettings` class reading from `.env`).
7. **No secrets in code.** API keys, DB URIs, MLflow tracking URIs all come from environment variables.
8. **Black + isort + ruff on every file before committing.** CI will reject non-compliant code.
9. **Tests must be written alongside features, not after.** New module → new `tests/` file in the same PR.
10. **`main` branch is protected.** Work on feature branches. Merge via PR (even solo).

---

## Repository layout

```
predictive-maintenance-ml/
├── .github/
│   └── workflows/
│       ├── ci.yml          # lint + test on every push/PR
│       └── docker.yml      # build & push Docker image on main merge
├── data/
│   ├── raw/                # original CSV(s) — gitignored, never modified
│   └── processed/          # feature-engineered outputs — gitignored
├── mlruns/                 # MLflow local store — gitignored
├── models/
│   └── registry/           # serialized .pkl / .joblib artifacts — gitignored
├── notebooks/
│   ├── 01_EDA.ipynb
│   ├── 02_feature_engineering.ipynb
│   └── 03_model_comparison.ipynb
├── src/
│   ├── __init__.py
│   ├── config.py           # Pydantic BaseSettings — single source of truth
│   ├── tracking.py         # MLflow: configure_tracking(), log_training_run()
│   ├── data/
│   │   ├── __init__.py
│   │   ├── loader.py       # load_raw(), validate_schema()
│   │   └── features.py     # build_features() — sklearn Pipeline
│   ├── models/
│   │   ├── __init__.py
│   │   ├── train.py        # train_model(), tune_hyperparams()
│   │   ├── evaluate.py     # evaluate_model(), plot_metrics()
│   │   └── registry.py     # save_model(), load_model()
│   └── api/
│       ├── __init__.py
│       ├── main.py         # FastAPI app
│       ├── schemas.py      # Pydantic request/response models
│       └── predictor.py    # inference wrapper (loads model once at startup)
├── tests/
│   ├── conftest.py
│   ├── unit/
│   │   ├── test_features.py
│   │   ├── test_schemas.py
│   │   └── test_predictor.py
│   └── integration/
│       └── test_api.py
├── scripts/
│   ├── download_data.py    # fetches AI4I dataset from UCI
│   └── run_pipeline.py     # end-to-end: load → engineer → train → register
├── .env.example            # template — copy to .env, never commit .env
├── .gitignore
├── .pre-commit-config.yaml
├── docker-compose.yml
├── Dockerfile
├── pyproject.toml          # single config file: black, isort, ruff, pytest, mypy
├── requirements.txt        # pinned prod deps (pip-compile output)
├── requirements-dev.txt    # unpinned dev deps (pytest, black, ruff, etc.)
├── LICENSE                 # MIT
├── README.md
└── CLAUDE.md               # ← this file
```

---

## Tech stack & versions

| Tool | Version | Purpose |
|------|---------|---------|
| Python | 3.12 | Runtime |
| scikit-learn | ≥1.5 | Pipelines, LogReg, RandomForest |
| xgboost | ≥2.0 | Gradient boosting |
| mlflow | ≥2.14 | Experiment tracking |
| fastapi | ≥0.111 | REST API |
| uvicorn | ≥0.30 | ASGI server |
| pydantic | v2 | Config + schemas |
| pydantic-settings | ≥2.3 | `.env` loading |
| pandas | ≥2.2 | Tabular data |
| numpy | ≥1.26 | Numerics |
| joblib | ≥1.4 | Model serialization |
| httpx | ≥0.27 | Async HTTP client (for integration tests) |
| pytest | ≥8 | Testing |
| pytest-cov | ≥5 | Coverage |
| black | ≥24 | Formatting |
| isort | ≥5.13 | Import sorting |
| ruff | ≥0.4 | Linting |
| mypy | ≥1.10 | Type checking |
| pre-commit | ≥3.7 | Git hooks |

---

## Environment variables (`.env.example`)

```dotenv
# MLflow
MLFLOW_TRACKING_URI=sqlite:///mlruns/mlflow.db
MLFLOW_EXPERIMENT_NAME=predictive-maintenance

# API
API_HOST=0.0.0.0
API_PORT=8000
MODEL_PATH=models/registry/best_model.pkl

# Data
RAW_DATA_PATH=data/raw/ai4i2020.csv
PROCESSED_DATA_PATH=data/processed/features.parquet
```

---

## MLflow conventions

- **One experiment per project:** `predictive-maintenance`
- **Run naming:** `{model_type}__{timestamp}` e.g. `xgboost__20240601T143022`
- **Logged always:** params dict, metrics (`roc_auc`, `f1`, `precision`, `recall`, `accuracy`), confusion matrix PNG, feature importance PNG, sklearn Pipeline artifact
- **Tags:** `model_type`, `dataset_version`, `git_sha` (auto-inject from `git rev-parse HEAD`)
- **Model registry:** register runs that beat the current champion on ROC-AUC

---

## Feature engineering notes (AI4I 2020)

Raw columns: `UDI`, `Product ID`, `Type`, `Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`, `Tool wear [min]`, `Machine failure`, `TWF`, `HDF`, `PWF`, `OSF`, `RNF`

**Target:** `Machine failure` (binary)

**Drop:** `UDI`, `Product ID`, `TWF`, `HDF`, `PWF`, `OSF`, `RNF` (failure mode sub-labels leak the target)

**Encode:** `Type` → ordinal (L=0, M=1, H=2) — reflects quality tier ordering

**Engineer:**
- `temp_delta = Process temperature - Air temperature` (thermal stress proxy)
- `power = Torque × (Rotational speed × 2π / 60)` (mechanical power in Watts)
- `tool_wear_torque = Tool wear × Torque` (interaction — wear under load)

**Scale:** StandardScaler on all numeric features (inside Pipeline, fitted on train only)

**Class imbalance:** ~3.4% failure rate → use `class_weight='balanced'` for LogReg/RF, `scale_pos_weight` for XGBoost. Also log metrics at multiple thresholds.

---

## Model comparison protocol

1. Fixed random seed: `RANDOM_SEED = 42`
2. Stratified train/test split: 80/20
3. Stratified 5-fold CV on train set for hyperparameter tuning
4. `GridSearchCV` for LogReg + RF; `XGBoost` with early stopping on eval set
5. Primary metric for model selection: **ROC-AUC** (robust to imbalance)
6. Secondary metrics reported: F1 (macro), precision, recall at 0.5 threshold AND at threshold maximizing F1
7. Final evaluation: retrain best config on full train, evaluate on held-out test

---

## API contract

### `GET /health`
```json
{ "status": "ok", "model_version": "xgboost__20240601T143022" }
```

### `POST /predict`
Request:
```json
{
  "type": "M",
  "air_temperature_k": 298.1,
  "process_temperature_k": 308.6,
  "rotational_speed_rpm": 1551,
  "torque_nm": 42.8,
  "tool_wear_min": 0
}
```
Response:
```json
{
  "failure_probability": 0.034,
  "predicted_failure": false,
  "threshold_used": 0.5,
  "model_version": "xgboost__20240601T143022"
}
```

### `POST /predict/batch`
Request: `{ "items": [ <same as above>, ... ] }`
Response: `{ "predictions": [ <same as above>, ... ] }`

---

## CI/CD (GitHub Actions)

### `ci.yml` — triggers: push to any branch, PR to main
Steps:
1. Checkout
2. Set up Python 3.12
3. Install deps (`requirements.txt` + `requirements-dev.txt`)
4. `ruff check src/ tests/`
5. `black --check src/ tests/`
6. `isort --check src/ tests/`
7. `mypy src/`
8. `pytest tests/ --cov=src --cov-report=xml --cov-fail-under=80`
9. Upload coverage to Codecov (optional)

### `docker.yml` — triggers: push to main
Steps:
1. Checkout
2. Set up Docker Buildx
3. Login to GitHub Container Registry (GHCR)
4. Build image: `ghcr.io/nassaboussama/predictive-maintenance-ml:latest`
5. Push image

---

## Testing conventions

- **Unit tests:** pure functions only, no I/O, mock filesystem with `tmp_path`
- **Integration tests:** spin up FastAPI with `httpx.AsyncClient(app=app)` — no real network
- **Fixtures in `conftest.py`:** `sample_raw_df`, `sample_features_df`, `trained_pipeline`, `test_client`
- **Coverage target:** 80% minimum (enforced in CI)
- **Naming:** `test_<what>_<condition>_<expected>` e.g. `test_build_features_missing_column_raises_value_error`

---

## Git workflow

```
main          ← protected, always deployable
  └── feature/01-project-structure
  └── feature/02-eda-notebook
  └── feature/03-feature-engineering
  └── feature/04-model-training
  └── feature/05-mlflow-integration
  └── feature/06-fastapi-endpoint
  └── feature/07-tests
  └── feature/08-github-actions
  └── feature/09-docker
  └── feature/10-readme-polish
```

Commit message format: `type(scope): short description`
Types: `feat`, `fix`, `refactor`, `test`, `docs`, `ci`, `chore`

Example: `feat(features): add power and tool_wear_torque engineered features`

---

## Docker

```dockerfile
# Multi-stage build
FROM python:3.12-slim AS builder
# install deps

FROM python:3.12-slim AS runtime
# copy only what's needed
# COPY models/registry/best_model.pkl (baked in for demo; mount in production)
EXPOSE 8000
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

Image target size: < 500 MB. No GPU dependencies.

---

## Session log (append as project progresses)

| Session | Date | What was done |
|---------|------|---------------|
| 01 | 2026-05-28 | Architecture decision, project structure design, CLAUDE.md created |
| 02 | 2026-05-28 | Full project scaffold: config files, CI/CD, Dockerfile, src stubs, test stubs, README, LICENSE |
