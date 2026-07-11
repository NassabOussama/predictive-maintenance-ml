# Predictive Maintenance ML Pipeline

[![CI](https://github.com/nassaboussama/predictive-maintenance-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/nassaboussama/predictive-maintenance-ml/actions/workflows/ci.yml)
[![Docker](https://github.com/nassaboussama/predictive-maintenance-ml/actions/workflows/docker.yml/badge.svg)](https://github.com/nassaboussama/predictive-maintenance-ml/actions/workflows/docker.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)]()
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5+-F7931E?logo=scikit-learn&logoColor=white)]()
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-0088CC?logo=xgboost&logoColor=white)]()
[![MLflow](https://img.shields.io/badge/MLflow-Tracking-0194E2?logo=mlflow&logoColor=white)]()
[![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)]()
[![Pydantic](https://img.shields.io/badge/Pydantic-v2-E92063?logo=pydantic&logoColor=white)]()
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)]()
[![GitHub Actions](https://img.shields.io/badge/GitHub_Actions-CI-2088FF?logo=github-actions&logoColor=white)]()

MLOps portfolio project: binary machine-failure prediction on the
[AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) (UCI).

---

## Live demo

The champion model runs live on Railway:

- **API:** https://predictive-maintenance-ml-production.up.railway.app
- **Interactive docs (Swagger UI):** https://predictive-maintenance-ml-production.up.railway.app/docs
- **Health:** https://predictive-maintenance-ml-production.up.railway.app/health

Example prediction:

```bash
curl -X POST https://predictive-maintenance-ml-production.up.railway.app/predict \
  -H "Content-Type: application/json" \
  -d '{
    "type": "M",
    "air_temperature_k": 298.1,
    "process_temperature_k": 308.6,
    "rotational_speed_rpm": 1551,
    "torque_nm": 42.8,
    "tool_wear_min": 0
  }'
```

Response:

```json
{
  "failure_probability": 0.0000383,
  "predicted_failure": false,
  "threshold_used": 0.9746,
  "model_version": "xgboost__20260710T153032"
}
```

> Deployed on Railway's trial tier. If the demo is offline, the full stack runs locally with `docker compose up`.

## What this demonstrates

- **Reproducible pipeline** — one command from raw CSV to a registered champion model.
- **Experiment tracking & model registry** — every run logged to MLflow; champions promoted on ROC-AUC.
- **Typed & tested** — full type hints, 80% coverage gate enforced in CI.
- **Production serving** — FastAPI inference API with single and batch endpoints.
- **Containerized** — multi-stage Docker build, champion model baked in for demo.
- **CI/CD** — lint, type-check, and test on every push; image build on merge to `main`.

## Dataset & problem

The AI4I 2020 dataset is ~10,000 synthetic rows of machine sensor readings with a
~3.4% failure rate — an imbalanced binary classification problem. The task is to
predict `Machine failure` from air/process temperature, rotational speed, torque, and
tool wear. Per-failure-mode sub-labels (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) are dropped
during feature engineering because they leak the target.

## Modeling approach

Three model families are compared on a stratified 80/20 split with 5-fold cross-validated
tuning: Logistic Regression, Random Forest, and XGBoost. **ROC-AUC** is the selection
metric — robust to the class imbalance, which is additionally handled with
`class_weight='balanced'` (LogReg / RF) and `scale_pos_weight` (XGBoost).

The current champion is **XGBoost at ROC-AUC 0.9859**. That figure is evidence, not a
claim: the champion selection metric is visible in
[`models/registry/best_model.json`](models/registry/best_model.json) and in the MLflow
UI after running `mlflow ui`.

## Architecture — separation of concerns

The codebase follows a strict "one module, one concern" boundary discipline, so each
responsibility lives in exactly one place:

| Concern | Owned by | Not by |
|---------|----------|--------|
| Model storage (serialize / load artifacts) | `src/models/registry.py` | — |
| Champion selection policy | `scripts/run_pipeline.py` | `registry.py` |
| MLflow observability (runs, params, artifacts) | `src/tracking.py` | — |
| Metrics computation | `src/models/evaluate.py` | `tracking.py` |
| Model I/O contract (load once, predict) | `src/api/predictor.py` | — |
| HTTP routing | `src/api/main.py` | `predictor.py` |

Each boundary keeps the codebase legible to someone reading it cold: storage never
decides which model wins, routing never touches serialization.

## API

Start the server:

```bash
uvicorn src.api.main:app --reload
# → http://localhost:8000/docs   (interactive Swagger UI)
```

Single prediction:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "type": "M",
    "air_temperature_k": 298.1,
    "process_temperature_k": 308.6,
    "rotational_speed_rpm": 1551,
    "torque_nm": 42.8,
    "tool_wear_min": 0
  }'
```

```json
{
  "failure_probability": 0.0000383,
  "predicted_failure": false,
  "threshold_used": 0.9746,
  "model_version": "xgboost__20260710T153032"
}
```

Also available: `GET /health` (liveness + model version) and `POST /predict/batch`
(`{ "items": [ ... ] }` → `{ "predictions": [ ... ] }`).

## Engineering methodology

Structural verification is necessary but not sufficient. Integration bugs surface only
when modules run against each other in production-like environments — three distinct
classes surfaced across this project, each caught by CI where a unit test structurally
could not:

- **Cross-platform path handling ([PR #5](https://github.com/nassaboussama/predictive-maintenance-ml/pull/5)).**
  CI caught a Windows/POSIX divergence in `_validate_model_type`: a backslash is a path
  separator on Windows but a literal character on POSIX, so identical input validated
  differently across platforms. Single-commit fix.
- **Dependency-version drift ([PR #6](https://github.com/nassaboussama/predictive-maintenance-ml/pull/6)).**
  CI resolved mlflow 3.14 while the local venv had 3.12; the newer version promoted a
  deprecated `file://` store from warning to hard exception. Fixed with a `>=3.12,<4`
  pin plus a sqlite test store.
- **Repository-state drift ([PR #11](https://github.com/nassaboussama/predictive-maintenance-ml/pull/11)).**
  Docker `COPY` failed on a fresh CI checkout because the champion `.pkl` was gitignored.
  The design assumed the artifact was present; the implementation never tracked it. Fixed
  with last-match-wins `.gitignore` negations.

## Verification methodology

One methodology shift proved measurable: verifying design assumptions during the design
phase, rather than at test/CI phase, produced the first green-on-first-try PR in the
project's history ([PR #9](https://github.com/nassaboussama/predictive-maintenance-ml/pull/9)).
Root cause: reading the sidecar JSON structure *before* designing the Predictor property
that reads it. The pattern in one line — **verify assumptions where they live, not where
they crash.**

---

## Quick start

```bash
git clone https://github.com/nassaboussama/predictive-maintenance-ml.git
cd predictive-maintenance-ml
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements-dev.txt
cp .env.example .env
pre-commit install
```

## Download data

```bash
python scripts/download_data.py
```

## Run the full pipeline

```bash
python scripts/run_pipeline.py
```

## Run tests

```bash
pytest tests/ --cov=src
```

## Docker

```bash
docker compose up
# API at http://localhost:8000 · MLflow UI at http://localhost:5000
```

---

## How this was built

Built via pair-programming with Claude (Anthropic's AI assistant). Design decisions,
tradeoffs, and diagnostic reasoning documented in the commit history and PR descriptions
are mine — the AI accelerated implementation.

---

## Project structure

```
predictive-maintenance-ml/
├── src/
│   ├── config.py            # Pydantic BaseSettings — single source of truth
│   ├── tracking.py          # MLflow: configure_tracking(), log_training_run()
│   ├── data/                # loader.py, features.py
│   ├── models/              # train.py, evaluate.py, registry.py
│   └── api/                 # main.py, schemas.py, predictor.py
├── tests/                   # unit/ + integration/
├── scripts/                 # download_data.py, run_pipeline.py
├── notebooks/               # 01_EDA.ipynb
├── Dockerfile               # multi-stage build
├── docker-compose.yml
└── pyproject.toml           # black, isort, ruff, pytest, mypy
```

See [CLAUDE.md](CLAUDE.md) for the full architecture, conventions, feature engineering
spec, API contract, and CI/CD design.

---

## License

MIT — see [LICENSE](LICENSE).
