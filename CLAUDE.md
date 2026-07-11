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

**Session log conventions:** each session below corresponds to a merged PR (evidence-based numbering). Some real-time sessions were design- or walkthrough-only and didn't produce a merge; those are collapsed into the following session where the work landed. Linear numbering optimizes for git-history navigability.

### Session 01 — Architecture & project design

- **Scope:** Architecture decision, project structure design, CLAUDE.md created.
- **Key decisions:** Classical-ML / MLOps-showcase framing (Project 2, complementing the CV-focused surface-roughness-ml); AI4I 2020 chosen for binary machine-failure classification.

### Session 02 — Project scaffold

- **Scope:** Full project scaffold — config files, CI/CD, Dockerfile, src stubs, test stubs, README, LICENSE.
- **Key decisions:** Pydantic `BaseSettings` (`src/config.py` + `.env`) as the single source of truth for all paths and secrets — no hardcoded paths anywhere downstream.

### Session 03 — Data download script *(no PR — infra scaffolding)*

- **Scope:** `scripts/download_data.py` — fetch the AI4I 2020 CSV from the UCI ML repository.
- **Key decisions:** SHA256 integrity check against a pinned `EXPECTED_SHA256` (mismatch → `ValueError`; empty constant prints the digest to bootstrap it); idempotent — skips if the CSV already exists; extracts the single CSV member from the downloaded zip; output path flows from `src/config.settings`, never hardcoded.

### Session 04 — EDA notebook + CI/CD scaffold ([PR #1](https://github.com/NassabOussama/predictive-maintenance-ml/pull/1))

- **Scope:** `notebooks/01_EDA.ipynb` across four sections — data load, class balance & missing values, feature distributions by class, correlations + engineered-feature preview.
- **Key decisions:** Class-balance analysis confirmed the ~3.4% failure rate (severe imbalance) that drives the later class-weight strategy; failure-mode sub-labels (TWF/HDF/PWF/OSF/RNF) flagged as target leakage to drop.
- **Bug caught / lesson:** Not-yet-implemented module stubs forced two CI concessions in this PR — placeholder bodies raised `NotImplementedError` so mypy would pass, and the coverage gate was temporarily lowered to 30% until real features land.

### Session 05 — Feature engineering pipeline ([PR #2](https://github.com/NassabOussama/predictive-maintenance-ml/pull/2))

- **Scope:** `src/data/features.py` — three engineered features (`temp_delta`, `power`, `tool_wear_torque`), ordinal `Type` encode (L<M<H), StandardScaler, all inside one sklearn Pipeline; leakage/ID columns dropped in `split_features_target`.
- **Key decisions:** Feature engineering lives *inside* the sklearn Pipeline (fit on the train split only, so the scaler never sees held-out data) rather than as a precomputed parquet — the Pipeline is the single source of truth, so `processed_data_path` is deliberately never written.
- **Bug caught / lesson:** First real unit-test bug catch — the `FunctionTransformer` needed a `feature_names_out` callable (`_engineered_feature_names`) to advertise its output schema, or the pipeline fails to fit under sklearn ≥1.5; tests exercised the fit path and caught the latent break before merge (fix `388c083`).

### Session 06 — Model training ([PR #3](https://github.com/NassabOussama/predictive-maintenance-ml/pull/3))

- **Scope:** `src/models/train.py` — `train_model` + `tune_hyperparams` for LogReg, RandomForest, and XGBoost via `GridSearchCV`.
- **Key decisions:** Class imbalance handled per-estimator — `class_weight='balanced'` for LogReg/RF, `scale_pos_weight = negatives/positives` for XGBoost; hyperparameter search uses stratified 5-fold CV scoring ROC-AUC (`StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)`).

### Session 07 — Model evaluation ([PR #4](https://github.com/NassabOussama/predictive-maintenance-ml/pull/4))

- **Scope:** `src/models/evaluate.py` — `evaluate_model` (metrics at a threshold) + `plot_metrics` (confusion-matrix & feature-importance PNGs), with threshold analysis.
- **Key decisions:** Metrics reported at multiple thresholds; `_best_f1_threshold` sweeps the precision-recall curve for the F1-optimal operating point (truncating the trailing PR-curve point that has no matching threshold).
- **Bug caught / lesson:** Second "verify against reality" catch — the F1 sweep needed a degenerate-case guard: on single-class input every F1 is zero and `argmax` would pick an arbitrary point, so it falls back to `DEFAULT_THRESHOLD`; a unit test for that edge case validated the guard before commit.

### Session 08 — Model registry ([PR #5](https://github.com/NassabOussama/predictive-maintenance-ml/pull/5))

- **Scope:** `src/models/registry.py` — `save_model`/`load_model`/`load_metadata`/`promote_model`; timestamped joblib artifacts, each paired with a JSON sidecar.
- **Key decisions:** JSON sidecar pattern — every `.pkl` gets a `.json` carrying `model_type`/timestamp/`git_sha`/metrics, so metadata survives champion promotion (`promote_model` copies artifact + sidecar together into the champion slot).
- **Bug caught / lesson:** First cross-platform CI catch — `_validate_model_type` rejects backslash explicitly because `Path.name` treats `\` as a separator on Windows but an ordinary character on POSIX; the explicit check keeps an artifact written on one platform valid on both (fix `6baf5da`).

### Session 09 — MLflow tracking ([PR #6](https://github.com/NassabOussama/predictive-maintenance-ml/pull/6))

- **Scope:** `src/tracking.py` — `configure_tracking`, `log_training_run`, `register_champion` with sidecar-driven provenance.
- **Key decisions:** One experiment per project; `log_training_run` reads `model_version`/`git_sha`/`metrics` straight off the registry JSON sidecar rather than recomputing; sqlite backend store (`sqlite:///mlruns/mlflow.db`) with an auto-created parent dir so a fresh clone doesn't fail.
- **Bug caught / lesson:** Dependency-version drift — MLflow 3.14 (resolved in CI) promoted the `file://` backend from a `FutureWarning` to a hard `MlflowException`, while the local venv still had 3.12; fixed by pinning `mlflow>=3.12,<4` and using a sqlite test store for local/CI parity (fix `919b736`).

### Session 10 — Data loader + run_pipeline orchestration ([PR #7](https://github.com/NassabOussama/predictive-maintenance-ml/pull/7))

- **Scope:** `src/data/loader.py` (`load_raw`, `validate_schema`) + `scripts/run_pipeline.py` end-to-end (load → engineer → train → evaluate → register) with incumbent-gated champion promotion.
- **Key decisions:** `run_pipeline` owns champion-selection policy — promote on ROC-AUC only when a run beats the incumbent; verified against the real CSV (logreg 0.9393 / RF 0.9752 / XGBoost 0.9859).
- **Bug caught / lesson:** Two catches — (1) `loader.py` was still a bare-`...` stub, undiscovered because `features.py` tests build DataFrames inline via the `sample_raw_df` fixture and never call `load_raw`; surfaced during survey. (2) skops serialization — MLflow 3.x switched default sklearn logging from cloudpickle to skops, which refuses first-party functions; fixed with explicit `cloudpickle` serialization + a round-trip regression test (fixes `0961c4d`, `6723986`).

### Session 11 — API predictor + schemas ([PR #8](https://github.com/NassabOussama/predictive-maintenance-ml/pull/8))

- **Scope:** `src/api/predictor.py` inference wrapper + tests for `src/api/schemas.py`; `trained_pipeline` conftest fixture (seeded LogisticRegression, no committed binary).
- **Key decisions:** `Predictor` owns the snake_case→raw-column map (`FIELD_TO_COLUMN`), not the API routes; `model_version` resolved sidecar-first — `best_model.pkl` has a version-free stem, so its `.json` sidecar preserves the real run name (e.g. `xgboost__…`), with a filename-stem fallback; the sidecar is read exactly once at init so a dual read can't race a concurrent promotion.

### Session 12 — FastAPI main + integration + coverage gate 80% ([PR #9](https://github.com/NassabOussama/predictive-maintenance-ml/pull/9))

- **Scope:** `src/api/main.py` — `/health`, `/predict`, `/predict/batch` with integration tests; coverage gate restored to 80%.
- **Key decisions:** Predictor is a lazy `@lru_cache(maxsize=1)` singleton behind `Depends(get_predictor)` — not loaded at import (conftest imports `app` before `best_model.pkl` exists; tests swap it via `dependency_overrides`); `/predict` defaults to the sidecar's F1-optimal `best_threshold` (~0.9746), **not** 0.5, with an optional `?threshold=` override (`Query`, 422 out-of-band); coverage gate 30%→80% now that `src/` is complete (fulfills the Session 04 TODO).
- **Bug caught / lesson:** First green-on-first-try PR since Session 05 — root cause was verifying design assumptions during the *design* phase (reading the sidecar's nested `metrics.best_threshold` structure before designing the `Predictor` property) rather than discovering them at test/CI time. *"Verify assumptions where they live, not where they crash."*

### Session 13 — Docker + CI hygiene ([PR #10](https://github.com/NassabOussama/predictive-maintenance-ml/pull/10))

- **Scope:** Multi-stage Dockerfile (builder → runtime) baking the champion `best_model.pkl`+`.json` for zero-config `docker run`, `HEALTHCHECK` via stdlib `urllib`; `.dockerignore`; CI hygiene across `ci.yml`/`docker.yml`.
- **Key decisions:** `.dockerignore` uses the glob `models/registry/*` (not the directory) so last-match negations can re-include the champion files — Docker skips excluded *directories* entirely, so a dir-exclude would make the negations unreachable; CI `push` scoped to `branches:[main]` (kills the duplicate push+PR run), workflow-level `permissions: contents: read`, `concurrency` cancel-in-progress, `timeout-minutes` (15 ci / 20 docker).

### Session 14 — Docker champion fix, CI-caught follow-up ([PR #11](https://github.com/NassabOussama/predictive-maintenance-ml/pull/11))

- **Scope:** One-commit fix (`5b10f05`) to the `docker.yml` build failure that surfaced when PR #10 merged.
- **Key decisions:** Crossed the versioning line from sidecar-only to **sidecar + git** for the champion artifacts, so the demo image is reproducible from a clean checkout.
- **Bug caught / lesson:** Third CI-caught bug story — the `.dockerignore` negations were correct but *moot*: they re-include a file from the build **context**, but the champion `.pkl`/`.json` were never tracked (gitignored via `models/registry/*` + `*.pkl`), so a fresh CI checkout had nothing to `COPY` (context was 61.62 kB, under the 68 kB pkl). Fixed with last-match-wins `.gitignore` negations at end of file (`!models/registry/best_model.pkl` + `.json`). Lesson: `.dockerignore` governs the build context, not what git tracks — a file must be in the repo before a negation can re-include it.

### Session 15 — README portfolio polish ([PR #12](https://github.com/NassabOussama/predictive-maintenance-ml/pull/12))

- **Scope:** README 68→218 lines — portfolio-facing doc: what-it-demonstrates hook, dataset/leakage reasoning, modeling approach, architecture separation-of-concerns table, engineering + verification methodology sections, "How this was built" paragraph, accurate project tree.
- **Key decisions:** Architecture table names three boundary pairs (storage vs policy: registry vs run_pipeline; tracking vs metrics: tracking vs evaluate; contract vs routing: predictor vs main); every technical claim re-verified against code before writing; no fabricated metrics — XGBoost ROC-AUC 0.9859 cited with `best_model.json` as the source; three CI-caught bug narratives linked to PRs #5/#6/#11.

### Session 16 — README stack badges ([PR #13](https://github.com/NassabOussama/predictive-maintenance-ml/pull/13))

- **Scope:** Eight shields.io stack badges (Python 3.12, scikit-learn 1.5+, XGBoost 2.0+, MLflow, FastAPI, Pydantic v2, Docker, GitHub Actions) as a contiguous cluster below the status badges; plain-text `**Stack:**` line removed.
- **Key decisions:** Versions verified, not fabricated — Python 3.12 from `ci.yml`, scikit-learn 1.5+ / XGBoost 2.0+ from `requirements.txt` (`>=` pins shown as `+` suffix); matches the surface-roughness-ml portfolio convention while keeping the two READMEs honestly different (MLOps engineering vs CV benchmarking).

### Session 17 — Railway deploy + live demo section ([PR #14](https://github.com/NassabOussama/predictive-maintenance-ml/pull/14))

- **Scope:** Live deploy on Railway (`predictive-maintenance-ml-production.up.railway.app`) + a README "Live demo" section; both `/health` and `/predict` verified live via `curl.exe` from PowerShell.
- **Key decisions:** Zero Dockerfile/`railway.toml` changes needed — the unmodified image's hardcoded port 8000 + `EXPOSE 8000` already aligned with Railway's default routing (a proposed `$PORT`/`railway.toml` refactor was rejected as manufactured no-op scope); the baked XGBoost champion serves at `default_threshold` ~0.9746. Live validation caught an unverified illustrative number from Session 15's README — `failure_probability: 0.034` was corrected to the real model output `0.0000383` (~1000× smaller) in the same PR — "verify against reality" methodology applied to its own docs.
