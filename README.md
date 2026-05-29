# Predictive Maintenance ML Pipeline

[![CI](https://github.com/nassaboussama/predictive-maintenance-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/nassaboussama/predictive-maintenance-ml/actions/workflows/ci.yml)
[![Docker](https://github.com/nassaboussama/predictive-maintenance-ml/actions/workflows/docker.yml/badge.svg)](https://github.com/nassaboussama/predictive-maintenance-ml/actions/workflows/docker.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

MLOps portfolio project: binary machine-failure prediction on the
[AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) (UCI).

**Stack:** scikit-learn · XGBoost · MLflow · FastAPI · Pydantic v2 · Docker · GitHub Actions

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

## Start the API

```bash
uvicorn src.api.main:app --reload
# → http://localhost:8000/docs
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

## Project structure

See [CLAUDE.md](CLAUDE.md) for the full architecture, conventions, feature engineering spec, API contract, and CI/CD design.

---

## License

MIT — see [LICENSE](LICENSE).
