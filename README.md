# PulseML

> Evidence-first model monitoring with held-out performance evaluation and transparent PSI/KS
> distribution-shift statistics.

[![CI](https://github.com/siddhantchandorkar752-ai/PulseML/actions/workflows/ci.yml/badge.svg)](https://github.com/siddhantchandorkar752-ai/PulseML/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.12--3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

[Open the hosted dashboard](https://pulseml-siddhantchandorkar.streamlit.app/) — the Community
Cloud app may sleep when idle and reflects code merged to `main`.

PulseML answers a narrow, reproducible question: **what evidence changed between a labeled
reference period and a labeled current period?** It presents distribution tests, held-out model
metrics, configurable review signals, and the limits of each conclusion.

It does not claim 24/7 operation, automatic adaptation, business impact, universal thresholds, or
real-world fraud-detection accuracy.

## Start with no dataset

The default dashboard and API use a deterministic synthetic transaction scenario. It intentionally
shifts several feature distributions so every layer—validation, training, drift statistics,
performance comparison, alerting, UI, and API—can be exercised without Kaggle access, credentials,
or committed data.

```bash
git clone https://github.com/siddhantchandorkar752-ai/PulseML.git
cd PulseML
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[ui,api]"
streamlit run app.py
```

Open <http://127.0.0.1:8501>.

## What is verified by the implementation

- **VERIFIED — evaluation boundary:** XGBoost is fitted on a stratified training split. Reference
  metrics come only from the untouched holdout; current metrics use labeled current rows.
- **VERIFIED — drift evidence:** every numeric feature receives Population Stability Index (PSI),
  two-sided Kolmogorov–Smirnov statistic/p-value, reference mean, and current mean.
- **VERIFIED — multiple testing:** KS decisions use a Bonferroni-adjusted alpha across the observed
  feature family.
- **VERIFIED — transparent decisions:** a feature crosses the drift criteria when PSI or corrected
  KS crosses its configured boundary. Dataset drift depends on the resulting feature share.
- **VERIFIED — bounded custom data:** UI/API inputs require matching numeric schemas, finite values,
  a binary target with both labels, 200–5,000 rows per period, and at most 50 features.
- **VERIFIED — safe artifact format:** model persistence uses XGBoost's JSON format plus a versioned
  JSON metadata sidecar; PulseML does not use pickle for model loading.
- **VERIFIED — reproducible demo:** the built-in data and model are deterministic for the configured
  seed and are explicitly labeled synthetic.
- **UNVERIFIED — external validity:** no repository benchmark establishes accuracy, calibration,
  fairness, robustness, or value on a real fraud population.
- **UNVERIFIED — public API hosting:** the FastAPI backend is runnable and tested, but this repository
  does not claim a public API deployment.

## Monitoring flow

```text
labeled reference records ─┬─> schema/data validation ─> stratified train/holdout
                           │                                  │
labeled current records ───┴─> PSI + corrected KS            ├─> holdout metrics
                                      │                       └─> current metrics
                                      └──────────────┬────────────────┘
                                                     v
                                      evidence + review signals
                                             │            │
                                      Streamlit UI    FastAPI JSON
```

### PSI

PulseML derives quantile bins from reference values only, compares reference/current proportions,
and sums `(current_share - reference_share) × ln(current_share / reference_share)`. A stable
constant feature returns zero; a changed constant feature fails conspicuously instead of producing
NaN.

### KS testing

Each feature receives a two-sided KS test. The configured family alpha is divided by the number of
features before a p-value decision, making the multiple-testing rule visible in every snapshot.
PSI and KS answer distribution questions; neither proves that a model failed.

### Performance

PulseML reports accuracy, F1, precision, recall, ROC AUC, and average precision for the reference
holdout and current labeled records. The configured performance alert observes F1 change. The
threshold is a review criterion, not an automatic retraining order.

## Analyze your own labeled CSV pair

Choose **Upload labeled CSV pair** in the sidebar. Both files must contain the same numeric feature
columns and the same binary 0/1 target column. Configure the target name in the UI before analysis.
PulseML application code processes uploads in memory and does not intentionally persist them.

Do not upload regulated, identifying, confidential, or production data unless the complete hosted
environment—including platform and network layers—is approved for it.

## FastAPI backend

```bash
uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000/docs> for interactive OpenAPI documentation.

Routes:

- `GET /` — service metadata and discovery links.
- `GET /health` — lightweight health response; does not initialize the model pipeline.
- `GET /v1/demo` — complete deterministic synthetic snapshot.
- `GET /v1/drift` — demo drift evidence.
- `GET /v1/performance` — demo held-out/current performance evidence.
- `GET /v1/alerts` — demo review signals.
- `POST /v1/monitor` — bounded custom labeled records.

Example:

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/v1/demo
```

## Configuration

Copy `.env.example` values into your runtime environment or deployment settings. PulseML does not
load or require a local `.env` file.

- `PULSEML_PSI_THRESHOLD` — per-feature PSI review boundary; default `0.20`.
- `PULSEML_KS_ALPHA` — family-wise KS alpha before Bonferroni division; default `0.05`.
- `PULSEML_DRIFT_SHARE_THRESHOLD` — feature-share boundary; default `0.25`.
- `PULSEML_PERFORMANCE_DROP_THRESHOLD` — F1 decrease boundary; default `0.05`.
- `PULSEML_TARGET_COLUMN` — default binary target; default `is_fraud`.
- `PULSEML_MODEL_PATH` — optional XGBoost JSON artifact path.

All thresholds must be finite proportions strictly between zero and one.

## Test and audit

```bash
python -m pip install -e ".[ui,api,dev,security]"
python -m ruff format --check .
python -m ruff check .
python -m pytest
python -m pip check
python -m pip_audit --local --skip-editable
```

Tests use synthetic fixtures only. They cover data contracts, deterministic generation, held-out
evaluation, drift edge cases, alert language, JSON model round trips, API routes, request bounds,
and a Streamlit `AppTest` render. CI runs on Python 3.12 and 3.13, audits dependencies, and inspects
a source-only wheel.

## Docker

Dashboard:

```bash
docker build -t pulseml .
docker run --rm -p 8501:8501 pulseml
```

API from the same image:

```bash
docker run --rm -p 8000:8000 --entrypoint uvicorn pulseml \
  api.main:app --host 0.0.0.0 --port 8000
```

The image uses an immutable Python 3.12.13 base digest, installs exact direct dependencies, runs as
an unprivileged user, and exposes a Streamlit health check.

## Repository layout

```text
PulseML/
├── app.py                  Streamlit dashboard
├── api/main.py             FastAPI application
├── src/
│   ├── config.py           validated runtime settings
│   ├── data_loader.py      synthetic scenario + CSV contract
│   ├── model.py            held-out XGBoost training + JSON model IO
│   ├── monitor.py          PSI, corrected KS, and performance evidence
│   ├── alerts.py           neutral review signals
│   └── service.py          complete monitoring composition
├── tests/                  offline behavioral and UI/API tests
├── pyproject.toml          exact dependency and tool configuration
├── Dockerfile              non-root dashboard/API image
└── SECURITY.md             private reporting and data boundary
```

Generated datasets, reports, model artifacts, bytecode, virtual environments, and local `.env`
files are intentionally excluded from version control.

## License

[MIT](LICENSE) © 2026 Siddhant Chandorkar.
