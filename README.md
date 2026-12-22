
# Retail Intelligence & Recommendation Platform

An end-to-end retail analytics and machine learning platform
transforming historical transaction data into customer intelligence,
retention risk predictions, personalized recommendations,
sales forecasts, and executive decision-support dashboards.

![Python](https://img.shields.io/badge/Python-3.12-3776AB)
![DuckDB](https://img.shields.io/badge/DuckDB-Analytics-FFD700)
![FastAPI](https://img.shields.io/badge/FastAPI-REST_API-009688)
![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED)
![Tests](https://img.shields.io/badge/Tests-109_passed-brightgreen)
![Version](https://img.shields.io/badge/Version-2.0.0-blue)
[![CI](https://github.com/01Priyanshu/Enterprise-E-Commerce-Intelligence-Recommendation-Platform/actions/workflows/ci.yml/badge.svg)](https://github.com/01Priyanshu/Enterprise-E-Commerce-Intelligence-Recommendation-Platform/actions/workflows/ci.yml)

## Executive Dashboard

![Executive Dashboard](docs/executive-dashboard.png)

## Business Problem

Retail organizations need to consolidate large transaction datasets,
identify high-value customers, prioritize retention efforts, improve
product discovery, and forecast sales while maintaining reliable data
quality and reproducible analytical workflows.

This project addresses these requirements through an integrated
data engineering, business intelligence, and machine learning
platform evaluated using real historical retail transactions.

## Key Results

| Capability | Measured result |
|---|---|
| Transaction processing | 1,067,371 real transaction lines |
| Analytical warehouse | Approximately 953,640 rows/sec during Parquet-to-DuckDB construction |
| Query acceleration | 17.2–40.2x faster than Pandas across five analytical workloads |
| Query latency reduction | 94.2–97.5% |
| Storage footprint | 69.9% smaller processed Parquet file compared with source XLSX |
| Customer intelligence | 5,852 modeled customers |
| Customer purchase value | £17.07M historical modeled gross purchase value |
| Customer segmentation | 35.1% relative improvement in silhouette score over rule-based RFM |
| Retention prediction | 18.1% relative improvement in average precision over recency baseline |
| Retention targeting | 1.73x lift over the held-out cohort's non-repurchase rate |
| Product recommendation | 61.3% relative improvement in NDCG@10 over popularity baseline |
| Forecasting | 10.67% relative WAPE reduction against weekly seasonal naive |
| Data quality evaluation | 5,000 controlled injected defects evaluated across five validation rules |
| Automated testing | 109 automated tests passing on Windows and Linux |
| Deployment | Non-root Docker runtime and automated GitHub Actions validation |

All benchmark results are from local experimental evaluations.
These figures are not claims of production deployment, realized
revenue growth, or causal business improvement.

## Architecture

```mermaid
flowchart TD
    A[UCI Online Retail II] --> B[Ingestion and Validation]
    B --> C[Processed Parquet]
    C --> D[DuckDB Analytical Warehouse]
    C --> E[Customer Feature Engineering]

    D --> F[SQL Analytics and Benchmarking]

    E --> G[RFM Segmentation]
    E --> H[Retention Prediction]
    E --> I[Product Recommendation]

    C --> J[Sales Forecasting]

    H --> K[Feature Importance and Drift Monitoring]

    F --> L[Evaluation Reports]
    G --> L
    H --> L
    I --> L
    J --> L
    K --> L

    G --> M[Feature Parquet Artifacts]
    H --> M
    I --> M
    J --> M

    L --> N[FastAPI REST API]
    M --> N

    N --> O[Interactive Retail Intelligence Dashboard]
```

## Dataset

The project uses the UCI Online Retail II dataset, containing
historical transactions from a UK-based non-store retailer.

| Attribute | Value |
|---|---|
| Source records | 1,067,371 |
| Source period | December 2009 – December 2011 |
| Unique source customer IDs | 5,942 |
| Unique source product identifiers | 5,304 |
| Countries | 43 |
| Currency | GBP |

Source:

[Daqing Chen (2012), Online Retail II, UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/502/online+retail+ii)

DOI: 10.24432/C5CG6D

Dataset license: CC BY 4.0.

The source workbook is not included in this repository. Download
it from the UCI repository to reproduce the analytical pipeline.

The historical data supports methodological evaluation rather than
present-day predictions about retail customers or demand.

## Data Engineering

The ingestion pipeline:

- Normalizes transaction fields across both workbook sheets.
- Preserves source lineage and transaction records.
- Classifies purchases, returns, and other transactions.
- Flags missing identifiers, invalid fields, and duplicate candidates.
- Stores processed transactions in Parquet.
- Builds an analytical DuckDB warehouse.
- Applies separate eligibility policies for customer modeling.

### Data Quality Evaluation

A controlled evaluation used 50,000 clean sampled transaction
records and 5,000 injected defects across five validation rules.

The deterministic rules achieved 100% micro-precision and
100% micro-recall on those controlled defects.

This result measures detection of known injected conditions,
not general anomaly detection accuracy.

### Analytical Performance

Five workloads were executed using warmed Pandas and DuckDB
engines, with 10 repetitions per workload.

| Analytical workload | Pandas median | DuckDB median | Speedup |
|---|---:|---:|---:|
| Sales summary | 133.332 ms | 3.319 ms | 40.18x |
| Country sales | 163.032 ms | 7.729 ms | 21.09x |
| Product sales | 158.156 ms | 9.191 ms | 17.21x |
| Customer sales | 155.765 ms | 8.463 ms | 18.41x |
| Monthly sales | 683.287 ms | 20.317 ms | 33.63x |

Query results were checked for equivalence across both engines.
The timings exclude initial data loading and warehouse construction.

## Customer Intelligence

![Customer Intelligence](docs/customer-intelligence.png)

Customer segmentation uses recency, frequency, monetary value,
and additional historical purchase features.

- 5,852 customers included in the modeling population.
- 4,234 repeat customers, representing a 72.35% repeat purchase rate.
- Approximately £17.07M in modeled gross purchase value.
- The highest-spending 20% of modeled customers account for
  77.17% of modeled gross purchase value.

### Segmentation Evaluation

| Method | Silhouette score |
|---|---:|
| Rule-based RFM segmentation | 0.3256 |
| Selected K-means configuration | 0.4399 |

Relative improvement: 35.1%.

Silhouette evaluates internal cluster separation and does not
establish improved commercial outcomes.

## Customer Retention Prediction

![Retention Dashboard](docs/retention-dashboard.png)

The retention workflow predicts the probability of no recorded
repurchase within 90 days among historically active customers.

Models were evaluated using chronological feature and label windows,
with model selection and threshold selection performed on validation
data before held-out testing.

### Held-Out Evaluation

| Metric | Recency baseline | Selected gradient boosting |
|---|---:|---:|
| ROC-AUC | 0.6571 | 0.7648 |
| Average precision | 0.5431 | 0.6414 |
| F1 score | 0.5777 | 0.6628 |
| Top-20% targeting precision | 61.19% | 67.87% |
| Observed non-repurchasers captured | 339 | 376 |

At the same targeting budget of 554 customers, the selected model
captured 37 additional observed non-repurchasers compared with
the recency baseline.

The model measures historical non-repurchase risk, not permanent
customer churn or realized campaign impact.

## Product Recommendation

The recommendation engine uses sparse customer-product interactions,
item-based collaborative filtering, and popularity baselines.

Previously purchased products are excluded for novel product
recommendations. Evaluation uses chronological holdout periods.

| Metric | Popularity baseline | Item-based cosine |
|---|---:|---:|
| Precision@10 | 0.0412 | 0.0615 |
| Recall@10 | 0.0174 | 0.0332 |
| NDCG@10 | 0.0439 | 0.0709 |
| Hit rate@10 | 29.15% | 36.28% |
| Catalog coverage | 1.75% | 17.51% |

The selected item-based model achieved a 61.3% relative improvement
in NDCG@10 and a 91.4% relative improvement in recall@10.

Evaluation covered 2,158 eligible warm-start customers.
Cold-start customers were excluded from this warm-start comparison.

The latest historical scoring generated 34,710 ranked
recommendation records for 3,471 customers.

Offline ranking improvements do not establish conversion uplift.

## Sales Forecasting

The forecasting module evaluates seven-day forecasts using
rolling-origin validation and historical lag features.

| Method | Held-out WAPE |
|---|---:|
| Weekly seasonal naive | 34.90% |
| Validation-selected weekday average | 31.18% |

Relative error reduction: 10.67%.

The selected model was chosen using validation WAPE.
Held-out test results were not used for model selection.

The forecast target is historical gross recorded merchandise
purchase value, rather than net revenue or true unconstrained demand.

## Model Explainability and Monitoring

![Model Monitoring](docs/model-monitoring.png)

The monitoring module implements:

- Population Stability Index across 12 retention features.
- Prediction score distribution monitoring.
- Permutation feature importance.
- Historical validation-to-test performance comparison.
- Controlled distribution-shift detection.

The latest historical feature comparison identified 11 stable
features and one high-drift feature.

The monitoring workflow also identified a 14.17% relative decline
in average precision from validation to testing.

PSI thresholds are heuristic indicators, and permutation
importance is not evidence of causal relationships.

## Interactive Analytics Workspace

The FastAPI application provides seven dashboard sections:

1. Executive overview
2. Customer intelligence
3. Retention and targeting
4. Product recommendations
5. Sales forecasting
6. Model monitoring
7. Data quality and engineering performance

Features include interactive Plotly charts, customer ID search,
paginated data exploration, CSV export, and REST API documentation.

## Technology Stack

| Layer | Technologies |
|---|---|
| Data ingestion | Python, Pandas, OpenPyXL |
| Analytical storage | Parquet, PyArrow |
| Database analytics | DuckDB, SQL |
| Machine learning | Scikit-learn, NumPy, SciPy |
| API | FastAPI, Uvicorn |
| Visualization | Plotly, HTML, CSS, JavaScript |
| Testing | Pytest, pytest-cov, Ruff |
| Deployment | Docker, Docker Compose |
| Continuous integration | GitHub Actions |

## Local Setup

### 1. Clone the repository

```bash
git clone https://github.com/01Priyanshu/Enterprise-E-Commerce-Intelligence-Recommendation-Platform.git

cd Enterprise-E-Commerce-Intelligence-Recommendation-Platform
```

### 2. Create a Python 3.12 virtual environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

macOS or Linux:

```bash
source .venv/bin/activate
```

### 3. Install V2 dependencies

```bash
python -m pip install -r requirements-v2-dev.txt
```

### 4. Prepare the dataset

Download the Online Retail II workbook from UCI and place it at:

```text
data/raw/online_retail_II.xlsx
```

### 5. Execute the analytical pipeline

```bash
python -m retail_v2.pipeline --dry-run

python -m retail_v2.pipeline
```

The pipeline generates the processed transactions, analytical
warehouse, feature tables, models, and evaluation reports.

### 6. Launch the dashboard

```bash
python -m uvicorn retail_v2.api:app --host 127.0.0.1 --port 8001
```

Dashboard:

http://127.0.0.1:8001

API documentation:

http://127.0.0.1:8001/api/docs

## Docker Deployment

After generating the analytical artifacts on the host machine:

```bash
docker compose -f compose.v2.yaml up -d --build
```

The runtime server exposes the dashboard at
`http://127.0.0.1:8001`.

The container runs as a non-root user and mounts generated reports
and feature artifacts read-only.

Health and artifact readiness are exposed independently:

```text
/api/health
/api/readiness
```

Raw datasets and trained models are not bundled into the image.

To stop the application:

```bash
docker compose -f compose.v2.yaml down
```

## Testing

Run the test suite:

```bash
python -m pytest tests/ -q
```

Run linting:

```bash
ruff check retail_v2/ tests/
```

Run the Linux containerized test suite:

```bash
docker build --target test -t retail-intelligence:test .

docker run --rm retail-intelligence:test
```

The CI workflow validates dependencies, linting, automated tests,
the pipeline entry point, non-root execution, and runtime startup.

## Repository Structure

```text
retail_v2/
    ingestion.py
    warehouse.py
    analytics_benchmark.py
    quality_evaluation.py
    customer_intelligence.py
    retention.py
    recommendation.py
    forecasting.py
    model_monitoring.py
    pipeline.py
    api.py
    dashboard.html

tests/
docs/
    evaluation/
    executive-dashboard.png
    customer-intelligence.png
    retention-dashboard.png
    model-monitoring.png

data/
    raw/
    processed/
    features/

reports/
models/

Dockerfile
compose.v2.yaml
requirements-v2.txt
requirements-v2-dev.txt
requirements-v2-linux.lock
.github/workflows/ci.yml
```

The original V1 implementation is preserved in the `src/`
directory. The updated V2 platform is independently implemented
and evaluated in `retail_v2/`.

## Evaluation Evidence

The aggregate reports supporting the documented results are
available in [docs/evaluation](docs/evaluation).

Generated datasets, customer-level predictions, and model binaries
are excluded from version control.

## Limitations

- Evaluation uses historical retail records from 2009–2011.
- Local performance results depend on hardware and software configuration.
- Exact duplicate candidates are handled through explicit modeling policies,
  rather than automatically assumed to be incorrect records.
- Offline predictions do not establish causal business impact.
- Historical forecast and retention predictions cannot represent current demand.
- The application is a local, read-only analytical demonstration.
- Public deployment would require additional authentication, authorization,
  operational monitoring, and security review.

## Author

**Priyanshu Patra**

MS Data Science, Analytics & Engineering
Arizona State University

[GitHub](https://github.com/01Priyanshu) |
[LinkedIn](https://www.linkedin.com/in/priyanshu-patra-01gg/) |
[Portfolio](https://01priyanshu.github.io/Priyanshu-Patra/)
