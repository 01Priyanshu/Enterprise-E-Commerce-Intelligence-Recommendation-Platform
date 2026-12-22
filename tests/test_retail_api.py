import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from retail_v2.api import REPORTS, TABLES, create_app


@pytest.fixture
def client(tmp_path):
    reports = tmp_path / "reports"
    features = tmp_path / "data" / "features"

    reports.mkdir()
    features.mkdir(parents=True)

    (reports / "retail_data_profile.json").write_text(
        json.dumps({"total_rows": 3}),
        encoding="utf-8",
    )

    pd.DataFrame({
        "customer_id": ["100", "200", "300"],
        "monetary": [100.0, 500.0, 250.0],
        "customer_segment": ["B", "A", "A"],
    }).to_parquet(
        features / "customer_segments.parquet",
        index=False,
    )

    pd.DataFrame({
        "customer_id": ["100", "200", "300"],
        "risk_score": [0.3, 0.9, 0.6],
    }).to_parquet(
        features / "retention_risk_scores.parquet",
        index=False,
    )

    pd.DataFrame({
        "customer_id": ["200", "100", "100"],
        "product_id": ["A", "B", "C"],
        "rank": [1, 2, 1],
    }).to_parquet(
        features / "product_recommendations.parquet",
        index=False,
    )

    with TestClient(create_app(tmp_path)) as test_client:
        yield test_client


def test_health(client):
    response = client.get("/api/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_catalog(client):
    result = client.get("/api/catalog").json()

    assert set(result["reports"]) == set(REPORTS)
    assert set(result["tables"]) == set(TABLES)


def test_missing_artifacts_readiness(client):
    result = client.get("/api/readiness").json()

    assert result["ready"] is False
    assert "model_monitoring.json" in result["missing_artifacts"]


def test_complete_artifacts_readiness(tmp_path):
    reports = tmp_path / "reports"
    features = tmp_path / "data" / "features"

    reports.mkdir()
    features.mkdir(parents=True)

    for filename in REPORTS.values():
        (reports / filename).write_text(
            "{}",
            encoding="utf-8",
        )

    for filename, _, _ in TABLES.values():
        (features / filename).touch()

    with TestClient(create_app(tmp_path)) as client:
        result = client.get("/api/readiness").json()

    assert result["ready"] is True
    assert result["missing_artifacts"] == []


def test_report(client):
    response = client.get("/api/reports/profile")

    assert response.status_code == 200
    assert response.json()["total_rows"] == 3


def test_missing_report(client):
    response = client.get("/api/reports/forecast")

    assert response.status_code == 503


def test_unknown_report(client):
    response = client.get("/api/reports/unknown")

    assert response.status_code == 404


def test_customer_sorting(client):
    result = client.get("/api/tables/customers").json()

    assert result["total_rows"] == 3
    assert result["rows"][0]["customer_id"] == "200"


def test_customer_filter(client):
    result = client.get(
        "/api/tables/customers?customer=100"
    ).json()

    assert result["total_rows"] == 1
    assert result["rows"][0]["customer_id"] == "100"


def test_literal_customer_filter(client):
    result = client.get(
        "/api/tables/customers",
        params={"customer": ".*"},
    ).json()

    assert result["total_rows"] == 0


def test_pagination(client):
    result = client.get(
        "/api/tables/customers?offset=1&limit=1"
    ).json()

    assert result["returned_rows"] == 1
    assert result["total_rows"] == 3
    assert result["rows"][0]["customer_id"] == "300"


def test_retention_priority_order(client):
    result = client.get(
        "/api/tables/retention"
    ).json()

    assert result["rows"][0]["risk_score"] == 0.9


def test_recommendation_rank_order(client):
    result = client.get(
        "/api/tables/recommendations?customer=100"
    ).json()

    assert [row["rank"] for row in result["rows"]] == [1, 2]


@pytest.mark.parametrize(
    "query",
    [
        "limit=0",
        "limit=1001",
        "offset=-1",
    ],
)
def test_invalid_pagination(client, query):
    response = client.get(
        f"/api/tables/customers?{query}"
    )

    assert response.status_code == 422


def test_missing_table(client):
    response = client.get("/api/tables/latest-forecast")

    assert response.status_code == 503


def test_unknown_table(client):
    response = client.get("/api/tables/unknown")

    assert response.status_code == 404


def test_dashboard(client):
    response = client.get("/")

    assert response.status_code == 200
    assert "Retail Intelligence" in response.text


def test_api_documentation(client):
    response = client.get("/api/docs")

    assert response.status_code == 200