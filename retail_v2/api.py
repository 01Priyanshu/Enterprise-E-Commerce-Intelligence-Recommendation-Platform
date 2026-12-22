import json
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, Response
from plotly.offline import get_plotlyjs

ROOT = Path(__file__).resolve().parents[1]

REPORTS = {
    "profile": "retail_data_profile.json",
    "analytics": "analytics_benchmark.json",
    "quality": "quality_evaluation.json",
    "customers": "customer_intelligence.json",
    "retention": "retention_evaluation.json",
    "recommendations": "recommendation_evaluation.json",
    "forecast": "forecast_evaluation.json",
    "monitoring": "model_monitoring.json",
}

TABLES = {
    "customers": (
        "customer_segments.parquet",
        ["monetary"],
        False,
    ),
    "retention": (
        "retention_risk_scores.parquet",
        ["risk_score"],
        False,
    ),
    "recommendations": (
        "product_recommendations.parquet",
        ["customer_id", "rank"],
        True,
    ),
    "daily-sales": (
        "daily_sales.parquet",
        ["date"],
        True,
    ),
    "forecast-backtest": (
        "forecast_backtest.parquet",
        ["date"],
        True,
    ),
    "latest-forecast": (
        "latest_sales_forecast.parquet",
        ["date"],
        True,
    ),
}


def create_app(root: Path = ROOT) -> FastAPI:
    """Create the read-only retail analytics application."""

    app = FastAPI(
        title="Retail Intelligence Platform",
        version="2.0.0",
        docs_url="/api/docs",
        redoc_url="/api/redoc",
        openapi_url="/api/openapi.json",
    )

    reports_directory = root / "reports"
    features_directory = root / "data" / "features"

    def require_file(path: Path) -> Path:
        if not path.is_file():
            raise HTTPException(
                status_code=503,
                detail=f"Required artifact unavailable: {path.name}",
            )
        return path

    @app.get("/", include_in_schema=False)
    def dashboard():
        return FileResponse(
            Path(__file__).with_name("dashboard.html")
        )

    @app.get("/assets/plotly.js", include_in_schema=False)
    def plotly_javascript():
        return Response(
            content=get_plotlyjs(),
            media_type="application/javascript",
            headers={
                "Cache-Control": "public, max-age=86400"
            },
        )

    @app.get("/api/health")
    def health():
        return {
            "status": "healthy",
            "service": "retail-intelligence",
            "version": "2.0.0",
        }

    @app.get("/api/readiness")
    def readiness():
        missing = [
            filename
            for filename in REPORTS.values()
            if not (reports_directory / filename).is_file()
        ]

        missing.extend(
            filename
            for filename, _, _ in TABLES.values()
            if not (features_directory / filename).is_file()
        )

        return {
            "ready": not missing,
            "missing_artifacts": missing,
            "historical_analysis": True,
        }

    @app.get("/api/catalog")
    def catalog():
        return {
            "reports": list(REPORTS),
            "tables": list(TABLES),
            "dataset": "UCI Online Retail II",
            "currency": "GBP",
            "analysis_type": "historical",
        }

    @app.get("/api/reports/{name}")
    def report(name: str):
        if name not in REPORTS:
            raise HTTPException(
                status_code=404,
                detail="Unknown report.",
            )

        path = require_file(
            reports_directory / REPORTS[name]
        )

        try:
            return json.loads(
                path.read_text(encoding="utf-8")
            )
        except (OSError, ValueError) as error:
            raise HTTPException(
                status_code=503,
                detail="Report could not be loaded.",
            ) from error

    @app.get("/api/tables/{name}")
    def table(
        name: str,
        offset: int = Query(default=0, ge=0),
        limit: int = Query(default=20, ge=1, le=1000),
        customer: str = Query(default="", max_length=40),
    ):
        if name not in TABLES:
            raise HTTPException(
                status_code=404,
                detail="Unknown table.",
            )

        filename, sort_columns, ascending = TABLES[name]

        path = require_file(
            features_directory / filename
        )

        try:
            data = pd.read_parquet(path)
        except (OSError, ValueError) as error:
            raise HTTPException(
                status_code=503,
                detail="Table could not be loaded.",
            ) from error

        if customer.strip():
            if "customer_id" not in data.columns:
                raise HTTPException(
                    status_code=400,
                    detail="Customer filter is unavailable.",
                )

            mask = (
                data["customer_id"]
                .astype("string")
                .str.contains(
                    customer.strip(),
                    regex=False,
                    case=False,
                    na=False,
                )
            )

            data = data.loc[mask]

        data = data.sort_values(
            sort_columns,
            ascending=ascending,
            kind="stable",
        )

        page = data.iloc[offset:offset + limit]

        records = json.loads(
            page.to_json(
                orient="records",
                date_format="iso",
                double_precision=10,
            )
        )

        return {
            "name": name,
            "total_rows": len(data),
            "offset": offset,
            "limit": limit,
            "returned_rows": len(page),
            "columns": data.columns.tolist(),
            "rows": records,
        }

    return app


app = create_app()