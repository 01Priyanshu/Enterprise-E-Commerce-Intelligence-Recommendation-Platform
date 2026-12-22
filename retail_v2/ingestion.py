"""Ingest and standardize historical retail transaction data."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

COLUMN_ALIASES = {
    "invoice": "invoice_id",
    "invoiceno": "invoice_id",
    "stockcode": "product_id",
    "description": "description",
    "quantity": "quantity",
    "invoicedate": "invoice_date",
    "price": "unit_price",
    "unitprice": "unit_price",
    "customerid": "customer_id",
    "country": "country",
}

REQUIRED_COLUMNS = [
    "invoice_id",
    "product_id",
    "description",
    "quantity",
    "invoice_date",
    "unit_price",
    "customer_id",
    "country",
]


def normalize_column_name(name: str) -> str:
    """Map source column names to the canonical schema."""

    key = "".join(
        char for char in str(name).lower()
        if char.isalnum()
    )

    return COLUMN_ALIASES.get(key, key)


def normalize_identifier(series: pd.Series) -> pd.Series:
    """Preserve identifiers as strings without numeric suffixes."""

    result = series.astype("string").str.strip()

    result = result.str.replace(
        r"^(\d+)\.0$",
        r"\1",
        regex=True,
    )

    return result.replace("", pd.NA)


def normalize_numeric(series: pd.Series) -> pd.Series:
    """Convert numeric values and replace non-finite values."""

    result = pd.to_numeric(
        series,
        errors="coerce",
    ).astype("float64")

    return result.where(np.isfinite(result))


def standardize_transactions(
    frame: pd.DataFrame,
    source_sheet: str,
) -> pd.DataFrame:
    """Standardize data while retaining source row provenance."""

    data = frame.copy().reset_index(drop=True)

    data.columns = [
        normalize_column_name(column)
        for column in data.columns
    ]

    if data.columns.duplicated().any():
        raise ValueError("Duplicate normalized column names.")

    missing = set(REQUIRED_COLUMNS) - set(data.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    data = data[REQUIRED_COLUMNS].copy()

    for column in [
        "invoice_id",
        "product_id",
        "customer_id",
    ]:
        data[column] = normalize_identifier(data[column])

    for column in ["description", "country"]:
        data[column] = (
            data[column]
            .astype("string")
            .str.strip()
            .replace("", pd.NA)
        )

    data["invoice_date"] = pd.to_datetime(
        data["invoice_date"],
        errors="coerce",
    )

    data["quantity"] = normalize_numeric(
        data["quantity"]
    )

    data["unit_price"] = normalize_numeric(
        data["unit_price"]
    )

    data["source_sheet"] = source_sheet

    # Excel row 1 contains the column headers.
    data["source_excel_row"] = np.arange(
        2,
        len(data) + 2,
    )

    return data


def classify_transactions(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    """Flag quality issues and classify purchases and returns."""

    data = frame.copy()

    data["missing_customer"] = (
        data["customer_id"].isna()
    )

    data["missing_description"] = (
        data["description"].isna()
    )

    data["missing_country"] = (
        data["country"].isna()
    )

    data["invalid_date"] = (
        data["invoice_date"].isna()
    )

    data["invalid_identifier"] = (
        data["invoice_id"].isna()
        | data["product_id"].isna()
    )

    data["invalid_quantity"] = (
        data["quantity"].isna()
        | data["quantity"].eq(0)
    )

    data["invalid_price"] = (
        data["unit_price"].isna()
        | data["unit_price"].le(0)
    )

    data["is_cancellation"] = (
        data["invoice_id"]
        .str.upper()
        .str.startswith("C", na=False)
        .astype(bool)
    )

    # Repeated invoice lines are flagged, not deleted.
    data["is_duplicate"] = data.duplicated(
        subset=REQUIRED_COLUMNS,
        keep="first",
    )

    valid = ~(
        data["invalid_date"]
        | data["invalid_identifier"]
        | data["invalid_quantity"]
        | data["invalid_price"]
    )

    purchase = (
        valid
        & data["quantity"].gt(0)
        & ~data["is_cancellation"]
    )

    returned = (
        valid
        & data["quantity"].lt(0)
    )

    data["transaction_type"] = np.select(
        [purchase, returned],
        ["purchase", "return"],
        default="other",
    )

    data["line_value"] = (
        data["quantity"] * data["unit_price"]
    ).round(2)

    data["eligible_for_customer_modeling"] = (
        purchase
        & ~data["missing_customer"]
    )

    return data


def load_workbook(path: str | Path) -> pd.DataFrame:
    """Read every worksheet and preserve its provenance."""

    source = Path(path)

    if not source.exists():
        raise FileNotFoundError(source)

    frames = []

    with pd.ExcelFile(source) as workbook:
        for sheet in workbook.sheet_names:
            print(f"Reading worksheet: {sheet}")

            raw = pd.read_excel(workbook, sheet_name=sheet)

            standardized = standardize_transactions(
                raw,
                source_sheet=sheet,
            )

            frames.append(standardized)

    if not frames:
        raise ValueError("Workbook has no worksheets.")

    combined = pd.concat(
        frames,
        ignore_index=True,
    )

    return classify_transactions(combined)


def build_profile(
    data: pd.DataFrame,
) -> dict:
    """Calculate dataset, quality and business statistics."""

    purchases = data[
        data["transaction_type"].eq("purchase")
    ]

    returns = data[
        data["transaction_type"].eq("return")
    ]

    modeling = data[
        data["eligible_for_customer_modeling"]
    ]

    gross_sales = float(
        purchases["line_value"].sum()
    )

    return_value = abs(
        float(returns["line_value"].sum())
    )

    quality_columns = [
        "missing_customer",
        "missing_description",
        "missing_country",
        "invalid_date",
        "invalid_identifier",
        "invalid_quantity",
        "invalid_price",
        "is_duplicate",
        "is_cancellation",
    ]

    quality = {}

    for column in quality_columns:
        count = int(data[column].sum())

        quality[column] = {
            "count": count,
            "percentage": round(
                100 * count / len(data),
                4,
            ) if len(data) else 0.0,
        }

    dates = data["invoice_date"].dropna()

    return {
        "total_rows": len(data),
        "unique_customers": int(
            data["customer_id"].nunique()
        ),
        "unique_products": int(
            data["product_id"].nunique()
        ),
        "unique_invoices": int(
            data["invoice_id"].nunique()
        ),
        "unique_countries": int(
            data["country"].nunique()
        ),
        "date_range": {
            "start": (
                dates.min().isoformat()
                if not dates.empty else None
            ),
            "end": (
                dates.max().isoformat()
                if not dates.empty else None
            ),
        },
        "source_worksheets": {
            str(key): int(value)
            for key, value in (
                data["source_sheet"]
                .value_counts()
                .items()
            )
        },
        "data_quality": quality,
        "transactions": {
            "purchase_lines": len(purchases),
            "return_lines": len(returns),
            "other_lines": int(
                data["transaction_type"]
                .eq("other")
                .sum()
            ),
            "customer_modeling_lines": len(modeling),
        },
        "business_metrics": {
            "currency": "GBP",
            "gross_sales": round(gross_sales, 2),
            "return_value": round(return_value, 2),
            "net_classified_sales": round(
                gross_sales - return_value,
                2,
            ),
            "return_value_rate_pct": round(
                100 * return_value / gross_sales,
                4,
            ) if gross_sales else 0.0,
            "purchase_invoices": int(
                purchases["invoice_id"].nunique()
            ),
            "purchasing_customers": int(
                purchases["customer_id"].nunique()
            ),
        },
        "notes": [
            "Duplicate candidates are retained for audit.",
            "Quality flags can overlap.",
            "Missing customer IDs are excluded from customer modeling.",
            "Financial totals include classified purchase and return lines only.",
        ],
    }


def run_ingestion(
    source: Path,
    output: Path,
    report: Path,
) -> dict:
    """Run the ingestion pipeline and generate an audit report."""

    start = time.perf_counter()

    data = load_workbook(source)

    ingestion_seconds = time.perf_counter() - start

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    report.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    write_start = time.perf_counter()

    data.to_parquet(
        output,
        index=False,
        compression="snappy",
    )

    write_seconds = (
        time.perf_counter() - write_start
    )

    profile = build_profile(data)

    with source.open("rb") as file:
        source_hash = hashlib.file_digest(
            file,
            "sha256",
        ).hexdigest()

    profile["source"] = {
        "dataset": source.name,
        "sha256": source_hash,
        "source_size_mib": round(
            source.stat().st_size / 1024**2,
            3,
        ),
    }

    profile["performance"] = {
        "ingestion_seconds": round(
            ingestion_seconds,
            4,
        ),
        "ingestion_rows_per_second": round(
            len(data) / max(
                ingestion_seconds,
                1e-9,
            ),
            2,
        ),
        "parquet_write_seconds": round(
            write_seconds,
            4,
        ),
        "parquet_size_mib": round(
            output.stat().st_size / 1024**2,
            3,
        ),
        "dataframe_memory_mib": round(
            data.memory_usage(deep=True).sum()
            / 1024**2,
            3,
        ),
    }

    report.write_text(
        json.dumps(
            profile,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    return profile


def main():
    parser = argparse.ArgumentParser(
        description="Retail V2 ingestion pipeline"
    )

    parser.add_argument(
        "--source",
        type=Path,
        default=Path(
            "data/raw/online_retail_II.xlsx"
        ),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "data/processed/retail_transactions.parquet"
        ),
    )

    parser.add_argument(
        "--report",
        type=Path,
        default=Path(
            "reports/retail_data_profile.json"
        ),
    )

    args = parser.parse_args()

    profile = run_ingestion(
        args.source,
        args.output,
        args.report,
    )

    print("\nRETAIL INGESTION REPORT")
    print("=" * 60)
    print(json.dumps(profile, indent=2))
    print(f"\nParquet saved to: {args.output}")
    print(f"Report saved to: {args.report}")


if __name__ == "__main__":
    main()