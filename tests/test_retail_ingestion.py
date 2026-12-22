import numpy as np
import pandas as pd
import pytest

from retail_v2.ingestion import (
    build_profile,
    classify_transactions,
    load_workbook,
    standardize_transactions,
)


@pytest.fixture
def raw_transactions():
    return pd.DataFrame(
        {
            "Invoice": [
                "1001",
                "1002",
                "C1003",
                "1004",
            ],
            "StockCode": [
                "A",
                "B",
                "A",
                "C",
            ],
            "Description": [
                "Product A",
                "Product B",
                "Product A",
                "Product C",
            ],
            "Quantity": [2, 3, -1, 1],
            "InvoiceDate": [
                "2011-01-01",
                "2011-01-02",
                "2011-01-03",
                "2011-01-04",
            ],
            "Price": [10.0, 5.0, 10.0, 8.0],
            "Customer ID": [
                12345.0,
                12346.0,
                12345.0,
                None,
            ],
            "Country": ["UK"] * 4,
        }
    )


def prepare(raw):
    standardized = standardize_transactions(
        raw,
        "Test Sheet",
    )

    return classify_transactions(standardized)


def test_schema_normalization(raw_transactions):
    result = prepare(raw_transactions)

    assert "invoice_id" in result.columns
    assert "customer_id" in result.columns
    assert "unit_price" in result.columns
    assert result.loc[0, "customer_id"] == "12345"


def test_source_lineage(raw_transactions):
    result = prepare(raw_transactions)

    assert result.loc[0, "source_excel_row"] == 2

    assert (
        result.loc[0, "source_sheet"]
        == "Test Sheet"
    )


def test_transaction_classification(raw_transactions):
    result = prepare(raw_transactions)

    assert result.loc[0, "transaction_type"] == "purchase"
    assert result.loc[2, "transaction_type"] == "return"
    assert bool(result.loc[2, "is_cancellation"])


def test_missing_customer(raw_transactions):
    result = prepare(raw_transactions)

    assert bool(
        result.loc[3, "missing_customer"]
    )

    assert not bool(
        result.loc[
            3,
            "eligible_for_customer_modeling",
        ]
    )

    assert result.loc[3, "transaction_type"] == "purchase"


def test_duplicate_detection(raw_transactions):
    raw = pd.concat(
        [
            raw_transactions,
            raw_transactions.iloc[[0]],
        ],
        ignore_index=True,
    )

    result = prepare(raw)

    assert len(result) == 5
    assert result["is_duplicate"].sum() == 1


def test_invalid_price(raw_transactions):
    raw_transactions.loc[0, "Price"] = -10

    result = prepare(raw_transactions)

    assert bool(
        result.loc[0, "invalid_price"]
    )

    assert result.loc[0, "transaction_type"] == "other"


def test_nonfinite_quantity(raw_transactions):
    raw_transactions["Quantity"] = (
        raw_transactions["Quantity"].astype(float)
    )

    raw_transactions.loc[0, "Quantity"] = np.inf

    result = prepare(raw_transactions)

    assert bool(
        result.loc[0, "invalid_quantity"]
    )


def test_missing_required_column(raw_transactions):
    raw = raw_transactions.drop(
        columns=["Quantity"]
    )

    with pytest.raises(
        ValueError,
        match="Missing required columns",
    ):
        prepare(raw)


def test_business_metrics(raw_transactions):
    result = prepare(raw_transactions)

    report = build_profile(result)

    metrics = report["business_metrics"]

    assert report["total_rows"] == 4
    assert metrics["gross_sales"] == 43.0
    assert metrics["return_value"] == 10.0
    assert metrics["net_classified_sales"] == 33.0


def test_workbook_ingestion(
    raw_transactions,
    tmp_path,
):
    path = tmp_path / "retail.xlsx"

    with pd.ExcelWriter(
        path,
        engine="openpyxl",
    ) as writer:
        raw_transactions.to_excel(
            writer,
            sheet_name="Year 1",
            index=False,
        )

        raw_transactions.to_excel(
            writer,
            sheet_name="Year 2",
            index=False,
        )

    result = load_workbook(path)

    assert len(result) == 8
    assert result["source_sheet"].nunique() == 2
    assert result["is_duplicate"].sum() == 4


def test_missing_workbook(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_workbook(
            tmp_path / "missing.xlsx"
        )