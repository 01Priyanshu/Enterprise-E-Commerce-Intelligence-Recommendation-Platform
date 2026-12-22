import duckdb
import pandas as pd
import pytest

from retail_v2.analytics_benchmark import (
    WORKLOADS,
    benchmark,
    duckdb_query,
    pandas_query,
    verify_results,
)
from retail_v2.ingestion import (
    classify_transactions,
    standardize_transactions,
)
from retail_v2.quality_evaluation import evaluate_quality
from retail_v2.warehouse import build_warehouse


@pytest.fixture
def transactions():
    raw = pd.DataFrame(
        {
            "Invoice": [
                str(1000 + i)
                for i in range(30)
            ],
            "StockCode": [
                f"PRODUCT{i % 5}"
                for i in range(30)
            ],
            "Description": ["Product"] * 30,
            "Quantity": [2] * 30,
            "InvoiceDate": pd.date_range(
                "2011-01-01",
                periods=30,
                freq="D",
            ),
            "Price": [10.0] * 30,
            "Customer ID": [
                str(100 + i % 10)
                for i in range(30)
            ],
            "Country": [
                "UK" if i % 2 else "France"
                for i in range(30)
            ],
        }
    )

    return classify_transactions(
        standardize_transactions(
            raw,
            "Test Sheet",
        )
    )


@pytest.fixture
def warehouse(tmp_path, transactions):
    parquet = tmp_path / "retail.parquet"
    database = tmp_path / "retail.duckdb"

    transactions.to_parquet(
        parquet,
        index=False,
    )

    build_warehouse(
        parquet,
        database,
    )

    return parquet, database


def test_warehouse_row_count(warehouse):
    _, database = warehouse

    with duckdb.connect(
        str(database),
        read_only=True,
    ) as connection:
        count = connection.execute(
            "SELECT COUNT(*) FROM transactions"
        ).fetchone()[0]

        assert count == 30


def test_purchase_view(warehouse):
    _, database = warehouse

    with duckdb.connect(
        str(database),
        read_only=True,
    ) as connection:
        count = connection.execute(
            "SELECT COUNT(*) FROM purchase_lines"
        ).fetchone()[0]

        assert count == 30


@pytest.mark.parametrize(
    "workload",
    list(WORKLOADS),
)
def test_engine_result_equivalence(
    warehouse,
    transactions,
    workload,
):
    _, database = warehouse

    with duckdb.connect(
        str(database),
        read_only=True,
    ) as connection:
        pandas_result = pandas_query(
            transactions,
            workload,
        )

        duckdb_result = duckdb_query(
            connection,
            workload,
        )

        verify_results(
            pandas_result,
            duckdb_result,
        )


def test_benchmark_execution(warehouse):
    parquet, database = warehouse

    result = benchmark(
        parquet,
        database,
        repeats=2,
    )

    assert result["dataset_rows"] == 30

    assert len(result["workloads"]) == 5

    assert all(
        item["results_verified"]
        for item in result[
            "workloads"
        ].values()
    )


def test_quality_evaluation(transactions):
    result = evaluate_quality(
        transactions,
        sample_size=30,
        defects_per_rule=2,
    )

    assert result["injected_defects"] == 10
    assert result["detected_defects"] == 10
    assert result["false_positives"] == 0
    assert result["micro_precision"] == 1.0
    assert result["micro_recall"] == 1.0


def test_insufficient_quality_sample(
    transactions,
):
    with pytest.raises(ValueError):
        evaluate_quality(
            transactions,
            sample_size=5,
            defects_per_rule=2,
        )


def test_missing_parquet(tmp_path):
    with pytest.raises(FileNotFoundError):
        build_warehouse(
            tmp_path / "missing.parquet",
            tmp_path / "retail.duckdb",
        )