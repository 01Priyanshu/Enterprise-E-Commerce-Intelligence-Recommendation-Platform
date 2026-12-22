"""Compare equivalent Pandas and DuckDB retail workloads."""

import argparse
import json
import statistics
import time
from pathlib import Path

import duckdb
import pandas as pd

WORKLOADS = {
    "sales_summary": """
        SELECT
            'all' AS key,
            COUNT(*) AS line_count,
            SUM(line_value) AS sales
        FROM transactions
        WHERE transaction_type = 'purchase'
    """,
    "country_sales": """
        SELECT
            country AS key,
            COUNT(*) AS line_count,
            SUM(line_value) AS sales
        FROM transactions
        WHERE transaction_type = 'purchase'
          AND country IS NOT NULL
        GROUP BY country
    """,
    "product_sales": """
        SELECT
            product_id AS key,
            COUNT(*) AS line_count,
            SUM(line_value) AS sales
        FROM transactions
        WHERE transaction_type = 'purchase'
        GROUP BY product_id
    """,
    "customer_sales": """
        SELECT
            customer_id AS key,
            COUNT(*) AS line_count,
            SUM(line_value) AS sales
        FROM transactions
        WHERE transaction_type = 'purchase'
          AND customer_id IS NOT NULL
        GROUP BY customer_id
    """,
    "monthly_sales": """
        SELECT
            strftime(invoice_date, '%Y-%m') AS key,
            COUNT(*) AS line_count,
            SUM(line_value) AS sales
        FROM transactions
        WHERE transaction_type = 'purchase'
        GROUP BY key
    """,
}


def normalize_result(
    result: pd.DataFrame,
) -> pd.DataFrame:
    """Standardize result ordering and identifier types."""

    data = result[
        ["key", "line_count", "sales"]
    ].copy()

    data["key"] = data["key"].astype(str)

    return data.sort_values(
        "key"
    ).reset_index(drop=True)


def pandas_query(
    data: pd.DataFrame,
    workload: str,
) -> pd.DataFrame:
    """Execute an equivalent Pandas analytical workload."""

    purchases = data.loc[
        data["transaction_type"].eq("purchase")
    ]

    if workload == "sales_summary":
        return pd.DataFrame(
            {
                "key": ["all"],
                "line_count": [len(purchases)],
                "sales": [
                    purchases["line_value"].sum()
                ],
            }
        )

    if workload == "monthly_sales":
        purchases = purchases.assign(
            month=purchases[
                "invoice_date"
            ].dt.strftime("%Y-%m")
        )

        column = "month"

    else:
        mapping = {
            "country_sales": "country",
            "product_sales": "product_id",
            "customer_sales": "customer_id",
        }

        if workload not in mapping:
            raise ValueError(
                f"Unknown workload: {workload}"
            )

        column = mapping[workload]

    return (
        purchases.groupby(
            column,
            dropna=True,
        )
        .agg(
            line_count=("line_value", "size"),
            sales=("line_value", "sum"),
        )
        .reset_index()
        .rename(columns={column: "key"})
    )


def duckdb_query(
    connection,
    workload: str,
) -> pd.DataFrame:
    """Execute the matching SQL workload."""

    return connection.execute(
        WORKLOADS[workload]
    ).fetchdf()


def verify_results(
    pandas_result: pd.DataFrame,
    duckdb_result: pd.DataFrame,
):
    """Assert equivalent results before comparing performance."""

    pd.testing.assert_frame_equal(
        normalize_result(pandas_result),
        normalize_result(duckdb_result),
        check_dtype=False,
        rtol=1e-8,
        atol=1e-6,
    )


def timed_call(function):
    start = time.perf_counter()

    result = function()

    elapsed_ms = (
        time.perf_counter() - start
    ) * 1000

    return result, elapsed_ms


def benchmark(
    parquet_path: Path,
    database_path: Path,
    repeats: int = 5,
) -> dict:
    """Benchmark warmed analytical workloads."""

    if repeats < 1:
        raise ValueError(
            "Repeats must be at least one."
        )

    start = time.perf_counter()

    data = pd.read_parquet(parquet_path)

    pandas_load_seconds = (
        time.perf_counter() - start
    )

    results = {}

    with duckdb.connect(
        str(database_path),
        read_only=True,
    ) as connection:
        connection.execute("SET threads = 4")

        warehouse_rows = connection.execute(
            "SELECT COUNT(*) FROM transactions"
        ).fetchone()[0]

        if warehouse_rows != len(data):
            raise ValueError(
                "Warehouse and Parquet row counts differ."
            )

        for name in WORKLOADS:
            print(f"\nBenchmarking: {name}")

            # Warm-up and result verification.
            p_result = pandas_query(
                data,
                name,
            )

            d_result = duckdb_query(
                connection,
                name,
            )

            verify_results(
                p_result,
                d_result,
            )

            pandas_times = []
            duckdb_times = []

            # Alternate execution order to reduce ordering bias.
            for index in range(repeats):
                if index % 2 == 0:
                    _, p_time = timed_call(
                        lambda name=name: pandas_query(
                            data,
                            name,
                        )
                    )

                    _, d_time = timed_call(
                        lambda name=name: duckdb_query(
                            connection,
                            name,
                        )
                    )

                else:
                    _, d_time = timed_call(
                        lambda name=name: duckdb_query(
                            connection,
                            name,
                        )
                    )

                    _, p_time = timed_call(
                        lambda name=name: pandas_query(
                            data,
                            name,
                        )
                    )

                pandas_times.append(p_time)
                duckdb_times.append(d_time)

            p_median = statistics.median(
                pandas_times
            )

            d_median = statistics.median(
                duckdb_times
            )

            speedup = p_median / max(
                d_median,
                1e-9,
            )

            reduction = (
                (p_median - d_median)
                / max(p_median, 1e-9)
                * 100
            )

            results[name] = {
                "results_verified": True,
                "returned_rows": len(d_result),
                "pandas_median_ms": round(
                    p_median,
                    3,
                ),
                "duckdb_median_ms": round(
                    d_median,
                    3,
                ),
                "speedup": round(speedup, 3),
                "latency_reduction_pct": round(
                    reduction,
                    2,
                ),
                "pandas_runs_ms": [
                    round(value, 3)
                    for value in pandas_times
                ],
                "duckdb_runs_ms": [
                    round(value, 3)
                    for value in duckdb_times
                ],
            }

            print(
                f"Pandas: {p_median:.3f} ms"
            )

            print(
                f"DuckDB: {d_median:.3f} ms"
            )

            print(
                f"Speedup: {speedup:.2f}x"
            )

            print("Result verification: PASSED")

    return {
        "dataset_rows": len(data),
        "repeats_per_workload": repeats,
        "duckdb_threads": 4,
        "pandas_load_seconds": round(
            pandas_load_seconds,
            4,
        ),
        "benchmark_method": (
            "Warmed local workload latency with "
            "result materialization. Loading and "
            "warehouse construction excluded."
        ),
        "workloads": results,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Retail analytical benchmark"
    )

    parser.add_argument(
        "--repeats",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--parquet",
        type=Path,
        default=Path(
            "data/processed/retail_transactions.parquet"
        ),
    )

    parser.add_argument(
        "--database",
        type=Path,
        default=Path(
            "data/processed/retail.duckdb"
        ),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "reports/analytics_benchmark.json"
        ),
    )

    args = parser.parse_args()

    result = benchmark(
        args.parquet,
        args.database,
        args.repeats,
    )

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    args.output.write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )

    print("\nBENCHMARK SUMMARY")
    print("=" * 60)
    print(json.dumps(result, indent=2))
    print(f"\nReport saved to: {args.output}")


if __name__ == "__main__":
    main()