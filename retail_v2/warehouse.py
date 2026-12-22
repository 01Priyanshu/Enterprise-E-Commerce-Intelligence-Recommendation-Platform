"""Persistent analytical warehouse for retail transactions."""

import argparse
import json
import time
from pathlib import Path

import duckdb


def build_warehouse(
    parquet_path: str | Path,
    database_path: str | Path,
) -> dict:
    source = Path(parquet_path)
    database = Path(database_path)

    if not source.is_file():
        raise FileNotFoundError(source)

    database.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    start = time.perf_counter()

    with duckdb.connect(str(database)) as connection:
        connection.execute("SET threads = 4")

        connection.execute("BEGIN TRANSACTION")

        try:
            connection.execute(
                """
                CREATE OR REPLACE TABLE transactions AS
                SELECT *
                FROM read_parquet(?)
                """,
                [str(source.resolve())],
            )

            connection.execute(
                """
                CREATE OR REPLACE VIEW purchase_lines AS
                SELECT *
                FROM transactions
                WHERE transaction_type = 'purchase'
                """
            )

            connection.execute(
                """
                CREATE OR REPLACE VIEW return_lines AS
                SELECT *
                FROM transactions
                WHERE transaction_type = 'return'
                """
            )

            connection.execute(
                """
                CREATE OR REPLACE VIEW customer_purchase_lines AS
                SELECT *
                FROM transactions
                WHERE eligible_for_customer_modeling
                """
            )

            counts = connection.execute(
                """
                SELECT
                    COUNT(*) AS total_rows,
                    COUNT(DISTINCT customer_id),
                    COUNT(DISTINCT product_id),
                    COUNT(DISTINCT invoice_id)
                FROM transactions
                """
            ).fetchone()

            connection.execute("COMMIT")

        except BaseException:
            connection.execute("ROLLBACK")
            raise

    elapsed = time.perf_counter() - start

    return {
        "database": str(database),
        "total_rows": int(counts[0]),
        "unique_customers": int(counts[1]),
        "unique_products": int(counts[2]),
        "unique_invoices": int(counts[3]),
        "build_seconds": round(elapsed, 4),
        "build_rows_per_second": round(
            counts[0] / max(elapsed, 1e-9),
            2,
        ),
        "database_size_mib": round(
            database.stat().st_size / 1024**2,
            3,
        ),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Build the retail analytical warehouse"
    )

    parser.add_argument(
        "--source",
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

    args = parser.parse_args()

    result = build_warehouse(
        args.source,
        args.database,
    )

    print("\nRETAIL ANALYTICAL WAREHOUSE")
    print("=" * 60)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()