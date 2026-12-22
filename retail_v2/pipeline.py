import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SOURCE = ROOT / "data" / "raw" / "online_retail_II.xlsx"

STAGES = (
    (
        "Data ingestion and profiling",
        ["retail_v2.ingestion"],
    ),
    (
        "DuckDB warehouse construction",
        ["retail_v2.warehouse"],
    ),
    (
        "Analytical performance benchmarking",
        ["retail_v2.analytics_benchmark", "--repeats", "10"],
    ),
    (
        "Controlled data quality evaluation",
        [
            "retail_v2.quality_evaluation",
            "--sample-size", "50000",
            "--defects-per-rule", "1000",
        ],
    ),
    (
        "Customer segmentation",
        ["retail_v2.customer_intelligence"],
    ),
    (
        "Customer retention modeling",
        ["retail_v2.retention"],
    ),
    (
        "Product recommendation evaluation",
        ["retail_v2.recommendation", "--k", "10"],
    ),
    (
        "Sales forecasting",
        ["retail_v2.forecasting"],
    ),
    (
        "Model explainability and drift monitoring",
        ["retail_v2.model_monitoring", "--repeats", "10"],
    ),
)


def run_pipeline(dry_run: bool = False) -> None:
    """Execute the historical retail analytics pipeline."""

    print("\nRETAIL INTELLIGENCE PIPELINE")
    print("=" * 65)

    if dry_run:
        for index, (name, arguments) in enumerate(STAGES, 1):
            print(f"{index}. {name}")
            print(f"   python -m {' '.join(arguments)}")

        print("\nDry run completed. No artifacts modified.")
        return

    if not SOURCE.is_file():
        raise FileNotFoundError(
            f"Source dataset not found: {SOURCE}\n"
            "Download UCI Online Retail II and place the workbook "
            "inside data/raw/online_retail_II.xlsx."
        )

    started = time.perf_counter()

    for index, (name, arguments) in enumerate(STAGES, 1):
        print(
            f"\n[{index}/{len(STAGES)}] {name}",
            flush=True,
        )

        stage_started = time.perf_counter()

        subprocess.run(
            [sys.executable, "-m", *arguments],
            cwd=ROOT,
            check=True,
        )

        elapsed = time.perf_counter() - stage_started

        print(
            f"Stage completed in {elapsed:.2f} seconds.",
            flush=True,
        )

    print("\nPIPELINE COMPLETED")
    print("=" * 65)
    print(f"Completed stages: {len(STAGES)}")
    print(f"Total runtime: {time.perf_counter() - started:.2f} seconds")
    print("Reports: reports/")
    print("Feature artifacts: data/features/")
    print("Analytical warehouse: data/processed/retail.duckdb")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the V2 retail analytics pipeline.",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Display pipeline stages without executing them.",
    )

    args = parser.parse_args()

    run_pipeline(dry_run=args.dry_run)


if __name__ == "__main__":
    main()