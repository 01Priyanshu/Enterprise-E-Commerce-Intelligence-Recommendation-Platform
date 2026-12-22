import pandas as pd
import pytest

from retail_v2.recommendation import evaluate_period


@pytest.mark.parametrize(
    "string_dtype",
    [
        "string",
        "string[pyarrow]",
    ],
)
def test_recommendation_parquet_compatibility(
    tmp_path,
    string_dtype,
):
    """Verify recommendation evaluation with Parquet string types."""

    transactions = pd.DataFrame(
        {
            "customer_id": [
                "A", "A", "B", "B",
                "C", "C", "A", "B",
            ],
            "product_id": [
                "P1", "P2", "P1", "P3",
                "P2", "P4", "P3", "P4",
            ],
            "invoice_date": pd.to_datetime(
                [
                    "2011-01-01",
                    "2011-01-02",
                    "2011-01-01",
                    "2011-01-02",
                    "2011-01-01",
                    "2011-01-02",
                    "2011-03-01",
                    "2011-03-02",
                ]
            ),
        }
    )

    transactions["customer_id"] = (
        transactions["customer_id"]
        .astype(string_dtype)
    )

    transactions["product_id"] = (
        transactions["product_id"]
        .astype(string_dtype)
    )

    source = tmp_path / "transactions.parquet"

    transactions.to_parquet(
        source,
        index=False,
    )

    restored = pd.read_parquet(source)

    result = evaluate_period(
        restored,
        cutoff="2011-02-01",
        end_date="2011-04-01",
        k=2,
    )

    assert result["training_rows"] == 6
    assert result["evaluated_customers"] == 2
    assert len(result["results"]) == 4

    for metrics in result["results"].values():
        assert 0 <= metrics["ndcg@2"] <= 1
        assert 0 <= metrics["recall@2"] <= 1