import pandas as pd
import pytest

from retail_v2.recommendation import (
    METHODS,
    RetailRecommender,
    evaluate_period,
    ranking_metrics,
)


@pytest.fixture
def transactions():
    return pd.DataFrame(
        {
            "customer_id": [
                "A", "A",
                "B", "B", "B",
                "C", "C", "C",
                "A", "B", "D",
            ],
            "product_id": [
                "P1", "P2",
                "P1", "P2", "P3",
                "P2", "P3", "P4",
                "P3", "P4", "P1",
            ],
            "invoice_date": pd.to_datetime(
                [
                    "2011-01-01",
                    "2011-01-02",
                    "2011-01-01",
                    "2011-01-02",
                    "2011-01-03",
                    "2011-01-01",
                    "2011-01-02",
                    "2011-01-03",
                    "2011-03-01",
                    "2011-03-02",
                    "2011-03-03",
                ]
            ),
        }
    )


def test_sparse_matrix_construction(
    transactions,
):
    model = RetailRecommender().fit(
        transactions
    )

    assert model.matrix.shape == (4, 4)

    assert model.matrix.nnz == 11


def test_seen_products_excluded(
    transactions,
):
    model = RetailRecommender(
        k=3
    ).fit(transactions)

    seen = {"P1", "P2", "P3"}

    for method in METHODS:
        result = model.recommend(
            "A",
            method,
        )

        assert not set(result) & seen


def test_no_duplicate_recommendations(
    transactions,
):
    model = RetailRecommender().fit(
        transactions
    )

    result = model.recommend("A")

    assert len(result) == len(set(result))


def test_cold_start_fallback(
    transactions,
):
    model = RetailRecommender(
        k=2
    ).fit(transactions)

    result = model.recommend(
        "unknown_customer"
    )

    assert len(result) == 2

    assert set(result).issubset(
        model.products
    )


def test_perfect_ranking():
    result = ranking_metrics(
        ["P1", "P2"],
        {"P1", "P2"},
        k=2,
    )

    assert result["precision"] == 1.0
    assert result["recall"] == 1.0
    assert result["ndcg"] == 1.0
    assert result["hit_rate"] == 1.0


def test_partial_ranking():
    result = ranking_metrics(
        ["P1", "P3"],
        {"P1", "P2"},
        k=2,
    )

    assert result["precision"] == 0.5
    assert result["recall"] == 0.5

    assert 0 < result["ndcg"] < 1

    assert result["hit_rate"] == 1.0


def test_no_relevant_recommendations():
    result = ranking_metrics(
        ["P1", "P2"],
        {"P3"},
        k=2,
    )

    assert result["recall"] == 0.0
    assert result["ndcg"] == 0.0
    assert result["hit_rate"] == 0.0


def test_temporal_evaluation(
    transactions,
):
    result = evaluate_period(
        transactions,
        cutoff="2011-02-01",
        end_date="2011-04-01",
        k=2,
    )

    assert result["training_rows"] == 8
    assert result["future_rows"] == 3

    assert result["evaluated_customers"] == 2

    assert (
        result["cold_start_customers_excluded"]
        == 1
    )

    assert len(result["results"]) == 4


def test_empty_training_data(transactions):
    with pytest.raises(ValueError):
        RetailRecommender().fit(
            transactions.head(0)
        )


def test_invalid_k():
    with pytest.raises(ValueError):
        RetailRecommender(k=0)


def test_duplicate_ranking_rejected():
    with pytest.raises(ValueError):
        ranking_metrics(
            ["P1", "P1"],
            {"P1"},
        )


def test_unknown_method(transactions):
    model = RetailRecommender().fit(
        transactions
    )

    with pytest.raises(ValueError):
        model.recommend(
            "A",
            "invalid_method",
        )