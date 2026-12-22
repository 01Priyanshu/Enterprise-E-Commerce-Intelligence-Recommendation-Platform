import numpy as np
import pandas as pd
import pytest

from retail_v2.customer_intelligence import (
    build_rfm,
    rule_based_segmentation,
    segment_customers,
    select_customer_transactions,
    summarize_customers,
)


@pytest.fixture
def transactions():
    return pd.DataFrame(
        {
            "customer_id": [
                "A", "A", "B",
                "B", "C", "D",
            ],
            "invoice_id": [
                "1", "2", "3",
                "4", "5", "6",
            ],
            "product_id": [
                "12345", "12346",
                "12345", "12347",
                "12348", "POST",
            ],
            "invoice_date": pd.to_datetime(
                [
                    "2011-01-01",
                    "2011-01-10",
                    "2011-01-05",
                    "2011-02-01",
                    "2011-01-06",
                    "2011-01-07",
                ]
            ),
            "quantity": [
                2, 3, 1, 4, 2, 1,
            ],
            "line_value": [
                20.0, 30.0, 10.0,
                40.0, 20.0, 5.0,
            ],
            "eligible_for_customer_modeling": [
                True, True, True,
                True, True, True,
            ],
            "is_duplicate": [
                False, False, False,
                False, True, False,
            ],
        }
    )


@pytest.fixture
def customer_features():
    return pd.DataFrame(
        {
            "customer_id": [
                f"C{i}" for i in range(12)
            ],
            "recency_days": [
                2, 3, 4, 5,
                30, 35, 40, 45,
                120, 130, 140, 150,
            ],
            "frequency": [
                20, 22, 18, 19,
                8, 9, 7, 6,
                1, 2, 1, 2,
            ],
            "monetary": [
                4000, 4500, 3800, 3900,
                900, 1000, 800, 700,
                50, 80, 70, 90,
            ],
        }
    )


def test_customer_policy(transactions):
    selected, report = (
        select_customer_transactions(
            transactions,
            "2011-02-01",
        )
    )

    assert len(selected) == 3

    assert (
        report["duplicate_candidates_excluded"]
        == 1
    )

    assert (
        report["nonstandard_product_codes_excluded"]
        == 1
    )


def test_temporal_cutoff(transactions):
    selected, _ = (
        select_customer_transactions(
            transactions,
            "2011-02-01",
        )
    )

    assert (
        selected["invoice_date"]
        < pd.Timestamp("2011-02-01")
    ).all()


def test_rfm_calculation(transactions):
    selected, _ = (
        select_customer_transactions(
            transactions,
            "2011-02-01",
        )
    )

    features = build_rfm(
        selected,
        "2011-02-01",
    )

    customer_a = features.loc[
        features["customer_id"].eq("A")
    ].iloc[0]

    assert customer_a["frequency"] == 2
    assert customer_a["monetary"] == 50.0
    assert customer_a["recency_days"] == 22


def test_empty_purchase_history(transactions):
    with pytest.raises(ValueError):
        build_rfm(
            transactions,
            "2010-01-01",
        )


def test_baseline_segmentation(customer_features):
    labels = rule_based_segmentation(
        customer_features
    )

    assert len(labels) == 12

    assert (
        labels[0] == "High engagement"
    )

    assert (
        labels[-1] == "Low engagement"
    )


def test_kmeans_segmentation(customer_features):
    result, evaluation = segment_customers(
        customer_features,
        max_clusters=4,
    )

    assert len(result) == 12

    assert (
        evaluation["selected_clusters"]
        in [2, 3, 4]
    )

    assert (
        -1 <= evaluation["kmeans_silhouette"] <= 1
    )

    assert (
        result["customer_segment"]
        .notna()
        .all()
    )


def test_segmentation_reproducibility(
    customer_features,
):
    first, _ = segment_customers(
        customer_features,
        seed=42,
    )

    second, _ = segment_customers(
        customer_features,
        seed=42,
    )

    np.testing.assert_array_equal(
        first["cluster_id"],
        second["cluster_id"],
    )


def test_business_summary(customer_features):
    segmented, _ = segment_customers(
        customer_features
    )

    summary = summarize_customers(
        segmented
    )

    assert summary["total_customers"] == 12

    assert (
        summary["repeat_customers"]
        == 10
    )

    assert (
        summary[
            "top_20_pct_purchase_value_share"
        ] <= 100
    )

    assert sum(
        item["customers"]
        for item in summary["segments"]
    ) == 12


def test_insufficient_customers(customer_features):
    with pytest.raises(ValueError):
        segment_customers(
            customer_features.head(2)
        )


def test_invalid_rfm_values(customer_features):
    customer_features.loc[0, "monetary"] = -1

    with pytest.raises(ValueError):
        segment_customers(
            customer_features
        )