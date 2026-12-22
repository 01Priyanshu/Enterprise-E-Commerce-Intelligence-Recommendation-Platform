import numpy as np
import pandas as pd
import pytest

from retail_v2.retention import (
    FEATURE_COLUMNS,
    create_models,
    evaluate_predictions,
    feature_matrix,
    make_labeled_snapshot,
    recency_baseline,
    select_threshold,
    snapshot_features,
    validate_temporal_splits,
)


@pytest.fixture
def transactions():
    return pd.DataFrame(
        {
            "customer_id": [
                "A", "A",
                "B", "B",
                "C", "D",
            ],
            "invoice_id": [
                "1", "2", "3",
                "4", "5", "6",
            ],
            "invoice_date": pd.to_datetime(
                [
                    "2011-01-01",
                    "2011-02-15",
                    "2011-01-10",
                    "2011-05-15",
                    "2010-01-01",
                    "2011-03-01",
                ]
            ),
            "product_id": [
                "12345", "12346",
                "12345", "12347",
                "12348", "12345",
            ],
            "quantity": [
                1, 2, 1, 3, 1, 4,
            ],
            "line_value": [
                10.0, 20.0, 10.0,
                30.0, 5.0, 40.0,
            ],
        }
    )


def test_snapshot_excludes_future_customers(
    transactions,
):
    result = snapshot_features(
        transactions,
        "2011-02-01",
    )

    assert set(
        result["customer_id"]
    ) == {"A", "B"}


def test_future_purchases_not_in_features(
    transactions,
):
    result = snapshot_features(
        transactions,
        "2011-02-01",
    )

    customer_a = result.loc[
        result["customer_id"].eq("A")
    ].iloc[0]

    assert customer_a["frequency"] == 1
    assert customer_a["monetary"] == 10.0


def test_labels_use_future_window(transactions):
    result = make_labeled_snapshot(
        transactions,
        "2011-02-01",
        "2011-06-01",
    )

    labels = dict(
        zip(
            result["customer_id"],
            result["churn"],
        )
    )

    assert labels["A"] == 0
    assert labels["B"] == 1


def test_incomplete_horizon_rejected(
    transactions,
):
    with pytest.raises(
        ValueError,
        match="not fully observed",
    ):
        make_labeled_snapshot(
            transactions,
            "2011-02-01",
            "2011-03-01",
        )


def test_safe_temporal_splits():
    validate_temporal_splits(
        ["2010-10-01", "2011-01-01"],
        "2011-06-01",
        "2011-09-01",
    )


def test_overlapping_training_rejected():
    with pytest.raises(ValueError):
        validate_temporal_splits(
            ["2011-05-01"],
            "2011-06-01",
            "2011-09-01",
        )


def test_overlapping_validation_rejected():
    with pytest.raises(ValueError):
        validate_temporal_splits(
            ["2010-10-01"],
            "2011-06-01",
            "2011-07-01",
        )


def test_feature_matrix_shape(transactions):
    features = snapshot_features(
        transactions,
        "2011-02-01",
    )

    matrix = feature_matrix(features)

    assert matrix.shape == (
        2,
        len(FEATURE_COLUMNS),
    )

    assert np.isfinite(matrix).all()


def test_recency_baseline(transactions):
    features = snapshot_features(
        transactions,
        "2011-02-01",
    )

    scores = recency_baseline(features)

    assert len(scores) == 2
    assert ((scores >= 0) & (scores <= 1)).all()


def test_threshold_selection():
    labels = np.array(
        [0, 0, 1, 1]
    )

    scores = np.array(
        [0.1, 0.2, 0.8, 0.9]
    )

    threshold = select_threshold(
        labels,
        scores,
    )

    assert 0.2 < threshold <= 0.8


def test_perfect_prediction_metrics():
    labels = [0, 0, 1, 1]
    scores = [0.1, 0.2, 0.8, 0.9]

    result = evaluate_predictions(
        labels,
        scores,
        threshold=0.5,
    )

    assert result["roc_auc"] == 1.0
    assert result["f1_score"] == 1.0
    assert result["top_20_pct_lift"] == 2.0


def test_model_candidates():
    models = create_models()

    assert set(models) == {
        "logistic_regression",
        "random_forest",
        "gradient_boosting",
    }


def test_single_class_evaluation_rejected():
    with pytest.raises(ValueError):
        evaluate_predictions(
            [1, 1],
            [0.8, 0.9],
            threshold=0.5,
        )