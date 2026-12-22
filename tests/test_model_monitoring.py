import numpy as np
import pandas as pd
import pytest

from retail_v2.model_monitoring import (
    calculate_psi,
    classify_drift,
    evaluate_feature_drift,
    prediction_distribution,
    simulate_distribution_shift,
)


def test_identical_distributions():
    reference = np.arange(
        1,
        1001,
    )

    result = calculate_psi(
        reference,
        reference,
    )

    assert result == pytest.approx(0.0)


def test_large_distribution_shift():
    reference = np.arange(
        1,
        1001,
    )

    current = reference * 5

    result = calculate_psi(
        reference,
        current,
    )

    assert result > 0.25


def test_constant_reference_stability():
    reference = np.ones(100)

    assert calculate_psi(
        reference,
        reference,
    ) == pytest.approx(0.0)


def test_constant_reference_drift():
    reference = np.ones(100)

    current = np.ones(100) * 2

    assert calculate_psi(
        reference,
        current,
    ) > 0.25


def test_empty_psi_input():
    with pytest.raises(ValueError):
        calculate_psi(
            [],
            [1, 2],
        )


def test_nonfinite_psi_input():
    with pytest.raises(ValueError):
        calculate_psi(
            [1, np.inf],
            [2, 3],
        )


@pytest.mark.parametrize(
    ("psi", "expected"),
    [
        (0.02, "stable"),
        (0.10, "moderate"),
        (0.20, "moderate"),
        (0.25, "high"),
        (0.90, "high"),
    ],
)
def test_drift_classification(
    psi,
    expected,
):
    assert classify_drift(psi) == expected


def test_feature_drift_report():
    reference = pd.DataFrame(
        {
            "feature_a": np.arange(100),
            "feature_b": np.arange(100),
        }
    )

    current = reference.copy()

    current["feature_b"] += 1000

    report = evaluate_feature_drift(
        reference,
        current,
        features=[
            "feature_a",
            "feature_b",
        ],
    )

    assert report["features_evaluated"] == 2

    assert (
        report["features"]["feature_a"]["status"]
        == "stable"
    )

    assert (
        report["features"]["feature_b"]["status"]
        == "high"
    )


def test_prediction_distribution():
    report = prediction_distribution(
        [0.1, 0.3, 0.7, 0.9],
        threshold=0.5,
    )

    assert report["customers"] == 4

    assert report["predicted_at_risk"] == 2

    assert (
        report["predicted_at_risk_pct"]
        == 50.0
    )


def test_invalid_prediction_scores():
    with pytest.raises(ValueError):
        prediction_distribution(
            [0.5, 1.5],
            threshold=0.5,
        )


def test_controlled_shift():
    reference = pd.DataFrame(
        {
            "monetary": np.arange(
                1,
                1001,
            )
        }
    )

    report = simulate_distribution_shift(
        reference
    )

    assert (
        report["reference_vs_reference_psi"]
        == 0.0
    )

    assert report["shifted_psi"] > 0.25

    assert report["status"] == "high"