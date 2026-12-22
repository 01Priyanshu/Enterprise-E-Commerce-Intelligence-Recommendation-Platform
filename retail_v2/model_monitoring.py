"""Historical retention model explainability and drift monitoring."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from retail_v2.customer_intelligence import (
    select_customer_transactions,
)
from retail_v2.retention import (
    FEATURE_COLUMNS,
    TEST_CUTOFF,
    VALIDATION_CUTOFF,
    evaluate_predictions,
    feature_matrix,
    make_labeled_snapshot,
    snapshot_features,
)


def calculate_psi(
    reference,
    current,
    bins: int = 10,
) -> float:
    """Calculate Population Stability Index."""

    reference = np.asarray(
        reference,
        dtype=float,
    )

    current = np.asarray(
        current,
        dtype=float,
    )

    if (
        reference.size == 0
        or current.size == 0
    ):
        raise ValueError(
            "PSI requires nonempty samples."
        )

    if bins < 2:
        raise ValueError(
            "At least two bins are required."
        )

    if (
        not np.isfinite(reference).all()
        or not np.isfinite(current).all()
    ):
        raise ValueError(
            "PSI inputs must be finite."
        )

    if np.min(reference) == np.max(reference):
        value = float(reference[0])

        edges = np.array(
            [
                -np.inf,
                value,
                np.nextafter(
                    value,
                    np.inf,
                ),
                np.inf,
            ]
        )

    else:
        internal = np.unique(
            np.quantile(
                reference,
                np.linspace(
                    0,
                    1,
                    bins + 1,
                )[1:-1],
            )
        )

        edges = np.concatenate(
            [
                [-np.inf],
                internal,
                [np.inf],
            ]
        )

    reference_counts, _ = np.histogram(
        reference,
        bins=edges,
    )

    current_counts, _ = np.histogram(
        current,
        bins=edges,
    )

    # Additive smoothing prevents log(0).
    reference_distribution = (
        reference_counts.astype(float)
        + 0.5
    )

    current_distribution = (
        current_counts.astype(float)
        + 0.5
    )

    reference_distribution /= (
        reference_distribution.sum()
    )

    current_distribution /= (
        current_distribution.sum()
    )

    score = np.sum(
        (
            current_distribution
            - reference_distribution
        )
        * np.log(
            current_distribution
            / reference_distribution
        )
    )

    return float(score)


def classify_drift(
    psi: float,
) -> str:
    """Apply configurable heuristic PSI alert thresholds."""

    if not np.isfinite(psi) or psi < 0:
        raise ValueError(
            "PSI must be finite and nonnegative."
        )

    if psi >= 0.25:
        return "high"

    if psi >= 0.10:
        return "moderate"

    return "stable"


def evaluate_feature_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    features=None,
) -> dict:
    """Compare feature distributions across historical periods."""

    if features is None:
        features = FEATURE_COLUMNS

    results = {}

    counts = {
        "stable": 0,
        "moderate": 0,
        "high": 0,
    }

    for feature in features:
        psi = calculate_psi(
            reference[feature],
            current[feature],
        )

        status = classify_drift(psi)

        counts[status] += 1

        results[feature] = {
            "psi": round(psi, 6),
            "status": status,
            "reference_median": round(
                float(
                    reference[feature].median()
                ),
                4,
            ),
            "current_median": round(
                float(
                    current[feature].median()
                ),
                4,
            ),
            "reference_mean": round(
                float(
                    reference[feature].mean()
                ),
                4,
            ),
            "current_mean": round(
                float(
                    current[feature].mean()
                ),
                4,
            ),
        }

    ordered = dict(
        sorted(
            results.items(),
            key=lambda item: item[1]["psi"],
            reverse=True,
        )
    )

    return {
        "reference_customers": len(reference),
        "current_customers": len(current),
        "features_evaluated": len(features),
        "status_counts": counts,
        "features": ordered,
    }


def explain_model(
    model,
    evaluation: pd.DataFrame,
    repeats: int = 5,
) -> list[dict]:
    """Measure held-out feature importance by permutation."""

    if repeats < 1:
        raise ValueError(
            "Repeats must be positive."
        )

    features = feature_matrix(
        evaluation
    )

    labels = evaluation["churn"]

    if labels.nunique() != 2:
        raise ValueError(
            "Both target classes are required."
        )

    importance = permutation_importance(
        model,
        features,
        labels,
        scoring="average_precision",
        n_repeats=repeats,
        random_state=42,
        n_jobs=1,
    )

    order = np.argsort(
        -importance.importances_mean
    )

    return [
        {
            "feature": FEATURE_COLUMNS[index],
            "importance_mean": round(
                float(
                    importance.importances_mean[
                        index
                    ]
                ),
                6,
            ),
            "importance_std": round(
                float(
                    importance.importances_std[
                        index
                    ]
                ),
                6,
            ),
        }
        for index in order
    ]


def prediction_distribution(
    scores,
    threshold: float,
) -> dict:
    """Summarize model risk score behavior."""

    scores = np.asarray(
        scores,
        dtype=float,
    )

    if scores.size == 0:
        raise ValueError(
            "No prediction scores supplied."
        )

    if (
        not np.isfinite(scores).all()
        or (scores < 0).any()
        or (scores > 1).any()
    ):
        raise ValueError(
            "Prediction scores must be between zero and one."
        )

    return {
        "customers": len(scores),
        "mean_risk_score": round(
            float(scores.mean()),
            6,
        ),
        "median_risk_score": round(
            float(np.median(scores)),
            6,
        ),
        "p90_risk_score": round(
            float(np.quantile(scores, 0.90)),
            6,
        ),
        "predicted_at_risk": int(
            (scores >= threshold).sum()
        ),
        "predicted_at_risk_pct": round(
            100 * float(
                (scores >= threshold).mean()
            ),
            4,
        ),
    }


def simulate_distribution_shift(
    reference: pd.DataFrame,
) -> dict:
    """Validate monitoring on an artificial spending shift."""

    simulated = reference.copy()

    # Controlled stress test, not a real business change.
    simulated["monetary"] = (
        simulated["monetary"] * 3
    )

    baseline_psi = calculate_psi(
        reference["monetary"],
        reference["monetary"],
    )

    shifted_psi = calculate_psi(
        reference["monetary"],
        simulated["monetary"],
    )

    return {
        "feature": "monetary",
        "simulation": (
            "Multiply historical monetary values by three"
        ),
        "reference_vs_reference_psi": round(
            baseline_psi,
            6,
        ),
        "shifted_psi": round(
            shifted_psi,
            6,
        ),
        "status": classify_drift(
            shifted_psi
        ),
    }


def build_monitoring_report(
    artifact: dict,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    latest: pd.DataFrame,
    repeats: int = 5,
) -> dict:
    """Monitor the unchanged fitted model across time."""

    model = artifact["model"]

    threshold = artifact["threshold"]

    validation_scores = model.predict_proba(
        feature_matrix(validation)
    )[:, 1]

    test_scores = model.predict_proba(
        feature_matrix(test)
    )[:, 1]

    latest_scores = model.predict_proba(
        feature_matrix(latest)
    )[:, 1]

    validation_performance = (
        evaluate_predictions(
            validation["churn"],
            validation_scores,
            threshold,
        )
    )

    test_performance = evaluate_predictions(
        test["churn"],
        test_scores,
        threshold,
    )

    validation_ap = validation_performance[
        "average_precision"
    ]

    test_ap = test_performance[
        "average_precision"
    ]

    test_score_psi = calculate_psi(
        validation_scores,
        test_scores,
    )

    latest_score_psi = calculate_psi(
        validation_scores,
        latest_scores,
    )

    return {
        "model": artifact["model_name"],
        "reference_period": (
            VALIDATION_CUTOFF
        ),
        "test_period": TEST_CUTOFF,
        "decision_threshold": threshold,
        "feature_importance": explain_model(
            model,
            test,
            repeats=repeats,
        ),
        "validation_to_test_feature_drift": (
            evaluate_feature_drift(
                validation,
                test,
            )
        ),
        "validation_to_latest_feature_drift": (
            evaluate_feature_drift(
                validation,
                latest,
            )
        ),
        "risk_score_drift": {
            "validation_to_test": {
                "psi": round(
                    test_score_psi,
                    6,
                ),
                "status": classify_drift(
                    test_score_psi
                ),
            },
            "validation_to_latest": {
                "psi": round(
                    latest_score_psi,
                    6,
                ),
                "status": classify_drift(
                    latest_score_psi
                ),
            },
        },
        "prediction_distributions": {
            "validation": prediction_distribution(
                validation_scores,
                threshold,
            ),
            "test": prediction_distribution(
                test_scores,
                threshold,
            ),
            "latest": prediction_distribution(
                latest_scores,
                threshold,
            ),
        },
        "performance_monitoring": {
            "validation": validation_performance,
            "test": test_performance,
            "average_precision_change_pct": (
                round(
                    100 * (
                        test_ap - validation_ap
                    ) / validation_ap,
                    4,
                )
                if validation_ap
                else None
            ),
            "latest_labels_available": False,
        },
        "controlled_drift_simulation": (
            simulate_distribution_shift(
                validation
            )
        ),
        "notes": [
            "Model remains unchanged during monitoring.",
            "PSI thresholds are heuristic alerts, not statistical significance tests.",
            "Permutation importance measures predictive dependence, not causal effects.",
            "Correlated features can share importance.",
            "Average precision is sensitive to target prevalence.",
            "The latest historical snapshot has no observed future labels.",
            "Post-hoc test analysis is diagnostic and not used for model selection.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(
        description="Retail model monitoring"
    )

    parser.add_argument(
        "--source",
        type=Path,
        default=Path(
            "data/processed/retail_transactions.parquet"
        ),
    )

    parser.add_argument(
        "--model",
        type=Path,
        default=Path(
            "models/retail_v2/retention.joblib"
        ),
    )

    parser.add_argument(
        "--repeats",
        type=int,
        default=5,
    )

    args = parser.parse_args()

    # Load only the trusted, locally trained model artifact.
    artifact = joblib.load(args.model)

    data = pd.read_parquet(args.source)

    max_date = (
        data["invoice_date"].max()
    )

    observed_until = max_date.normalize()

    latest_cutoff = (
        observed_until
        + pd.Timedelta(days=1)
    )

    transactions, _ = (
        select_customer_transactions(
            data,
            latest_cutoff,
        )
    )

    validation = make_labeled_snapshot(
        transactions,
        VALIDATION_CUTOFF,
        observed_until,
    )

    test = make_labeled_snapshot(
        transactions,
        TEST_CUTOFF,
        observed_until,
    )

    latest = snapshot_features(
        transactions,
        latest_cutoff,
    )

    report = build_monitoring_report(
        artifact,
        validation,
        test,
        latest,
        repeats=args.repeats,
    )

    output = Path(
        "reports/model_monitoring.json"
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\nMODEL MONITORING REPORT")
    print("=" * 60)

    print(json.dumps(report, indent=2))

    print(f"\nReport saved to: {output}")


if __name__ == "__main__":
    main()