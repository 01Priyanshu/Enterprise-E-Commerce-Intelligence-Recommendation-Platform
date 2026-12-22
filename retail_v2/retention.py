"""Temporal customer retention prediction and evaluation."""

import argparse
import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from retail_v2.customer_intelligence import (
    build_rfm,
    select_customer_transactions,
)

FEATURE_COLUMNS = [
    "recency_days",
    "frequency",
    "monetary",
    "items_purchased",
    "unique_products",
    "tenure_days",
    "average_order_value",
    "orders_last_30_days",
    "orders_last_90_days",
    "spend_last_30_days",
    "spend_last_90_days",
    "active_purchase_months",
]

TRAIN_CUTOFFS = [
    "2010-07-01",
    "2010-10-01",
    "2011-01-01",
    "2011-03-01",
]

VALIDATION_CUTOFF = "2011-06-01"
TEST_CUTOFF = "2011-09-01"

HORIZON_DAYS = 90
ACTIVE_LOOKBACK_DAYS = 180


def snapshot_features(
    transactions: pd.DataFrame,
    cutoff: str | pd.Timestamp,
    active_days: int = ACTIVE_LOOKBACK_DAYS,
) -> pd.DataFrame:
    """Construct customer features using past data only."""

    cutoff = pd.Timestamp(cutoff)

    history = transactions.loc[
        transactions["invoice_date"] < cutoff
    ].copy()

    customers = build_rfm(
        history,
        cutoff,
    )

    customers = customers.loc[
        customers["recency_days"] <= active_days
    ].copy()

    for days in [30, 90]:
        start = cutoff - pd.Timedelta(
            days=days
        )

        recent = history.loc[
            history["invoice_date"] >= start
        ]

        aggregates = (
            recent.groupby("customer_id")
            .agg(
                order_count=("invoice_id", "nunique"),
                spending=("line_value", "sum"),
            )
            .rename(
                columns={
                    "order_count": (
                        f"orders_last_{days}_days"
                    ),
                    "spending": (
                        f"spend_last_{days}_days"
                    ),
                }
            )
            .reset_index()
        )

        customers = customers.merge(
            aggregates,
            on="customer_id",
            how="left",
        )

        columns = [
            f"orders_last_{days}_days",
            f"spend_last_{days}_days",
        ]

        customers[columns] = (
            customers[columns].fillna(0)
        )

    history["purchase_month"] = (
        history["invoice_date"]
        .dt.strftime("%Y-%m")
    )

    active_months = (
        history.groupby("customer_id")[
            "purchase_month"
        ]
        .nunique()
        .rename("active_purchase_months")
        .reset_index()
    )

    customers = customers.merge(
        active_months,
        on="customer_id",
        how="left",
    )

    customers["snapshot_date"] = cutoff

    return customers.sort_values(
        "customer_id"
    ).reset_index(drop=True)


def make_labeled_snapshot(
    transactions: pd.DataFrame,
    cutoff: str | pd.Timestamp,
    observed_until: str | pd.Timestamp,
    horizon_days: int = HORIZON_DAYS,
) -> pd.DataFrame:
    """Create labels using a fully observed future window."""

    cutoff = pd.Timestamp(cutoff)

    observed_until = pd.Timestamp(
        observed_until
    )

    end = cutoff + pd.Timedelta(
        days=horizon_days
    )

    if end > observed_until:
        raise ValueError(
            "The prediction horizon is not fully observed."
        )

    features = snapshot_features(
        transactions,
        cutoff,
    )

    future = transactions.loc[
        transactions["invoice_date"].ge(cutoff)
        & transactions["invoice_date"].lt(end)
    ]

    returning_customers = set(
        future["customer_id"]
    )

    features["churn"] = (
        ~features["customer_id"].isin(
            returning_customers
        )
    ).astype(int)

    features["label_window_end"] = end

    return features


def validate_temporal_splits(
    training_cutoffs,
    validation_cutoff,
    test_cutoff,
    horizon_days=HORIZON_DAYS,
):
    """Prevent earlier label windows from overlapping evaluation."""

    validation = pd.Timestamp(
        validation_cutoff
    )

    test = pd.Timestamp(test_cutoff)

    horizon = pd.Timedelta(
        days=horizon_days
    )

    for cutoff in training_cutoffs:
        if pd.Timestamp(cutoff) + horizon > validation:
            raise ValueError(
                "Training labels overlap validation."
            )

    if validation + horizon > test:
        raise ValueError(
            "Validation labels overlap testing."
        )


def create_models(
    seed: int = 42,
) -> dict:
    """Create reproducible model candidates."""

    return {
        "logistic_regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=2000,
                random_state=seed,
            ),
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=10,
            random_state=seed,
            n_jobs=4,
        ),
        "gradient_boosting": (
            HistGradientBoostingClassifier(
                learning_rate=0.05,
                max_iter=150,
                max_leaf_nodes=15,
                l2_regularization=1.0,
                random_state=seed,
            )
        ),
    }


def feature_matrix(
    frame: pd.DataFrame,
) -> np.ndarray:
    """Apply identical nonnegative log transformations."""

    values = frame[
        FEATURE_COLUMNS
    ].to_numpy(dtype=float)

    if (
        not np.isfinite(values).all()
        or (values < 0).any()
    ):
        raise ValueError(
            "Invalid retention model features."
        )

    return np.log1p(values)


def recency_baseline(
    frame: pd.DataFrame,
) -> np.ndarray:
    """Score customers by time since their last purchase."""

    return np.clip(
        frame["recency_days"]
        .to_numpy(dtype=float)
        / ACTIVE_LOOKBACK_DAYS,
        0,
        1,
    )


def select_threshold(
    labels,
    scores,
) -> float:
    """Select an F1-maximizing threshold on validation only."""

    precision, recall, thresholds = (
        precision_recall_curve(
            labels,
            scores,
        )
    )

    if len(thresholds) == 0:
        return 0.5

    p = precision[:-1]
    r = recall[:-1]

    scores_f1 = np.divide(
        2 * p * r,
        p + r,
        out=np.zeros_like(p),
        where=(p + r) > 0,
    )

    best = int(np.argmax(scores_f1))

    return float(thresholds[best])


def evaluate_predictions(
    labels,
    scores,
    threshold: float,
    targeting_fraction: float = 0.20,
) -> dict:
    """Calculate predictive and campaign-ranking metrics."""

    y = np.asarray(
        labels,
        dtype=int,
    )

    risk = np.asarray(
        scores,
        dtype=float,
    )

    if len(y) != len(risk) or len(y) == 0:
        raise ValueError(
            "Labels and predictions must align."
        )

    if len(np.unique(y)) != 2:
        raise ValueError(
            "Evaluation requires both classes."
        )

    if not 0 < targeting_fraction <= 1:
        raise ValueError(
            "Invalid targeting fraction."
        )

    predictions = (
        risk >= threshold
    ).astype(int)

    target_count = max(
        1,
        math.ceil(
            len(y) * targeting_fraction
        ),
    )

    ranked = np.argsort(
        -risk,
        kind="stable",
    )

    selected = ranked[:target_count]

    base_rate = float(y.mean())

    targeted_rate = float(
        y[selected].mean()
    )

    captured = int(
        y[selected].sum()
    )

    return {
        "customers": len(y),
        "non_repurchase_rate": round(
            base_rate,
            6,
        ),
        "threshold": round(
            threshold,
            6,
        ),
        "accuracy": round(
            accuracy_score(y, predictions),
            6,
        ),
        "precision": round(
            precision_score(
                y,
                predictions,
                zero_division=0,
            ),
            6,
        ),
        "recall": round(
            recall_score(
                y,
                predictions,
                zero_division=0,
            ),
            6,
        ),
        "f1_score": round(
            f1_score(
                y,
                predictions,
                zero_division=0,
            ),
            6,
        ),
        "roc_auc": round(
            roc_auc_score(y, risk),
            6,
        ),
        "average_precision": round(
            average_precision_score(y, risk),
            6,
        ),
        "top_20_pct_target_count": target_count,
        "top_20_pct_precision": round(
            targeted_rate,
            6,
        ),
        "top_20_pct_lift": round(
            targeted_rate / base_rate,
            6,
        ),
        "top_20_pct_captured_customers": captured,
        "top_20_pct_recall": round(
            captured / y.sum(),
            6,
        ),
    }


def train_and_evaluate(
    transactions: pd.DataFrame,
    observed_until: pd.Timestamp,
):
    """Select a model on validation and evaluate the held-out test."""

    validate_temporal_splits(
        TRAIN_CUTOFFS,
        VALIDATION_CUTOFF,
        TEST_CUTOFF,
    )

    training = pd.concat(
        [
            make_labeled_snapshot(
                transactions,
                cutoff,
                observed_until,
            )
            for cutoff in TRAIN_CUTOFFS
        ],
        ignore_index=True,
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

    x_train = feature_matrix(training)
    x_validation = feature_matrix(validation)
    x_test = feature_matrix(test)

    y_train = training["churn"]
    y_validation = validation["churn"]
    y_test = test["churn"]

    for labels in [
        y_train,
        y_validation,
        y_test,
    ]:
        if labels.nunique() != 2:
            raise ValueError(
                "Each split must contain both classes."
            )

    validation_results = {}
    test_results = {}
    thresholds = {}

    baseline_validation = recency_baseline(
        validation
    )

    baseline_test = recency_baseline(test)

    baseline_threshold = select_threshold(
        y_validation,
        baseline_validation,
    )

    validation_results["recency_baseline"] = (
        evaluate_predictions(
            y_validation,
            baseline_validation,
            baseline_threshold,
        )
    )

    test_results["recency_baseline"] = (
        evaluate_predictions(
            y_test,
            baseline_test,
            baseline_threshold,
        )
    )

    models = create_models()

    for name, model in models.items():
        print(f"Training: {name}")

        model.fit(
            x_train,
            y_train,
        )

        validation_scores = model.predict_proba(
            x_validation
        )[:, 1]

        threshold = select_threshold(
            y_validation,
            validation_scores,
        )

        thresholds[name] = threshold

        validation_results[name] = (
            evaluate_predictions(
                y_validation,
                validation_scores,
                threshold,
            )
        )

    # Selection occurs before learned models see test results.
    best_name = max(
        models,
        key=lambda name: (
            validation_results[name][
                "average_precision"
            ]
        ),
    )

    for name, model in models.items():
        test_scores = model.predict_proba(
            x_test
        )[:, 1]

        test_results[name] = evaluate_predictions(
            y_test,
            test_scores,
            thresholds[name],
        )

    best_model = models[best_name]

    predictions = test[
        [
            "customer_id",
            "snapshot_date",
            "recency_days",
            "monetary",
            "churn",
        ]
    ].copy()

    predictions["risk_score"] = (
        best_model.predict_proba(
            x_test
        )[:, 1]
    )

    predictions["predicted_churn"] = (
        predictions["risk_score"]
        >= thresholds[best_name]
    ).astype(int)

    predictions = predictions.sort_values(
        "risk_score",
        ascending=False,
    )

    baseline_ap = test_results[
        "recency_baseline"
    ]["average_precision"]

    model_ap = test_results[
        best_name
    ]["average_precision"]

    report = {
        "target_definition": (
            "No qualifying purchase during the next "
            "90 days among recently active customers."
        ),
        "training_cutoffs": TRAIN_CUTOFFS,
        "validation_cutoff": VALIDATION_CUTOFF,
        "test_cutoff": TEST_CUTOFF,
        "horizon_days": HORIZON_DAYS,
        "training_customer_snapshots": len(training),
        "unique_training_customers": int(
            training["customer_id"].nunique()
        ),
        "validation_customers": len(validation),
        "test_customers": len(test),
        "training_positive_rate": round(
            float(y_train.mean()),
            6,
        ),
        "features": FEATURE_COLUMNS,
        "selection_metric": (
            "Validation average precision"
        ),
        "selected_model": best_name,
        "validation_results": validation_results,
        "test_results": test_results,
        "test_average_precision_improvement_pct": (
            round(
                100 * (model_ap - baseline_ap)
                / baseline_ap,
                4,
            )
            if baseline_ap else None
        ),
        "notes": [
            "Training label windows end before validation.",
            "Validation label window ends before testing.",
            "Customers may recur across historical snapshots.",
            "Test results evaluate future-period performance.",
            "Non-repurchase is a churn proxy, not permanent churn.",
            "Targeting lift is predictive, not causal campaign impact.",
        ],
    }

    artifact = {
        "model": best_model,
        "model_name": best_name,
        "features": FEATURE_COLUMNS,
        "threshold": thresholds[best_name],
        "transform": "log1p",
    }

    return report, predictions, artifact


def main():
    parser = argparse.ArgumentParser(
        description="Retail retention prediction"
    )

    parser.add_argument(
        "--source",
        type=Path,
        default=Path(
            "data/processed/retail_transactions.parquet"
        ),
    )

    args = parser.parse_args()

    data = pd.read_parquet(args.source)

    latest_date = (
        data["invoice_date"].max()
    )

    # Treat the final observed calendar day as incomplete.
    observed_until = latest_date.normalize()

    model_cutoff = (
        latest_date.normalize()
        + pd.Timedelta(days=1)
    )

    transactions, policy = (
        select_customer_transactions(
            data,
            model_cutoff,
        )
    )

    report, predictions, artifact = (
        train_and_evaluate(
            transactions,
            observed_until,
        )
    )

    report["data_policy"] = policy

    latest_features = snapshot_features(
        transactions,
        model_cutoff,
    )

    latest_features["risk_score"] = (
        artifact["model"].predict_proba(
            feature_matrix(latest_features)
        )[:, 1]
    )

    latest_features["predicted_churn"] = (
        latest_features["risk_score"]
        >= artifact["threshold"]
    ).astype(int)

    latest_features = latest_features.sort_values(
        "risk_score",
        ascending=False,
    )

    report["latest_historical_snapshot"] = {
        "date": model_cutoff.isoformat(),
        "customers_scored": len(
            latest_features
        ),
        "predicted_at_risk": int(
            latest_features[
                "predicted_churn"
            ].sum()
        ),
        "labels_available": False,
    }

    for directory in [
        Path("reports"),
        Path("data/features"),
        Path("models/retail_v2"),
    ]:
        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

    Path(
        "reports/retention_evaluation.json"
    ).write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    predictions.to_parquet(
        "data/features/retention_test_predictions.parquet",
        index=False,
    )

    latest_features.to_parquet(
        "data/features/retention_risk_scores.parquet",
        index=False,
    )

    joblib.dump(
        artifact,
        "models/retail_v2/retention.joblib",
    )

    print("\nRETENTION MODEL EVALUATION")
    print("=" * 60)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()