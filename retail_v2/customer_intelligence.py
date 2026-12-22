"""Customer intelligence and RFM segmentation for retail data."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

RFM_COLUMNS = [
    "recency_days",
    "frequency",
    "monetary",
]


def select_customer_transactions(
    data: pd.DataFrame,
    as_of: str | pd.Timestamp,
) -> tuple[pd.DataFrame, dict]:
    """Apply an explicit customer modeling eligibility policy."""

    cutoff = pd.Timestamp(as_of)

    before_cutoff = (
        data["invoice_date"] < cutoff
    )

    eligible = (
        before_cutoff
        & data["eligible_for_customer_modeling"]
    )

    unique_candidates = (
        eligible
        & ~data["is_duplicate"]
    )

    # Conservative merchandise-code heuristic.
    merchandise = (
        data["product_id"]
        .astype("string")
        .str.fullmatch(
            r"\d{5}[A-Za-z]{0,2}",
            na=False,
        )
    )

    selected = data.loc[
        unique_candidates & merchandise
    ].copy()

    policy_report = {
        "as_of_exclusive": cutoff.isoformat(),
        "input_rows": len(data),
        "rows_before_cutoff": int(
            before_cutoff.sum()
        ),
        "eligible_purchase_rows": int(
            eligible.sum()
        ),
        "duplicate_candidates_excluded": int(
            (eligible & data["is_duplicate"]).sum()
        ),
        "nonstandard_product_codes_excluded": int(
            (
                unique_candidates
                & ~merchandise
            ).sum()
        ),
        "selected_rows": len(selected),
        "selected_customers": int(
            selected["customer_id"].nunique()
        ),
        "selected_products": int(
            selected["product_id"].nunique()
        ),
        "notes": [
            "Exact duplicate candidates excluded for modeling.",
            "Merchandise eligibility uses a conservative code heuristic.",
            "Only transactions strictly before the cutoff are included.",
            "Gross purchase value is not customer profit or net revenue.",
        ],
    }

    return selected, policy_report


def build_rfm(
    transactions: pd.DataFrame,
    as_of: str | pd.Timestamp,
) -> pd.DataFrame:
    """Create one RFM record per purchasing customer."""

    cutoff = pd.Timestamp(as_of)

    history = transactions.loc[
        transactions["invoice_date"] < cutoff
    ].copy()

    if history.empty:
        raise ValueError(
            "No purchase history before cutoff."
        )

    customers = (
        history.groupby("customer_id")
        .agg(
            first_purchase=("invoice_date", "min"),
            last_purchase=("invoice_date", "max"),
            frequency=("invoice_id", "nunique"),
            monetary=("line_value", "sum"),
            items_purchased=("quantity", "sum"),
            unique_products=("product_id", "nunique"),
        )
        .reset_index()
    )

    customers["recency_days"] = (
        cutoff.normalize()
        - customers[
            "last_purchase"
        ].dt.normalize()
    ).dt.days

    customers["tenure_days"] = (
        cutoff.normalize()
        - customers[
            "first_purchase"
        ].dt.normalize()
    ).dt.days

    customers["average_order_value"] = (
        customers["monetary"]
        / customers["frequency"]
    )

    customers["monetary"] = (
        customers["monetary"].round(2)
    )

    return customers


def rule_based_segmentation(
    customers: pd.DataFrame,
) -> np.ndarray:
    """Create a simple percentile-based RFM baseline."""

    recency_score = (
        -customers["recency_days"]
    ).rank(pct=True)

    frequency_score = (
        customers["frequency"].rank(
            pct=True
        )
    )

    monetary_score = (
        customers["monetary"].rank(
            pct=True
        )
    )

    combined = (
        recency_score
        + frequency_score
        + monetary_score
    ) / 3

    return np.select(
        [
            combined <= 1 / 3,
            combined <= 2 / 3,
        ],
        [
            "Low engagement",
            "Medium engagement",
        ],
        default="High engagement",
    )


def evaluate_silhouette(
    features: np.ndarray,
    labels,
) -> float | None:
    """Return silhouette score when multiple groups exist."""

    unique_labels = np.unique(labels)

    if not 2 <= len(unique_labels) < len(labels):
        return None

    return float(
        silhouette_score(
            features,
            labels,
        )
    )


def segment_customers(
    customers: pd.DataFrame,
    max_clusters: int = 6,
    sample_size: int = 2000,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict]:
    """Compare rule-based segmentation with K-Means."""

    if len(customers) < 4:
        raise ValueError(
            "At least four customers are required."
        )

    if max_clusters < 2 or sample_size < 3:
        raise ValueError(
            "Invalid clustering configuration."
        )

    result = customers.copy()

    values = result[
        RFM_COLUMNS
    ].to_numpy(dtype=float)

    if (
        not np.isfinite(values).all()
        or (values < 0).any()
    ):
        raise ValueError(
            "RFM inputs must be finite and nonnegative."
        )

    # Log transformation reduces extreme retail spending skew.
    transformed = np.log1p(values)

    scaled = StandardScaler().fit_transform(
        transformed
    )

    rng = np.random.default_rng(seed)

    sample_indices = rng.choice(
        len(result),
        size=min(sample_size, len(result)),
        replace=False,
    )

    sample_features = scaled[
        sample_indices
    ]

    baseline_labels = rule_based_segmentation(
        result
    )

    result["baseline_segment"] = (
        baseline_labels
    )

    baseline_score = evaluate_silhouette(
        sample_features,
        baseline_labels[sample_indices],
    )

    scores = {}
    best_score = -np.inf
    best_labels = None
    best_k = None

    distinct_points = len(
        np.unique(scaled, axis=0)
    )

    maximum = min(
        max_clusters,
        len(result) - 1,
        distinct_points,
    )

    for k in range(2, maximum + 1):
        model = KMeans(
            n_clusters=k,
            random_state=seed,
            n_init=10,
        )

        labels = model.fit_predict(scaled)

        score = evaluate_silhouette(
            sample_features,
            labels[sample_indices],
        )

        if score is None:
            continue

        scores[str(k)] = round(
            score,
            6,
        )

        if score > best_score:
            best_score = score
            best_labels = labels
            best_k = k

    if best_labels is None:
        raise ValueError(
            "No valid cluster configuration found."
        )

    result["cluster_id"] = best_labels

    # Rank clusters by median gross purchase value.
    cluster_order = (
        result.groupby("cluster_id")[
            "monetary"
        ]
        .median()
        .sort_values(ascending=False)
        .index
        .tolist()
    )

    names = {
        cluster: f"Value tier {rank + 1}"
        for rank, cluster in enumerate(
            cluster_order
        )
    }

    result["customer_segment"] = (
        result["cluster_id"].map(names)
    )

    evaluation = {
        "customers_evaluated": len(result),
        "silhouette_sample_size": len(
            sample_indices
        ),
        "baseline_silhouette": (
            round(baseline_score, 6)
            if baseline_score is not None
            else None
        ),
        "candidate_cluster_scores": scores,
        "selected_clusters": best_k,
        "kmeans_silhouette": round(
            best_score,
            6,
        ),
        "silhouette_difference": (
            round(
                best_score - baseline_score,
                6,
            )
            if baseline_score is not None
            else None
        ),
        "seed": seed,
        "methodology": (
            "Both models evaluated on identical "
            "sampled log-transformed standardized "
            "RFM features. K-Means configuration "
            "selected by silhouette score."
        ),
    }

    return result, evaluation


def summarize_customers(
    customers: pd.DataFrame,
) -> dict:
    """Calculate customer value and repeat-purchase KPIs."""

    if customers.empty:
        raise ValueError("Customer table is empty.")

    total_value = float(
        customers["monetary"].sum()
    )

    top_count = max(
        1,
        math.ceil(len(customers) * 0.20),
    )

    ranked = customers.sort_values(
        "monetary",
        ascending=False,
    )

    top_value = float(
        ranked.head(top_count)[
            "monetary"
        ].sum()
    )

    repeat_customers = int(
        customers["frequency"].ge(2).sum()
    )

    segments = []

    for segment, group in customers.groupby(
        "customer_segment",
        sort=True,
    ):
        segment_value = float(
            group["monetary"].sum()
        )

        segments.append(
            {
                "segment": str(segment),
                "customers": len(group),
                "customer_share_pct": round(
                    100 * len(group)
                    / len(customers),
                    2,
                ),
                "gross_purchase_value": round(
                    segment_value,
                    2,
                ),
                "purchase_value_share_pct": round(
                    100 * segment_value
                    / total_value,
                    2,
                ) if total_value else 0.0,
                "median_recency_days": float(
                    group["recency_days"].median()
                ),
                "median_order_frequency": float(
                    group["frequency"].median()
                ),
                "median_customer_spend": round(
                    float(
                        group["monetary"].median()
                    ),
                    2,
                ),
            }
        )

    return {
        "currency": "GBP",
        "total_customers": len(customers),
        "gross_purchase_value": round(
            total_value,
            2,
        ),
        "repeat_customers": repeat_customers,
        "repeat_customer_rate_pct": round(
            100 * repeat_customers
            / len(customers),
            2,
        ),
        "top_20_pct_customer_count": top_count,
        "top_20_pct_purchase_value": round(
            top_value,
            2,
        ),
        "top_20_pct_purchase_value_share": round(
            100 * top_value
            / total_value,
            2,
        ) if total_value else 0.0,
        "segments": segments,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Retail customer intelligence"
    )

    parser.add_argument(
        "--source",
        type=Path,
        default=Path(
            "data/processed/retail_transactions.parquet"
        ),
    )

    parser.add_argument(
        "--as-of",
        default="2011-12-10",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "data/features/customer_segments.parquet"
        ),
    )

    parser.add_argument(
        "--report",
        type=Path,
        default=Path(
            "reports/customer_intelligence.json"
        ),
    )

    args = parser.parse_args()

    data = pd.read_parquet(args.source)

    transactions, policy = (
        select_customer_transactions(
            data,
            args.as_of,
        )
    )

    customers = build_rfm(
        transactions,
        args.as_of,
    )

    segments, evaluation = segment_customers(
        customers
    )

    report = {
        "data_policy": policy,
        "segmentation_evaluation": evaluation,
        "business_intelligence": (
            summarize_customers(segments)
        ),
    }

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    args.report.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    segments.to_parquet(
        args.output,
        index=False,
    )

    args.report.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\nCUSTOMER INTELLIGENCE REPORT")
    print("=" * 60)
    print(json.dumps(report, indent=2))

    print(
        f"\nCustomer segments saved to: {args.output}"
    )

    print(
        f"Report saved to: {args.report}"
    )


if __name__ == "__main__":
    main()