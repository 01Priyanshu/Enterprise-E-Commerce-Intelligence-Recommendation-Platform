"""Retail product recommendations and temporal ranking evaluation."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize

from retail_v2.customer_intelligence import (
    select_customer_transactions,
)

METHODS = {
    "popularity": 1.0,
    "item_cosine": 0.0,
    "hybrid_20": 0.20,
    "hybrid_50": 0.50,
}


class RetailRecommender:
    """Sparse item-based collaborative filtering."""

    def __init__(self, k: int = 10):
        if k < 1:
            raise ValueError("k must be positive.")

        self.k = k

    def fit(
        self,
        transactions: pd.DataFrame,
    ):
        """Learn customer-product relationships from purchases."""

        interactions = transactions[
            ["customer_id", "product_id"]
        ].dropna().drop_duplicates()

        if interactions.empty:
            raise ValueError(
                "No customer-product interactions."
            )

        self.customers = sorted(
            interactions["customer_id"]
            .astype(str)
            .unique()
        )

        self.products = sorted(
            interactions["product_id"]
            .astype(str)
            .unique()
        )

        self.customer_index = {
            customer: index
            for index, customer in enumerate(
                self.customers
            )
        }

        self.product_index = {
            product: index
            for index, product in enumerate(
                self.products
            )
        }

        row_indices = (
            interactions["customer_id"]
            .astype(str)
            .map(self.customer_index)
            .to_numpy()
        )

        column_indices = (
            interactions["product_id"]
            .astype(str)
            .map(self.product_index)
            .to_numpy()
        )

        self.matrix = csr_matrix(
            (
                np.ones(
                    len(interactions),
                    dtype=np.float32,
                ),
                (
                    row_indices,
                    column_indices,
                ),
            ),
            shape=(
                len(self.customers),
                len(self.products),
            ),
        )

        self.popularity = np.asarray(
            self.matrix.sum(axis=0)
        ).ravel()

        # Normalize product vectors before cosine similarity.
        normalized = normalize(
            self.matrix,
            norm="l2",
            axis=0,
        )

        self.similarity = (
            normalized.T @ normalized
        ).tocsr()

        self.similarity.setdiag(0)
        self.similarity.eliminate_zeros()

        return self

    @staticmethod
    def scale_scores(
        scores: np.ndarray,
    ) -> np.ndarray:
        """Scale nonnegative ranking scores to zero through one."""

        maximum = float(scores.max())

        if maximum <= 0:
            return np.zeros_like(scores)

        return scores / maximum

    def customer_scores(
        self,
        customer_id: str,
    ):
        """Calculate personalized ranking scores."""

        index = self.customer_index.get(
            str(customer_id)
        )

        popularity = self.scale_scores(
            self.popularity
        )

        if index is None:
            return (
                popularity.copy(),
                popularity,
                np.array([], dtype=int),
            )

        history = self.matrix.getrow(
            index
        )

        seen = history.indices

        scores = (
            history @ self.similarity
        ).toarray().ravel()

        personalized = self.scale_scores(
            scores
        )

        return (
            personalized,
            popularity,
            seen,
        )

    def rank_products(
        self,
        personalized: np.ndarray,
        popularity: np.ndarray,
        seen: np.ndarray,
        method: str,
    ) -> list[str]:
        """Rank eligible unseen products deterministically."""

        if method not in METHODS:
            raise ValueError(
                f"Unknown recommendation method: {method}"
            )

        alpha = METHODS[method]

        scores = (
            (1 - alpha) * personalized
            + alpha * popularity
        )

        scores = scores.copy()

        # Cross-selling evaluation excludes past purchases.
        scores[seen] = -np.inf

        indices = np.arange(
            len(self.products)
        )

        # Popularity then product index resolve ties.
        ranked = np.lexsort(
            (
                indices,
                -popularity,
                -scores,
            )
        )

        selected = ranked[
            np.isfinite(scores[ranked])
        ][:self.k]

        return [
            self.products[index]
            for index in selected
        ]

    def recommend(
        self,
        customer_id: str,
        method: str = "item_cosine",
    ) -> list[str]:
        """Return personalized recommendations."""

        personalized, popularity, seen = (
            self.customer_scores(customer_id)
        )

        return self.rank_products(
            personalized,
            popularity,
            seen,
            method,
        )


def ranking_metrics(
    recommendations: list[str],
    relevant: set[str],
    k: int = 10,
) -> dict:
    """Calculate binary-relevance top-k ranking metrics."""

    if k < 1:
        raise ValueError("k must be positive.")

    if len(recommendations) != len(
        set(recommendations)
    ):
        raise ValueError(
            "Recommendations contain duplicate products."
        )

    if not relevant:
        return {
            "precision": 0.0,
            "recall": 0.0,
            "ndcg": 0.0,
            "hit_rate": 0.0,
        }

    ranked = recommendations[:k]

    hits = np.asarray(
        [
            int(product in relevant)
            for product in ranked
        ],
        dtype=float,
    )

    hit_count = float(hits.sum())

    discount = np.log2(
        np.arange(
            2,
            len(ranked) + 2,
        )
    )

    dcg = float(
        np.sum(hits / discount)
    )

    ideal_count = min(
        k,
        len(relevant),
    )

    ideal_dcg = float(
        np.sum(
            1 / np.log2(
                np.arange(
                    2,
                    ideal_count + 2,
                )
            )
        )
    )

    return {
        "precision": hit_count / k,
        "recall": hit_count / len(relevant),
        "ndcg": dcg / ideal_dcg,
        "hit_rate": float(hit_count > 0),
    }


def evaluate_period(
    transactions: pd.DataFrame,
    cutoff: str,
    end_date: str,
    k: int = 10,
) -> dict:
    """Train before cutoff and evaluate future novel purchases."""

    cutoff_date = pd.Timestamp(cutoff)

    end = pd.Timestamp(end_date)

    if end <= cutoff_date:
        raise ValueError(
            "Evaluation end must follow cutoff."
        )

    train = transactions.loc[
        transactions["invoice_date"] < cutoff_date
    ]

    future = transactions.loc[
        transactions["invoice_date"].ge(
            cutoff_date
        )
        & transactions["invoice_date"].lt(end)
    ]

    model = RetailRecommender(
        k=k
    ).fit(train)

    purchased_before = (
        train.groupby("customer_id")[
            "product_id"
        ]
        .agg(set)
        .to_dict()
    )

    future_products = (
        future.groupby("customer_id")[
            "product_id"
        ]
        .agg(set)
        .to_dict()
    )

    metric_values = {
        method: []
        for method in METHODS
    }

    coverage = {
        method: set()
        for method in METHODS
    }

    evaluated_customers = 0
    cold_start_customers = 0
    no_novel_product_customers = 0

    target_products = 0
    unknown_target_products = 0

    catalog = set(model.products)

    for customer, products in (
        future_products.items()
    ):
        if customer not in purchased_before:
            cold_start_customers += 1
            continue

        relevant = (
            set(products)
            - set(purchased_before[customer])
        )

        if not relevant:
            no_novel_product_customers += 1
            continue

        evaluated_customers += 1

        target_products += len(relevant)

        unknown_target_products += len(
            relevant - catalog
        )

        personalized, popularity, seen = (
            model.customer_scores(customer)
        )

        for method in METHODS:
            recommendations = model.rank_products(
                personalized,
                popularity,
                seen,
                method,
            )

            metrics = ranking_metrics(
                recommendations,
                relevant,
                k,
            )

            metric_values[method].append(
                metrics
            )

            coverage[method].update(
                recommendations
            )

    if not evaluated_customers:
        raise ValueError(
            "No eligible evaluation customers."
        )

    results = {}

    for method, values in (
        metric_values.items()
    ):
        metrics = pd.DataFrame(values)

        results[method] = {
            f"precision@{k}": round(
                float(metrics["precision"].mean()),
                6,
            ),
            f"recall@{k}": round(
                float(metrics["recall"].mean()),
                6,
            ),
            f"ndcg@{k}": round(
                float(metrics["ndcg"].mean()),
                6,
            ),
            f"hit_rate@{k}": round(
                float(metrics["hit_rate"].mean()),
                6,
            ),
            "catalog_coverage_pct": round(
                100 * len(coverage[method])
                / len(model.products),
                4,
            ),
        }

    return {
        "training_cutoff": cutoff,
        "evaluation_end_exclusive": end_date,
        "training_rows": len(train),
        "future_rows": len(future),
        "training_customers": len(
            model.customers
        ),
        "training_products": len(
            model.products
        ),
        "evaluated_customers": evaluated_customers,
        "cold_start_customers_excluded": (
            cold_start_customers
        ),
        "no_novel_product_customers_excluded": (
            no_novel_product_customers
        ),
        "target_customer_product_pairs": (
            target_products
        ),
        "unseen_catalog_target_pairs": (
            unknown_target_products
        ),
        "results": results,
    }


def generate_latest_recommendations(
    transactions: pd.DataFrame,
    method: str,
    cutoff: pd.Timestamp,
    k: int = 10,
) -> pd.DataFrame:
    """Generate historical recommendations for active customers."""

    history = transactions.loc[
        transactions["invoice_date"] < cutoff
    ]

    model = RetailRecommender(
        k=k
    ).fit(history)

    recent = history.loc[
        history["invoice_date"]
        >= cutoff - pd.Timedelta(days=180)
    ]

    active_customers = sorted(
        recent["customer_id"].unique()
    )

    descriptions = (
        history.dropna(subset=["description"])
        .sort_values("invoice_date")
        .drop_duplicates(
            "product_id",
            keep="last",
        )
        .set_index("product_id")[
            "description"
        ]
        .to_dict()
    )

    rows = []

    for customer in active_customers:
        products = model.recommend(
            customer,
            method=method,
        )

        for rank, product in enumerate(
            products,
            start=1,
        ):
            rows.append(
                {
                    "customer_id": customer,
                    "product_id": product,
                    "description": descriptions.get(
                        product,
                        "Unknown product",
                    ),
                    "rank": rank,
                    "method": method,
                    "as_of": cutoff,
                }
            )

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(
        description="Retail recommendation benchmark"
    )

    parser.add_argument(
        "--source",
        type=Path,
        default=Path(
            "data/processed/retail_transactions.parquet"
        ),
    )

    parser.add_argument(
        "--k",
        type=int,
        default=10,
    )

    args = parser.parse_args()

    data = pd.read_parquet(args.source)

    latest_cutoff = (
        data["invoice_date"]
        .max()
        .normalize()
        + pd.Timedelta(days=1)
    )

    transactions, policy = (
        select_customer_transactions(
            data,
            latest_cutoff,
        )
    )

    print("Running validation evaluation...")

    validation = evaluate_period(
        transactions,
        cutoff="2011-06-01",
        end_date="2011-09-01",
        k=args.k,
    )

    metric_name = f"ndcg@{args.k}"

    # Select ranking strategy using validation only.
    selected_method = max(
        validation["results"],
        key=lambda name: (
            validation["results"][name][
                metric_name
            ]
        ),
    )

    print(
        f"Selected strategy: {selected_method}"
    )

    print("Running held-out test evaluation...")

    test = evaluate_period(
        transactions,
        cutoff="2011-09-01",
        end_date="2011-12-01",
        k=args.k,
    )

    baseline = test["results"][
        "popularity"
    ][metric_name]

    selected = test["results"][
        selected_method
    ][metric_name]

    improvement = (
        100 * (selected - baseline) / baseline
        if baseline else None
    )

    print(
        "Generating historical customer recommendations..."
    )

    recommendations = (
        generate_latest_recommendations(
            transactions,
            selected_method,
            latest_cutoff,
            args.k,
        )
    )

    report = {
        "data_policy": policy,
        "top_k": args.k,
        "selected_method": selected_method,
        "selection_metric": metric_name,
        "validation": validation,
        "test": test,
        "test_ndcg_improvement_pct": (
            round(improvement, 4)
            if improvement is not None
            else None
        ),
        "latest_recommendations": {
            "as_of": latest_cutoff.isoformat(),
            "customers": int(
                recommendations[
                    "customer_id"
                ].nunique()
            ),
            "recommendation_rows": len(
                recommendations
            ),
        },
        "notes": [
            "Training uses purchases before each cutoff.",
            "Previously purchased products are excluded.",
            "Cold-start customers are reported separately.",
            "Future novel products unavailable in the training catalog remain in the relevance denominator.",
            "Model selection uses validation NDCG only.",
            "Offline ranking quality does not establish conversion uplift.",
        ],
    }

    Path("reports").mkdir(
        parents=True,
        exist_ok=True,
    )

    Path("data/features").mkdir(
        parents=True,
        exist_ok=True,
    )

    recommendations.to_parquet(
        "data/features/product_recommendations.parquet",
        index=False,
    )

    Path(
        "reports/recommendation_evaluation.json"
    ).write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\nRECOMMENDATION EVALUATION")
    print("=" * 60)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()