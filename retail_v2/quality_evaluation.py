"""Evaluate retail validation rules using injected defects."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from retail_v2.ingestion import classify_transactions

DEFECT_RULES = {
    "missing_customer": ("customer_id", pd.NA),
    "invalid_identifier": ("product_id", pd.NA),
    "invalid_price": ("unit_price", -1.0),
    "invalid_quantity": ("quantity", 0.0),
    "invalid_date": ("invoice_date", pd.NaT),
}


def evaluate_quality(
    data: pd.DataFrame,
    sample_size: int = 10000,
    defects_per_rule: int = 100,
    seed: int = 42,
) -> dict:
    """Evaluate field validation against known defect labels."""

    if sample_size < 1 or defects_per_rule < 1:
        raise ValueError(
            "Sample and defect counts must be positive."
        )

    flags = list(DEFECT_RULES)

    clean = data.loc[
        data["transaction_type"].eq("purchase")
        & ~data[flags].any(axis=1)
        & ~data["is_duplicate"]
    ]

    actual_size = min(
        sample_size,
        len(clean),
    )

    total_defects = (
        len(DEFECT_RULES) * defects_per_rule
    )

    if actual_size < total_defects:
        raise ValueError(
            "Not enough clean rows for defect injection."
        )

    sample = clean.sample(
        n=actual_size,
        random_state=seed,
    ).reset_index(drop=True).copy()

    rng = np.random.default_rng(seed)

    positions = rng.choice(
        actual_size,
        size=total_defects,
        replace=False,
    )

    expected = {}

    for index, (
        rule,
        (column, value),
    ) in enumerate(DEFECT_RULES.items()):
        start = index * defects_per_rule
        end = start + defects_per_rule

        indices = positions[start:end]

        sample.loc[indices, column] = value

        truth = np.zeros(
            actual_size,
            dtype=bool,
        )

        truth[indices] = True

        expected[rule] = truth

    evaluated = classify_transactions(sample)

    metrics = {}

    total_tp = 0
    total_fp = 0
    total_fn = 0

    for rule, truth in expected.items():
        predicted = evaluated[
            rule
        ].to_numpy(dtype=bool)

        tp = int(
            np.sum(truth & predicted)
        )

        fp = int(
            np.sum(~truth & predicted)
        )

        fn = int(
            np.sum(truth & ~predicted)
        )

        precision = (
            tp / (tp + fp)
            if tp + fp else 0.0
        )

        recall = (
            tp / (tp + fn)
            if tp + fn else 0.0
        )

        f1 = (
            2 * precision * recall
            / (precision + recall)
            if precision + recall else 0.0
        )

        total_tp += tp
        total_fp += fp
        total_fn += fn

        metrics[rule] = {
            "injected": defects_per_rule,
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1_score": round(f1, 4),
        }

    overall_precision = (
        total_tp / (total_tp + total_fp)
        if total_tp + total_fp else 0.0
    )

    overall_recall = (
        total_tp / (total_tp + total_fn)
        if total_tp + total_fn else 0.0
    )

    return {
        "sample_rows": actual_size,
        "defect_types": len(DEFECT_RULES),
        "injected_defects": total_defects,
        "detected_defects": total_tp,
        "false_positives": total_fp,
        "false_negatives": total_fn,
        "micro_precision": round(
            overall_precision,
            4,
        ),
        "micro_recall": round(
            overall_recall,
            4,
        ),
        "seed": seed,
        "rules": metrics,
        "methodology": (
            "Known field-level defects injected "
            "into an initially clean real-data sample."
        ),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Retail data quality evaluation"
    )

    parser.add_argument(
        "--sample-size",
        type=int,
        default=10000,
    )

    parser.add_argument(
        "--defects-per-rule",
        type=int,
        default=100,
    )

    parser.add_argument(
        "--source",
        type=Path,
        default=Path(
            "data/processed/retail_transactions.parquet"
        ),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "reports/quality_evaluation.json"
        ),
    )

    args = parser.parse_args()

    data = pd.read_parquet(args.source)

    result = evaluate_quality(
        data,
        sample_size=args.sample_size,
        defects_per_rule=args.defects_per_rule,
    )

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    args.output.write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )

    print("\nDATA QUALITY EVALUATION")
    print("=" * 60)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()