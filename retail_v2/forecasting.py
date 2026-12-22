"""Retail sales forecasting with rolling-origin evaluation."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

METHODS = [
    "weekly_naive",
    "weekday_average",
    "annual_naive",
    "ridge_regression",
    "gradient_boosting",
]

LAGS = [7, 14, 21, 28, 364]

FORECAST_HORIZON = 7


def build_daily_sales(
    transactions: pd.DataFrame,
) -> pd.Series:
    """Aggregate recorded merchandise purchase value by day."""

    dates = transactions[
        "invoice_date"
    ].dropna()

    if dates.empty:
        raise ValueError(
            "No valid transaction dates."
        )

    # Exclude boundary days conservatively.
    start = (
        dates.min().normalize()
        + pd.Timedelta(days=1)
    )

    end = (
        dates.max().normalize()
        - pd.Timedelta(days=1)
    )

    if start > end:
        raise ValueError(
            "Insufficient transaction history."
        )

    merchandise = (
        transactions["product_id"]
        .astype("string")
        .str.fullmatch(
            r"\d{5}[A-Za-z]{0,2}",
            na=False,
        )
    )

    selected = transactions.loc[
        transactions["transaction_type"].eq(
            "purchase"
        )
        & ~transactions["is_duplicate"]
        & merchandise
    ].copy()

    selected["date"] = (
        selected["invoice_date"]
        .dt.normalize()
    )

    daily = (
        selected.groupby("date")[
            "line_value"
        ]
        .sum()
        .sort_index()
    )

    calendar = pd.date_range(
        start,
        end,
        freq="D",
    )

    daily = daily.reindex(
        calendar,
        fill_value=0.0,
    ).astype(float)

    daily.name = "daily_sales"

    return daily


def build_features(
    history: pd.Series,
    dates: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Construct calendar and historical lag features."""

    dates = pd.DatetimeIndex(dates)

    features = pd.DataFrame(
        index=dates
    )

    for lag in LAGS:
        historical_dates = (
            dates - pd.Timedelta(days=lag)
        )

        features[f"lag_{lag}"] = (
            history.reindex(
                historical_dates
            ).to_numpy()
        )

    features["weekday_average_4w"] = (
        features[
            [
                "lag_7",
                "lag_14",
                "lag_21",
                "lag_28",
            ]
        ].mean(axis=1)
    )

    weekday = dates.day_of_week.to_numpy()

    features["weekday_sin"] = (
        np.sin(
            2 * np.pi * weekday / 7
        )
    )

    features["weekday_cos"] = (
        np.cos(
            2 * np.pi * weekday / 7
        )
    )

    day_of_year = (
        dates.day_of_year.to_numpy()
    )

    features["annual_sin"] = (
        np.sin(
            2 * np.pi * day_of_year / 365.25
        )
    )

    features["annual_cos"] = (
        np.cos(
            2 * np.pi * day_of_year / 365.25
        )
    )

    return features


def create_forecasting_models(
    seed: int = 42,
) -> dict:
    """Create deterministic regression candidates."""

    return {
        "ridge_regression": make_pipeline(
            StandardScaler(),
            Ridge(alpha=10.0),
        ),
        "gradient_boosting": (
            HistGradientBoostingRegressor(
                learning_rate=0.05,
                max_iter=120,
                max_leaf_nodes=15,
                min_samples_leaf=15,
                l2_regularization=1.0,
                random_state=seed,
            )
        ),
    }


def forecast_week(
    series: pd.Series,
    cutoff: str | pd.Timestamp,
) -> pd.DataFrame:
    """Forecast seven days using information before cutoff."""

    cutoff = pd.Timestamp(cutoff)

    history = series.loc[
        series.index < cutoff
    ]

    if len(history) < 400:
        raise ValueError(
            "At least 400 historical days required."
        )

    future_dates = pd.date_range(
        cutoff,
        periods=FORECAST_HORIZON,
        freq="D",
    )

    training_features = build_features(
        history,
        history.index,
    ).dropna()

    training_target = history.loc[
        training_features.index
    ]

    future_features = build_features(
        history,
        future_dates,
    )

    if future_features.isna().any().any():
        raise ValueError(
            "Missing historical forecast features."
        )

    result = pd.DataFrame(
        index=future_dates
    )

    result["weekly_naive"] = (
        future_features["lag_7"]
    )

    result["weekday_average"] = (
        future_features["weekday_average_4w"]
    )

    result["annual_naive"] = (
        future_features["lag_364"]
    )

    for name, model in (
        create_forecasting_models().items()
    ):
        model.fit(
            training_features,
            training_target,
        )

        result[name] = np.maximum(
            model.predict(future_features),
            0.0,
        )

    result.index.name = "date"

    return result


def calculate_metrics(
    actual,
    predicted,
) -> dict:
    """Calculate forecast errors in interpretable business units."""

    actual = np.asarray(
        actual,
        dtype=float,
    )

    predicted = np.asarray(
        predicted,
        dtype=float,
    )

    if actual.shape != predicted.shape:
        raise ValueError(
            "Forecast and actual shapes differ."
        )

    if actual.size == 0:
        raise ValueError(
            "Cannot evaluate empty forecasts."
        )

    error = predicted - actual

    absolute_error = np.abs(error)

    denominator = float(
        np.abs(actual).sum()
    )

    return {
        "observations": int(actual.size),
        "mae_gbp": round(
            float(absolute_error.mean()),
            4,
        ),
        "rmse_gbp": round(
            float(
                np.sqrt(
                    np.mean(error**2)
                )
            ),
            4,
        ),
        "wape_pct": round(
            100 * float(
                absolute_error.sum()
            ) / denominator,
            4,
        ) if denominator else None,
        "forecast_bias_pct": round(
            100 * float(
                error.sum()
            ) / denominator,
            4,
        ) if denominator else None,
    }


def rolling_backtest(
    series: pd.Series,
    origins: pd.DatetimeIndex,
) -> tuple[dict, pd.DataFrame]:
    """Evaluate successive seven-day forecasts chronologically."""

    frames = []

    origins = pd.DatetimeIndex(
        origins
    ).sort_values()

    if len(origins) == 0:
        raise ValueError(
            "No forecast origins supplied."
        )

    for index in range(
        1,
        len(origins),
    ):
        if (
            origins[index]
            - origins[index - 1]
        ).days < FORECAST_HORIZON:
            raise ValueError(
                "Overlapping forecast windows."
            )

    for origin in origins:
        print(
            f"Forecast origin: {origin.date()}"
        )

        forecast = forecast_week(
            series,
            origin,
        )

        actual = series.reindex(
            forecast.index
        )

        if actual.isna().any():
            raise ValueError(
                "Forecast window is not fully observed."
            )

        forecast["actual"] = actual

        forecast["forecast_origin"] = origin

        frames.append(forecast)

    predictions = pd.concat(frames)

    results = {}

    for method in METHODS:
        results[method] = calculate_metrics(
            predictions["actual"],
            predictions[method],
        )

    return results, predictions.reset_index()


def run_forecasting(
    series: pd.Series,
):
    """Select a model on validation and evaluate future weeks."""

    validation_origins = pd.date_range(
        start="2011-06-06",
        periods=8,
        freq="7D",
    )

    test_origins = pd.date_range(
        start="2011-09-05",
        periods=12,
        freq="7D",
    )

    print("\nVALIDATION BACKTEST")

    validation_results, _ = rolling_backtest(
        series,
        validation_origins,
    )

    candidates = [
        method for method in METHODS
        if validation_results[method][
            "wape_pct"
        ] is not None
    ]

    if not candidates:
        raise ValueError(
            "Unable to select a forecasting method."
        )

    selected = min(
        candidates,
        key=lambda method: validation_results[
            method
        ]["wape_pct"],
    )

    print(
        f"\nValidation selected: {selected}"
    )

    print("\nHELD-OUT TEST BACKTEST")

    test_results, predictions = rolling_backtest(
        series,
        test_origins,
    )

    baseline_wape = test_results[
        "weekly_naive"
    ]["wape_pct"]

    selected_wape = test_results[
        selected
    ]["wape_pct"]

    error_reduction = (
        100 * (
            baseline_wape - selected_wape
        ) / baseline_wape
        if baseline_wape
        and selected_wape is not None
        else None
    )

    latest_origin = (
        series.index.max()
        + pd.Timedelta(days=1)
    )

    latest = forecast_week(
        series,
        latest_origin,
    )

    latest["selected_forecast"] = (
        latest[selected]
    )

    latest["method"] = selected

    report = {
        "target": (
            "Daily gross recorded merchandise "
            "purchase value in GBP"
        ),
        "history_days": len(series),
        "history_start": (
            series.index.min().isoformat()
        ),
        "history_end": (
            series.index.max().isoformat()
        ),
        "zero_recorded_sales_days": int(
            series.eq(0).sum()
        ),
        "forecast_horizon_days": (
            FORECAST_HORIZON
        ),
        "selected_model": selected,
        "selection_metric": (
            "Validation WAPE"
        ),
        "validation_origins": [
            value.isoformat()
            for value in validation_origins
        ],
        "test_origins": [
            value.isoformat()
            for value in test_origins
        ],
        "validation_results": validation_results,
        "test_results": test_results,
        "test_wape_reduction_vs_weekly_naive_pct": (
            round(error_reduction, 4)
            if error_reduction is not None
            else None
        ),
        "latest_historical_forecast": {
            "origin": latest_origin.isoformat(),
            "forecast_total_gbp": round(
                float(
                    latest[
                        "selected_forecast"
                    ].sum()
                ),
                2,
            ),
            "method": selected,
        },
        "notes": [
            "Seven-day forecasts use lag features available before each origin.",
            "Models are refitted using history before each forecast.",
            "Validation selects the model before test evaluation.",
            "Boundary dates excluded because they may be incomplete.",
            "Days without recorded purchases treated as zero recorded sales.",
            "Gross sales are not net revenue or unmet demand.",
        ],
    }

    return (
        report,
        predictions,
        latest.reset_index(),
    )


def main():
    parser = argparse.ArgumentParser(
        description="Retail sales forecasting"
    )

    parser.add_argument(
        "--source",
        type=Path,
        default=Path(
            "data/processed/retail_transactions.parquet"
        ),
    )

    args = parser.parse_args()

    transactions = pd.read_parquet(
        args.source
    )

    daily = build_daily_sales(
        transactions
    )

    report, predictions, latest = (
        run_forecasting(daily)
    )

    Path("reports").mkdir(
        parents=True,
        exist_ok=True,
    )

    Path("data/features").mkdir(
        parents=True,
        exist_ok=True,
    )

    daily.to_frame().reset_index(
        names="date"
    ).to_parquet(
        "data/features/daily_sales.parquet",
        index=False,
    )

    predictions.to_parquet(
        "data/features/forecast_backtest.parquet",
        index=False,
    )

    latest.to_parquet(
        "data/features/latest_sales_forecast.parquet",
        index=False,
    )

    Path(
        "reports/forecast_evaluation.json"
    ).write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\nSALES FORECASTING RESULTS")
    print("=" * 60)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()