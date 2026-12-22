import numpy as np
import pandas as pd
import pytest

from retail_v2.forecasting import (
    METHODS,
    build_daily_sales,
    build_features,
    calculate_metrics,
    forecast_week,
    rolling_backtest,
)


@pytest.fixture
def daily_series():
    dates = pd.date_range(
        "2010-01-01",
        periods=500,
        freq="D",
    )

    values = (
        1000.0
        + dates.day_of_week.to_numpy() * 100
    )

    return pd.Series(
        values,
        index=dates,
        name="daily_sales",
    )


def test_daily_sales_aggregation():
    data = pd.DataFrame(
        {
            "invoice_date": pd.to_datetime(
                [
                    "2011-01-01",
                    "2011-01-02",
                    "2011-01-02",
                    "2011-01-04",
                ]
            ),
            "product_id": [
                "12345",
                "12345",
                "12345",
                "12345",
            ],
            "transaction_type": [
                "purchase",
                "purchase",
                "return",
                "purchase",
            ],
            "is_duplicate": [
                False,
                False,
                False,
                False,
            ],
            "line_value": [
                10.0,
                20.0,
                -5.0,
                40.0,
            ],
        }
    )

    result = build_daily_sales(data)

    assert len(result) == 2

    assert (
        result.loc["2011-01-02"]
        == 20.0
    )

    assert (
        result.loc["2011-01-03"]
        == 0.0
    )


def test_lag_features(daily_series):
    target = pd.DatetimeIndex(
        [daily_series.index[400]]
    )

    result = build_features(
        daily_series,
        target,
    )

    assert (
        result.iloc[0]["lag_7"]
        == daily_series.iloc[393]
    )

    assert (
        result.iloc[0]["lag_364"]
        == daily_series.iloc[36]
    )


def test_forecast_horizon(daily_series):
    cutoff = daily_series.index[450]

    forecast = forecast_week(
        daily_series,
        cutoff,
    )

    assert len(forecast) == 7

    assert set(forecast.columns) == set(
        METHODS
    )

    assert (
        forecast.index.min()
        == cutoff
    )


def test_forecast_does_not_use_future_values(
    daily_series,
):
    cutoff = daily_series.index[450]

    modified = daily_series.copy()

    modified.loc[
        modified.index >= cutoff
    ] = 999999.0

    first = forecast_week(
        daily_series,
        cutoff,
    )

    second = forecast_week(
        modified,
        cutoff,
    )

    pd.testing.assert_frame_equal(
        first,
        second,
    )


def test_weekly_seasonal_baseline(
    daily_series,
):
    cutoff = daily_series.index[450]

    forecast = forecast_week(
        daily_series,
        cutoff,
    )

    actual = daily_series.reindex(
        forecast.index
    )

    np.testing.assert_allclose(
        forecast["weekly_naive"],
        actual,
    )


def test_perfect_forecast_metrics():
    result = calculate_metrics(
        [100, 200, 300],
        [100, 200, 300],
    )

    assert result["mae_gbp"] == 0
    assert result["rmse_gbp"] == 0
    assert result["wape_pct"] == 0


def test_forecast_error_calculation():
    result = calculate_metrics(
        [100, 200],
        [90, 180],
    )

    assert result["mae_gbp"] == 15

    assert (
        result["wape_pct"]
        == 10
    )

    assert (
        result["forecast_bias_pct"]
        == -10
    )


def test_zero_actual_sales():
    result = calculate_metrics(
        [0, 0],
        [10, 20],
    )

    assert result["wape_pct"] is None

    assert result["mae_gbp"] == 15


def test_invalid_metric_shapes():
    with pytest.raises(ValueError):
        calculate_metrics(
            [1, 2],
            [1],
        )


def test_insufficient_history(daily_series):
    with pytest.raises(ValueError):
        forecast_week(
            daily_series,
            daily_series.index[100],
        )


def test_rolling_backtest(daily_series):
    origins = pd.DatetimeIndex(
        [
            daily_series.index[450],
            daily_series.index[457],
        ]
    )

    results, predictions = rolling_backtest(
        daily_series,
        origins,
    )

    assert len(predictions) == 14

    assert len(results) == 5

    assert (
        results["weekly_naive"]["wape_pct"]
        == 0
    )


def test_overlapping_forecasts_rejected(
    daily_series,
):
    origins = pd.DatetimeIndex(
        [
            daily_series.index[450],
            daily_series.index[453],
        ]
    )

    with pytest.raises(ValueError):
        rolling_backtest(
            daily_series,
            origins,
        )