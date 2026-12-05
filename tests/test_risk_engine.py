import pandas as pd
import pytest

from src.risk_engine import (
    build_risk_report,
    max_drawdown,
    percentile_of_value,
    summarize_risk_metrics,
    var_es_over_window,
    zscore_of_value,
)


def test_max_drawdown_negative():
    series = pd.Series([100, 110, 90, 95])
    assert max_drawdown(series) < 0


def test_spread_drawdown_uses_price_units_even_when_a_window_is_positive():
    report = build_risk_report(pd.Series([-10., 50., 40., 20.]), {"mdd_windows": [3]})
    assert report["max_drawdown"]["full"] == report["max_drawdown"][3] == -30.
    positive = build_risk_report(pd.Series([50., 40., 20.]), {"return_basis": "diff"})
    assert positive["return_basis"] == "diff" and positive["max_drawdown"]["full"] == -30.


def test_multi_period_var_uses_endpoint_return():
    price = pd.Series([100., 50., 100.])
    var, es, basis = var_es_over_window(price, 2, horizon=2)
    assert basis == "pct_change"
    assert var == es == pytest.approx(0.)
    assert build_risk_report(price, {"var_horizons": [2]})["var"]["2D_95"] == pytest.approx(var)


def test_summary_has_keys():
    series = pd.Series(range(1, 300))
    metrics = summarize_risk_metrics(series)
    assert "Current" in metrics
    assert "VaR_1D_95" in metrics


def test_build_risk_report_contains_percentiles_and_var():
    series = pd.Series(range(50, 400))
    report = build_risk_report(series, {"percentile_windows": [20], "var_horizons": [1], "var_confidence_levels": [0.95]})
    assert report["current_value"] == 399.0
    assert 20 in report["window_percentiles"]
    assert "1D_95" in report["var"]


def test_percentile_of_value_and_zscore_of_value():
    series = pd.Series([1, 2, 3, 4, 5])
    assert percentile_of_value(series, 4, 5) == 80.0
    assert round(zscore_of_value(series, 5, 5), 5) > 1.0


def test_var_es_over_window():
    series = pd.Series([100, 101, 102, 100, 99, 98, 97, 99, 100, 101], dtype=float)
    var_value, es_value, basis = var_es_over_window(series, lookback_window=5, horizon=1, confidence=0.95)
    assert basis == "pct_change"
    assert pd.notna(var_value)
    assert pd.notna(es_value)
