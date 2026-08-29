import pandas as pd

from src.data_freshness import diagnose_metric_freshness, format_freshness_warning


def test_derived_metric_identifies_the_stale_input_and_missing_business_dates():
    index = pd.to_datetime(["2026-07-31", "2026-08-03", "2026-08-14"])
    merged = pd.DataFrame(
        {
            "PP09": [8000.0, 8050.0, 8100.0],
            "FEI09": [659.0, None, None],
            "USDCHY": [6.75, 6.74, 6.73],
        },
        index=index,
    )
    result = pd.Series([2000.0, None, None], index=index, name="FEI_PDH_09")
    strategy_df = pd.DataFrame(
        {
            "StrategyName": ["FEI_PDH_09"],
            "Formula": ["PP09 - FEI09 * USDCHY * 1.11 * 1.09 * 1.17"],
        }
    )
    frames = {
        "wind": merged[["PP09", "USDCHY"]],
        "manual": merged[["FEI09"]],
        "merged": merged,
        "portfolios": result.to_frame(),
    }

    diagnostic = diagnose_metric_freshness(
        "portfolios",
        "FEI_PDH_09",
        result,
        frames,
        strategy_df=strategy_df,
        reference_date=pd.Timestamp("2026-08-14"),
        tolerance_days=3,
    )

    assert diagnostic.status == "stale"
    assert diagnostic.latest_date == "2026-07-31"
    assert diagnostic.missing_inputs == ("FEI09",)
    assert diagnostic.missing_business_days == 10
    assert diagnostic.missing_date_range == "2026-08-03 至 2026-08-14"
    assert diagnostic.dependency_latest == {
        "PP09": "2026-08-14",
        "FEI09": "2026-07-31",
        "USDCHY": "2026-08-14",
    }
    assert "manual_data 未延长" in diagnostic.reason
    assert "缺失输入 FEI09" in format_freshness_warning(diagnostic)


def test_metric_within_tolerance_does_not_raise_a_warning():
    index = pd.to_datetime(["2026-08-13"])
    series = pd.Series([100.0], index=index, name="metric")
    frames = {"wind": series.to_frame()}

    diagnostic = diagnose_metric_freshness(
        "wind",
        "metric",
        series,
        frames,
        reference_date=pd.Timestamp("2026-08-14"),
        tolerance_days=3,
    )

    assert diagnostic.status == "normal"
    assert diagnostic.missing_inputs == ()
    assert format_freshness_warning(diagnostic) == ""
