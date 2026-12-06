from __future__ import annotations

import os

import pandas as pd
import pytest

from src.analysis_service import DashboardAnalysisService
from src.dashboard_data import DashboardDataBundle


def _service_with_bundle(tmp_path) -> DashboardAnalysisService:
    workbook = tmp_path / "dashboard.xlsx"
    workbook.touch()
    index = pd.date_range("2025-01-01", periods=320, freq="D")
    powder = pd.DataFrame(
        {
            "PP粉料价格 · 山东 · 牌号45": range(7000, 7320),
            "PP粉料价格 · 山东 · 区域最低": range(6990, 7310),
            "PP粉料价格 · 华东 · 区域最低": range(7050, 7370),
        },
        index=index,
    )
    powder_meta = pd.DataFrame(
        [
            {
                "metric": column,
                "category": "粉料价格",
                "formula": f"formula for {column}",
                "note": "test",
            }
            for column in powder.columns
        ]
    )
    bundle = DashboardDataBundle(
        sources={
            "wind": pd.DataFrame({"PL01": range(6000, 6320), "PP01": range(7200, 7520)}, index=index),
            "wind_continue": pd.DataFrame(index=index),
            "manual": pd.DataFrame(index=index),
            "spot": pd.DataFrame(index=index),
            "basis": pd.DataFrame(index=index),
            "downstream": powder,
        },
        portfolios=pd.DataFrame(index=index),
        strategy_df=pd.DataFrame(),
        downstream_meta=powder_meta,
        basis_meta=pd.DataFrame(),
        basis_formula_df=pd.DataFrame(index=index),
    )
    service = DashboardAnalysisService(workbook_path=workbook)
    service._bundle = bundle
    service._workbook_mtime_ns = os.stat(workbook).st_mtime_ns
    return service


def test_metric_catalog_and_series_lookup(tmp_path):
    service = _service_with_bundle(tmp_path)

    catalog = service.list_metrics(search="粉料", limit=20)
    series = service.get_series("downstream:PP粉料价格 · 山东 · 区域最低", limit=5)

    assert catalog["matched"] == 3
    assert series["returned_observations"] == 5
    assert series["summary"]["latest_value"] == 7309.0


def test_analyze_and_compare_series(tmp_path):
    service = _service_with_bundle(tmp_path)

    analysis = service.analyze_series("wind:PL01", lookback_observations=250)
    comparison = service.compare_series(["wind:PL01", "wind:PP01"], lookback_observations=100)

    assert analysis["sample"]["observations"] == 250
    assert analysis["risk"]["Current"] == 6319.0
    assert comparison["change_correlation"]["wind:PL01"]["wind:PP01"] == pytest.approx(1.0)


def test_powder_query_normalizes_045_to_45(tmp_path):
    service = _service_with_bundle(tmp_path)

    result = service.get_pp_powder_prices(region="山东", grade="045", lookback_observations=3)

    assert result["grade"] == "45"
    assert len(result["metrics"]) == 1
    assert result["metrics"][0]["metric"].endswith("牌号45")
    assert len(result["observations"]) == 3


def test_report_tools_rank_and_anchor_observed_days(tmp_path):
    service = _service_with_bundle(tmp_path)
    assert service.list_report_charts()["sections"][0]["charts"][0]["chart_id"] == "position_monitor"
    wind = service._bundle.sources["wind"]
    wind["LPG01"] = wind["PL01"]
    wind.loc[pd.Timestamp("2025-01-06"), "LPG01"] = None
    ranked = service.get_daily_movers(5, "2025-01-08")
    group = next(g for g in ranked["groups"] if g["unit"] == "元/吨")
    assert group["latest_date"] == "2025-01-08"
    row = next(r for r in group["rows"] if r["指标"] == "PG 01月")
    assert row["起始日期"] == "2025-01-02" and row["5D变化"] == 6
    assert service.get_daily_movers(20, "2000-01-01")["groups"] == []
    with pytest.raises(ValueError, match="window"):
        service.get_daily_movers(2)
    curve = service.get_report_chart("pl_curve_snapshots", as_of_date="2025-07-01")
    assert curve["status"] == "ready"
    latest = next(x for x in curve["snapshots"] if x["period"] == "最新")
    assert latest["date"] == "2025-07-01"
    assert latest["values"]["01"] == wind.loc["2025-07-01", "PL01"]
    assert len(curve["snapshots"]) == 7
    assert service.get_report_chart("netback_spot")["status"] == "missing"


def test_yearly_quotes_respect_date_filter_even_with_one_history_row(tmp_path):
    service = _service_with_bundle(tmp_path)
    metric = "wind:PL01"
    result = service.get_series(metric, end_date="2025-01-12", limit=1, quote_years=[2024, 2025])
    yearly, empty = result["annual_quotes"]
    assert result["returned_observations"] == 1 and yearly["count"] == 12
    assert yearly["last_quote_date"] == yearly["dates"][-1] == "2025-01-12"
    assert yearly["last_value"] == result["metadata"]["latest_value"]
    assert empty["last_value"] is None and empty["dates"] == []
    with pytest.raises(ValueError, match="quote_years"):
        service.get_series(metric, quote_years=[])
    result = service.monthly_research("PL", as_of_date="2025-04-10", quote_years=[2025])
    assert result["curves"][-1]["period"] == "3 个月前"
    assert result["annual_quotes"][0]["last_quote_date"] == "2025-04-10"


def test_positive_basis_still_compares_in_price_differences(tmp_path):
    service = _service_with_bundle(tmp_path)
    wind = service._bundle.sources["wind"]
    service._bundle.sources["basis"]["basis_test"] = wind["PL01"] / 20
    result = service.compare_series(["basis:basis_test", "wind:PL01"])
    assert result["return_basis"] == {"basis:basis_test": "difference", "wind:PL01": "pct_change"}


def test_workbook_path_precedence(tmp_path, monkeypatch):
    from src.utils import default_workbook_path

    config = {"excel": {"workbook_path": "packaged.xlsx"}}
    monkeypatch.delenv("DASHBOARD_WORKBOOK_PATH", raising=False)
    assert default_workbook_path(config, tmp_path) == "packaged.xlsx"
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "workbook.local.yaml").write_text("workbook_path: local.xlsx", encoding="utf8")
    assert default_workbook_path(config, tmp_path) == "local.xlsx"
    monkeypatch.setenv("DASHBOARD_WORKBOOK_PATH", "environment.xlsx")
    assert default_workbook_path(config, tmp_path) == "environment.xlsx"
