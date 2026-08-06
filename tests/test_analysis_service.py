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
