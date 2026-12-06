import pytest
import pandas as pd
import json
from pathlib import Path
import plotly.graph_objects as go

from src.chart_factory import ChartArtifact, _structure_metrics, build_curve_snapshot_chart, build_seasonal_chart, export_report_charts
from src.chart_factory import _snapshot_date_for_offset
from src.chart_factory import metric_raw_snapshots


def test_short_history_does_not_get_a_multiyear_percentile():
    data = pd.Series(range(310), index=pd.bdate_range("2020-01-01", periods=310))
    actual = metric_raw_snapshots({"sample": data})["sample"]
    assert actual["pct_1y"] == 100 and pd.isna(actual["pct_3y"]) and pd.isna(actual["pct_5y"])


def test_curve_offsets_use_calendar_months_and_skip_unavailable_history():
    dates = pd.to_datetime(["2024-02-29", "2024-03-28", "2024-03-31"])
    assert _snapshot_date_for_offset(dates, dates[-1], {"months": 1}) == dates[0]
    assert _snapshot_date_for_offset(dates, dates[-1], {"observations": 1}) == dates[1]
    assert _snapshot_date_for_offset(dates, dates[-1], {"observations": 3}) is None
    assert _snapshot_date_for_offset(dates, dates[-1], {"months": 3}) is None


def test_structure_metrics_are_objective_and_use_week_comparison():
    metrics = _structure_metrics(
        ["07", "08", "09", "10"],
        [100.0, 130.0, 150.0, 120.0],
        [90.0, 110.0, 140.0, 100.0],
    )

    assert metrics["near_slope"] == 30.0
    assert metrics["m_to_m2"] == 50.0
    assert metrics["curve_high"] == "09月 150.0"
    assert metrics["curve_low"] == "07月 100.0"
    assert metrics["week_mean_change"] == pytest.approx(15.0)
    assert metrics["near_slope_week_change"] == 10.0


def test_curve_anchor_uses_family_latest_date_not_other_columns():
    frame = pd.DataFrame(
        {
            "PL07": [6000.0, 6010.0, None],
            "PL08": [6020.0, 6030.0, None],
            "unrelated": [1.0, 2.0, 3.0],
        },
        index=pd.to_datetime(["2026-07-10", "2026-07-11", "2026-08-03"]),
    )

    artifact = build_curve_snapshot_chart(
        curve_family="PL",
        tenors=[f"{month:02d}" for month in range(1, 13)],
        tenor_mode="data_latest_month",
        tenor_count=2,
        snapshot_offsets=[{"label": "最新", "days": 0}],
        frame=frame,
    )

    assert artifact.meta["structure_anchor_date"] == "2026-07-11"
    assert artifact.meta["tenor_order"] == ["07", "08"]


def test_seasonal_hover_shows_the_full_actual_date_and_value():
    series = pd.Series(
        [100.0, 110.0, 120.0, 130.0],
        index=pd.to_datetime(["2025-07-30", "2025-07-31", "2026-07-30", "2026-07-31"]),
        name="FEI09",
    )

    artifact = build_seasonal_chart(series, title="FEI09季节性", years=2)
    current_trace = next(trace for trace in artifact.fig.data if trace.name == "2026")
    latest_trace = next(trace for trace in artifact.fig.data if trace.name == "最新点")

    assert "日期 %{customdata}" in current_trace.hovertemplate
    assert "2026-07-31" in list(current_trace.customdata)
    assert latest_trace.customdata == ("2026-07-31",)
    assert artifact.fig.layout.xaxis.hoverformat == "%m-%d"
    tags = {annotation.y: annotation.text for annotation in artifact.fig.layout.annotations if annotation.showarrow}
    assert "2026-07-31" in tags[130.0] and "130.00" in tags[130.0]
    assert len(tags) == 1
    assert {end["date"] for end in artifact.fig.layout.meta["season_ends"]} == {"2025-07-31", "2026-07-31"}


def test_interpolated_seasonal_points_are_distinguished_from_quotes():
    dates = pd.to_datetime(["2026-11-27", "2026-11-30"])
    chart = build_seasonal_chart(pd.Series([-90.0, -30.0], index=dates), title="基差")
    trace = next(t for t in chart.fig.data if t.name == "2026")
    between = trace.customdata.index("2026-11-29")
    assert trace.y[between] == pytest.approx(-50.0)
    assert "插值" in trace.text[between] and trace.text[between + 1] == "实际报价"


def test_export_separates_valid_missing_and_failed_charts(tmp_path, monkeypatch):
    monkeypatch.setattr("src.chart_factory.configure_static_export_browser", lambda: None)
    calls = []

    def write_image(fig, path, **kwargs):
        calls.append(Path(path).name)
        if "failed" in str(path):
            raise RuntimeError("renderer unavailable")
        Path(path).write_bytes(b"test image")

    monkeypatch.setattr(go.Figure, "write_image", write_image)
    valid = ChartArtifact("valid", "有效图", go.Figure(go.Scatter(y=[0.0, 1.0])), meta={"quality_warning": "缺失项已标注"})
    missing = build_seasonal_chart(pd.Series(dtype=float), "缺失图", chart_id="missing")
    failed = ChartArtifact("failed", "渲染失败图", go.Figure(go.Scatter(y=[1.0, 2.0])))

    result = export_report_charts("weekly", tmp_path, chart_results=[valid, missing, failed])

    assert calls == ["weekly_valid.png", "weekly_failed.png"]
    assert (result["requested_count"], result["exported_count"], result["skipped_count"], result["error_count"]) == (3, 1, 1, 1)
    assert not (tmp_path / "weekly_missing.png").exists()
    manifest = json.loads((tmp_path / "chart_manifest.json").read_text(encoding="utf-8"))
    assert [entry["status"] for entry in manifest] == ["ready", "missing", "export_error"]
    assert manifest[0]["quality_warning"] == "缺失项已标注"
    assert manifest[1]["output_path"] is None
    assert manifest[2]["output_path"] is None


def test_export_all_missing_charts_produces_no_pngs(tmp_path):
    missing = build_seasonal_chart(pd.Series(dtype=float), "缺失图", chart_id="missing")

    result = export_report_charts("weekly", tmp_path, chart_results=[missing])

    assert result["exported"] == []
    assert result["skipped_count"] == 1
    assert result["errors"] == []
    assert list(tmp_path.glob("*.png")) == []


def test_seasonal_report_filters_observations_and_dated_endpoints_together():
    dates = pd.date_range("2015-01-01", "2026-12-01", freq="MS")
    series = pd.Series(range(len(dates)), index=dates)
    fig = build_seasonal_chart(series, "test", years=None, start_date="2016-05-01",
                               end_date="2020-06-01", months=(4, 6))
    assert fig.meta["display_years"] == list(range(2016, 2021))
    assert fig.meta["window_start"] == "2016-05-01" and fig.meta["latest_date"] == "2020-06-01"
    assert all(tag["date"].endswith("06-01") for tag in fig.fig.layout.meta["season_ends"])
    assert list(fig.fig.layout.xaxis.range) == ["2001-04-01", "2001-06-30"]
    empty = build_seasonal_chart(series, "test", start_date="2030-01-01")
    assert empty.status == "missing"
