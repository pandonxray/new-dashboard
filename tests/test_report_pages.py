import pandas as pd
from PIL import Image
import plotly.graph_objects as go

from src.chart_factory import ChartArtifact, build_seasonal_chart
from src import report_pages


def test_report_chart_preserves_calculation_coverage_and_original_quote_notes():
    frame = pd.DataFrame({"综合利润": [100.0, 120.0]}, index=pd.to_datetime(["2026-09-28", "2026-09-30"]))
    frame.attrs["metric_metadata"] = {
        "综合利润": {"formula": "原始计算式", "source_notes": "2026-08-31前为自提价", "input_fields": "纯苯：市场价：山东（日）", "quality_warning": "缺少环氧氯丙烷，原权重覆盖99.1%"}
    }

    artifact = report_pages._chart_from_spec("test", {"type": "seasonal", "source": "downstream", "title": "综合利润", "candidates": ["综合利润"]}, {"downstream": frame}, [], "PPT 16:9")

    assert artifact.meta["formula"] == "原始计算式"
    assert artifact.meta["source_notes"] == "2026-08-31前为自提价"
    assert "环氧氯丙烷" in artifact.meta["quality_warning"]
    assert any("原权重覆盖" in annotation.text for annotation in artifact.fig.layout.annotations)


def test_missing_only_export_never_shows_success(monkeypatch):
    successes, warnings = [], []
    monkeypatch.setattr(report_pages.st, "success", successes.append)
    monkeypatch.setattr(report_pages.st, "warning", warnings.append)

    report_pages._show_export_result({"exported": [], "errors": [], "skipped": [{"title": "缺图"}], "requested_count": 1, "output_dir": "test"})

    assert successes == []
    assert any("跳过 1 张缺图" in message for message in warnings)


def test_section_copy_skips_missing_charts_and_refuses_empty_sections(monkeypatch):
    valid = ChartArtifact("valid", "有效图", go.Figure(go.Scatter(y=[1.0, 2.0])))
    missing = build_seasonal_chart(pd.Series(dtype=float), "缺图")
    sheets, copies = [], []

    def sheet(artifacts, *args):
        sheets.append([artifact.chart_id for artifact in artifacts])
        return Image.new("RGB", (10, 10))

    monkeypatch.setattr(report_pages, "_build_section_contact_sheet", sheet)
    monkeypatch.setattr(report_pages, "_copy_image_to_windows_clipboard", copies.append)

    ok, message = report_pages._copy_section_to_clipboard([valid, missing], {"title": "板块"}, "PPT 16:9")
    assert ok
    assert "1 张有效图" in message and "跳过 1 张缺图" in message
    assert sheets == [["valid"]]
    assert len(copies) == 1
    ok, _ = report_pages._copy_section_to_clipboard([missing], {"title": "板块"}, "PPT 16:9")
    assert not ok
    assert len(copies) == 1


def test_section_render_failure_is_not_reported_as_copied(monkeypatch):
    valid = ChartArtifact("valid", "有效图", go.Figure(go.Scatter(y=[1.0, 2.0])))
    copies = []

    def render(*args, **kwargs):
        raise RuntimeError("renderer unavailable")

    monkeypatch.setattr(report_pages, "_figure_to_png_bytes", render)
    monkeypatch.setattr(report_pages, "_copy_image_to_windows_clipboard", copies.append)

    ok, message = report_pages._copy_section_to_clipboard([valid], {"title": "板块"}, "PPT 16:9")

    assert not ok
    assert "renderer unavailable" in message
    assert copies == []


def test_dynamic_month_uses_latest_family_quote_across_year_boundary():
    from src.report_pages import _build_derived_spread, _prepare_seasonal_spec, _seasonal_anchor

    dates = pd.to_datetime(["2025-12-30", "2026-01-06"])
    frame = pd.DataFrame({"PL12": [60., None], "PL01": [50., None], "PP01": [62., 63.]}, index=dates)
    frames = {"wind": frame}
    metric = {"source": "wind", "dynamic_tenor": {"offset": 1}, "candidate_templates": ["PL{tenor}"]}
    anchor = _seasonal_anchor(metric, frames, "数据最新日期")
    assert anchor == dates[0] and _prepare_seasonal_spec(metric, anchor)[0]["candidates"] == ["PL01"]

    spec = {"left": {"source": "wind", "family": "PL", "tenor_offset": 0},
            "right": {"source": "wind", "family": "PL", "tenor_offset": 1}}
    anchor = _seasonal_anchor(spec, frames, "数据最新日期")
    _, series, source = _build_derived_spread(spec, frames, anchor)
    assert source == "PL12-PL01" and series.dropna().tolist() == [10.]
