import pandas as pd
import plotly.graph_objects as go
from streamlit.testing.v1 import AppTest

from src import report_pages
from src.chart_factory import (
    ChartArtifact,
    build_move_leaderboard,
    build_move_leaderboard_chart,
    move_leaderboard_groups,
)


def test_moves_rank_within_matching_unit_and_end_date_show_observed_start():
    dates = pd.to_datetime(["2026-11-24", "2026-11-26", "2026-11-30"])
    metrics = {
        "A": pd.Series([10.0, 9.0, 15.0], index=dates),
        "B": pd.Series([10.0, None, 2.0], index=dates),
        "C": pd.Series([2.0, 3.0, 2000.0], index=dates),
        "D": pd.Series([10.0, 300.0], index=dates[:2]),
        "E": pd.Series([1.0, 12.0, 123.0], index=dates),
        "F": pd.Series([5.0, 10.0, 15.0], index=dates),
    }
    units = dict(A="元/吨", B="元/吨", C="美元/吨", D="元/吨", E="单位待核", F="单位待核")
    table = build_move_leaderboard(metrics, 1, units=units)
    groups = dict(move_leaderboard_groups(table))
    assert len(groups) == 5
    group = groups["元/吨", "2026-11-30", ""]
    assert group["指标"].tolist() == ["B", "A"]
    assert group["1D变化"].tolist() == [-8.0, 6.0]
    assert group["起始日期"].tolist() == ["2026-11-24", "2026-11-26"]
    assert group["组内排名"].tolist() == [1, 2]
    assert group["数据日期"].unique().tolist() == ["2026-11-30"]
    assert sum(bool(key[2]) for key in groups) == 2

    chart = build_move_leaderboard_chart(metrics, 1, "rank", table=group)
    assert chart.meta["unit"] == "元/吨"
    assert chart.meta["latest_date"] == "2026-11-30"
    assert list(chart.fig.data[0].cells.values[1]) == ["B", "A"]
    assert "美元" not in chart.fig.to_json()
    overview = build_move_leaderboard_chart(metrics, 1, "all", units=units)
    assert "可比组概览" in overview.title
    assert all("变动" not in label for label in overview.fig.data[0].header.values)
    assert build_move_leaderboard_chart(metrics, 20, "empty", units=units).status == "missing"


def test_weekly_previews_one_section_and_exports_complete_scope(monkeypatch):
    recorded = []

    def build(section, specs, frames, offsets, aspect, anchor):
        recorded.append((section["id"], specs["p"]["l_percent"]))
        return [ChartArtifact(key, key, go.Figure(go.Scatter(y=[1, 2]))) for key in section["charts"]]

    monkeypatch.setattr(report_pages, "_build_section_artifacts", build)
    monkeypatch.setattr(report_pages, "_render_weekly_section", lambda section, artifacts, *args: artifacts)
    app = AppTest.from_string("""
import streamlit as st
from src.report_pages import _weekly_report
config = {"weekly": {"sections": [{"id":"s1", "title":"一", "charts":["p"]},
                                  {"id":"s2", "title":"二", "charts":["q"]}]},
          "charts": {"p":{"type":"position_curve"}, "q":{"type":"seasonal"}}}
export = st.button("导出", key="all")
result = _weekly_report(config, {}, "", "PPT 16:9", "数据最新日期", "mock.xlsx", export)
st.text(",".join(x.chart_id for x in result))
st.text(str("l_percent" in config["charts"]["p"]))
""").run()
    assert not app.exception and app.text[0].value == "p"
    assert recorded == [("s1", 50)]
    app.selectbox(key="weekly_preview_section").set_value("s2").run()
    assert app.text[0].value == "q"
    app.slider(key="weekly_position_l_weight").set_value(63).run()
    app.button(key="all").click().run()
    assert not app.exception and app.text[0].value == "p,q"
    assert recorded[-2:] == [("s1", 63), ("s2", 63)]
    assert app.text[1].value == "False"
    app.selectbox(key="weekly_preview_section").set_value("__all__").run()
    assert app.text[0].value == "p,q"


def test_daily_exports_same_visible_group_tables_for_the_selected_window(monkeypatch):
    previews = []

    def preview(page, artifact, *args):
        previews.append((artifact.chart_id, artifact.fig.data[0].cells.values))
        return artifact

    monkeypatch.setattr(report_pages, "_render_chart_card", preview)
    app = AppTest.from_string("""
import streamlit as st, pandas as pd
from src.report_pages import _daily_rankings
dates = pd.date_range("2026-10-01", periods=24)
metrics = {"a":pd.Series(range(24),index=dates), "b":pd.Series(range(24),index=dates)}
export = st.button("导出", key="all")
items, tables = _daily_rankings(metrics, {"a":"元/吨","b":"美元/吨"}, "", "PPT 16:9", export)
st.session_state["exported"] = [(a.chart_id, a.fig.data[0].cells.values) for a in items]
st.text(",".join(tables))
""").run()
    assert not app.exception
    app.radio(key="daily_move_window").set_value(5).run()
    assert app.text[0].value == "move_leaderboard_5d"
    app.button(key="all").click().run()
    assert not app.exception
    results = app.session_state["exported"]
    assert len(results) == 2 and previews[-1] in results
    assert all(chart_id.startswith("move_leaderboard_5d_") for chart_id, _ in results)
    assert sorted(len(set(cells[2])) for _, cells in results) == [1, 1]


def test_tile_keeps_all_table_rows_and_subplots_have_distinct_endpoint_domains():
    from plotly.subplots import make_subplots

    values = list(range(9))
    table = go.Table(header=dict(values=["月份"], height=44), cells=dict(values=[values], height=47))
    source = ChartArtifact("table", "头寸", go.Figure(table))
    panel = report_pages._section_tile_figure(source, 590, 190)
    assert panel.data[0].header.height + len(values) * panel.data[0].cells.height <= 186
    assert source.fig.data[0].cells.height == 47
    assert list(panel.data[0].cells.values[0]) == values

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True)
    for row in (1, 2):
        fig.add_trace(go.Scatter(x=[1, 2], y=[500, 600]), row=row, col=1)
    fig.update_layout(showlegend=False)
    for y in (.79, .80, .15):
        fig.add_annotation(x=1.01, y=y, xref="paper", yref="paper", text="12-04<br><b>600</b>", showarrow=False)
    tile = report_pages._section_tile_figure(ChartArtifact("mixed", "曲线", fig), 540, 230)
    positions = [a.y for a in tile.layout.annotations]
    assert tile.layout.margin.r >= 120
    assert positions[2] == .15 and .55 < positions[0] < positions[1] <= 1
    assert (positions[1] - positions[0]) * (230 - tile.layout.margin.t - tile.layout.margin.b) >= 32


def test_chapter_export_respects_its_saved_years_and_discards_stale_selections(monkeypatch):
    import hashlib
    from src.chart_factory import build_seasonal_chart

    series = pd.Series(range(80), index=pd.date_range("2024-01-01", periods=80, freq="14D"))
    original = build_seasonal_chart(series, "季节", chart_id="years")
    token = hashlib.sha256(original.fig.to_json().encode()).hexdigest()[:16]
    selection = {"chart": token, "hidden": ["2024"]}
    monkeypatch.setattr(report_pages.st, "session_state", {
        "report_year_selections": {"report_chart_weekly_energy_0_years": selection}
    })
    saved = report_pages._saved_weekly_view(original, "energy", 0)
    assert saved.chart_id == original.chart_id
    assert "2024" not in {t.legendgroup for t in saved.fig.data}
    assert "2024" in {t.legendgroup for t in original.fig.data}
    selection["chart"] = "older-input"
    assert report_pages._saved_weekly_view(original, "energy", 0) is original


def test_partial_batch_retries_only_unfinished_figures_and_preserves_previous_image(tmp_path, monkeypatch):
    import json
    from pathlib import Path
    import plotly.io as pio
    from PIL import Image
    from src.chart_factory import export_report_charts

    charts = [ChartArtifact(key, key, go.Figure(go.Scatter(y=[1, 2]))) for key in ("complete", "partial", "bad")]
    charts.append(ChartArtifact("missing", "缺失", go.Figure(), status="missing"))
    previous = tmp_path / "weekly_bad.png"
    previous.write_bytes(b"older report")
    singles = []

    def partial_batch(figures, files, **kwargs):
        assert len(figures) == 3 and kwargs["scale"] == 2
        Image.new("RGB", (10, 10)).save(files[0])
        Path(files[1]).write_bytes(b"incomplete")
        raise RuntimeError("partial batch")

    def single(fig, path, **kwargs):
        target = Path(path)
        singles.append(target.name)
        if "bad" in target.name:
            raise RuntimeError("bad chart")
        Image.new("RGB", (10, 10)).save(target)

    monkeypatch.setattr(pio, "write_images", partial_batch)
    monkeypatch.setattr(go.Figure, "write_image", single)
    monkeypatch.setattr("src.chart_factory.configure_static_export_browser", lambda: None)
    result = export_report_charts("weekly", tmp_path, chart_results=charts)
    assert (result["exported_count"], result["error_count"], result["skipped_count"]) == (2, 1, 1)
    assert result["retried"] == ["partial", "bad"] and result["batch_warning"] == "partial batch"
    assert singles == ["weekly_partial.png", "weekly_bad.png"]
    assert previous.read_bytes() == b"older report"
    manifest = json.loads((tmp_path / "chart_manifest.json").read_text(encoding="utf-8"))
    assert [row["status"] for row in manifest] == ["ready", "ready", "export_error", "missing"]
    assert manifest[2]["output_path"] is None
