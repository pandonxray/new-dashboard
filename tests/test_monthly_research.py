import pandas as pd
import pytest

from src.monthly_research import adjacent_spreads, curve_snapshots, month_spread
from src.research_charts import season_chart, structure_chart
from src.portfolio_engine import polymer_mopj_label
from src.season_legend import freeze_season, visible_season


def test_dates_gaps_and_calendar_month_clamp():
    days = pd.to_datetime(["2024-02-29", "2024-03-14", "2024-03-22", "2024-03-26",
                           "2024-03-27", "2024-03-28", "2024-03-31", "2024-04-01"])
    frame = pd.DataFrame({"01": range(8), "02": [9, 8, 7, 6, 5, 4, None, 1]}, index=days)
    snap = curve_snapshots(frame, "2024-03-31")
    assert snap["1 个月前"][0] == days[0]
    assert snap["1 有价日前"][0] == days[5]
    assert snap["3 有价日前"][0] == days[3]
    assert snap["1 周前"][0] == days[2]
    assert pd.isna(snap["最新"][1]["02"])
    assert list(curve_snapshots(frame, days[0])) == ["最新"]
    assert not curve_snapshots(frame, "2023-01-01")
    assert pd.isna(month_spread(frame, "01", "02").loc[days[-2]])
    pd.testing.assert_series_equal(adjacent_spreads(frame)["01−02"], month_spread(frame, "01", "02"), check_names=False)
    with pytest.raises(ValueError):
        month_spread(frame, "01", "01")
    artifact = structure_chart(snap, ["1 个月前"], True, "测试", "元/吨", "Test.xlsx", "2024-03-31")
    assert list(artifact.fig.data[0].y)[0] == 6
    assert len(artifact.fig.data) == 1
    assert pd.isna(artifact.fig.data[0].y[1])
    assert artifact.fig.data[0].meta["date"] == "2024-02-29"
    assert not any(a.showarrow for a in artifact.fig.layout.annotations)


def test_actual_season_endpoint_and_leap_day():
    days = pd.to_datetime(["2020-02-29", "2020-03-02", "2022-01-06", "2024-02-29"])
    series = pd.Series([1, 3, 6, 9], index=days)
    chart = season_chart(series, [2020, 2024], "测试", "元/吨", "Test.xlsx", days[-1], "测试配方")
    assert chart.meta["latest_date"] == "2024-02-29"
    curves = [line for line in chart.fig.data if line.showlegend is not False]
    assert [line.name for line in curves] == ["2020", "2024"]
    assert curves[-1].legendrank < curves[0].legendrank and curves[-1].line.width > curves[0].line.width
    assert list(curves[-1].customdata) == ["2024-02-29"]
    assert pd.Timestamp(curves[-1].x[0]).strftime("%m-%d") == "02-29"


def test_equal_year_end_values_label_only_the_latest_actual_quote():
    days = pd.to_datetime(["2023-12-29", "2024-12-29", "2024-12-30"])
    title = polymer_mopj_label(59)
    assert title == "L+PP-MOPJ(L59%+P41%)"
    chart = season_chart(pd.Series([9, 9, None], index=days), [2024, 2023], title, "元/吨",
                         "Test.xlsx", "2024-12-31", "测试配方")
    tags = [a for a in chart.fig.layout.annotations if a.showarrow]
    assert len(tags) == 1 and tags[0].name == "2024" and tags[0].y == 9
    assert "2024-12-29" in tags[0].text and "9.00" in tags[0].text
    historical = visible_season(chart.fig, {"2024"})
    tags = [a for a in historical.layout.annotations if a.showarrow]
    assert len(tags) == 1 and "可见最新 · 2023-12-29" in tags[0].text


def test_year_toggle_refits_range_and_removes_its_marker_and_tag():
    days = pd.to_datetime(["2024-03-01", "2024-03-02", "2025-03-01", "2025-03-02"])
    artifact = season_chart(pd.Series([1000, 1100, 1, 2], index=days), [2024, 2025],
                            "PP", "元/吨", "test", days[-1], "PP")
    fig = artifact.fig
    selected = visible_season(fig, {"2024"})
    assert selected.layout.yaxis.range[1] < 10
    assert [a.name for a in selected.layout.annotations if a.showarrow] == ["2025"]
    assert all(t.visible == "legendonly" for t in selected.data if t.legendgroup == "2024")
    assert fig.layout.yaxis.range[1] > 1100
    pinned = freeze_season(artifact, selected)
    assert {t.legendgroup for t in pinned.fig.data} == {"2025"}
    assert pinned.chart_id != artifact.chart_id and pinned.fig.layout.yaxis.range == selected.layout.yaxis.range
    empty = visible_season(fig, {"2024", "2025"})
    assert not any(a.showarrow for a in empty.layout.annotations)
    assert not freeze_season(artifact, empty).fig.data


def test_current_structure_is_drawn_last_even_with_reordered_choices():
    idx = ["01", "02"]
    current = pd.Timestamp("2026-11-30")
    snapshots = {k: (current - pd.Timedelta(days=n), pd.Series([2, 3], index=idx))
                 for k, n in [("最新", 0), ("1 周前", 7), ("1 个月前", 31)]}
    chart = structure_chart(snapshots, ["1 周前", "最新", "1 个月前"], False, "PP", "元/吨", "test", current)
    curves = [t for t in chart.fig.data if t.showlegend is not False]
    assert [t.meta["period"] for t in curves] == ["1 个月前", "1 周前", "最新"]
    assert all(t.meta["date"] in t.name for t in curves)
    assert curves[-1].line.width > curves[0].line.width
    assert curves[0].line.color != curves[1].line.color
    assert not any(a.showarrow for a in chart.fig.layout.annotations)
    assert list(chart.fig.layout.xaxis.ticktext) == ["M+2<br>01月", "M+3<br>02月"]


def test_season_reference_uses_equal_year_weights_and_tracks_visible_years():
    days = pd.to_datetime(["2022-12-01", "2022-12-02", "2022-12-03", "2023-12-02",
                           "2024-12-03", "2025-12-04", "2026-12-04"])
    values = pd.Series([0, 100, 200, 200, 300, 400, 0], index=days)
    fig = season_chart(values, list(range(2022, 2027)), "利润", "元/吨", "test", days[-1], "利润").fig
    curves = {t.name: t for t in fig.data if str(t.name).isdigit()}
    assert curves["2026"].line.color == "#BD3042"
    assert len({t.line.color for t in curves.values()}) == 5
    assert all(curves["2026"].line.width > curves[str(y)].line.width for y in range(2022, 2026))
    tag = lambda view: [a.text for a in view.layout.annotations if a.name == "season_thirds"]
    assert "250.00" in tag(fig)[0] and "低于往年12月上旬中位数 250.00" in fig.layout.title.text
    assert "200.00" in tag(visible_season(fig, {"2025"}))[0]
    thin = visible_season(fig, {"2024", "2025"})
    assert not tag(thin) and not any(t.legendgroup == "season_thirds" for t in thin.data)
    history_only = visible_season(fig, {"2026"})
    assert not tag(history_only) and not any(s.name == "season_asof" for s in history_only.layout.shapes)
    assert sum(s.name == "season_asof" for s in thin.layout.shapes) == 1
    assert not tag(visible_season(fig, {"season_thirds"}))

def test_rolling_and_fixed_curve_share_contract_quotes_across_new_year():
    m = ["01", "02", "11", "12"]
    days = pd.to_datetime(["2025-11-24", "2025-11-28"])
    frame = pd.DataFrame([[1., 2., 11., 12.], [3., 4., 13., float("nan")]], index=days, columns=m)
    snap = curve_snapshots(frame, days[-1])
    for change in (False, True):
        values = []
        for mode, order in (("rolling", ["11", "12", "01", "02"]), ("fixed", m)):
            item = structure_chart(snap, snap.keys(), change, "PDH", "元/吨", "fixture", days[-1], mode)
            assert [r["month"] for r in item.meta["monthly_axis"]] == order
            assert all(t.mode == "lines+markers" for t in item.fig.data)
            assert not any(a.showarrow for a in item.fig.layout.annotations)
            vals = pd.Series(item.fig.data[-1].y, index=order).sort_index()
            assert pd.isna(vals["12"])
            values.append(vals)
        pd.testing.assert_series_equal(*values)


def test_short_series_does_not_reduce_another_seasonal_default():
    from streamlit.testing.v1 import AppTest

    script = """
import pandas as pd
import streamlit as st
from src.research_workbench import render_series_view
name = st.selectbox("测试指标", ["短历史", "长历史"])
dates = pd.date_range("2019-01-01", "2026-12-01", freq="MS")
series = pd.Series(range(len(dates)), index=dates)
if name == "短历史":
    series = series.loc["2025":]
render_series_view(series, name, "元/吨", "fixture.xlsx", dates[-1], name, "季节性")
"""
    app = AppTest.from_string(script, default_timeout=20).run()
    assert not app.exception and app.multiselect[0].value == [2026, 2025]
    app.selectbox[0].set_value("长历史").run()
    assert not app.exception and app.multiselect[0].value == [2026, 2025, 2024, 2023, 2022]
    app.selectbox[1].set_value("自定义日期").run()
    app.date_input[0].set_value((pd.Timestamp("2020-03-01").date(), pd.Timestamp("2022-12-01").date())).run()
    assert app.multiselect[0].value == [2022, 2021, 2020]
    assert app.dataframe[0].value.index.min() == pd.Timestamp("2020-03-01")
    app.select_slider[0].set_value((4, 7)).run()
    detail = app.dataframe[0].value
    assert detail.index.month.min() == 4 and detail.index.month.max() == 7
    app.selectbox[1].set_value("近 5 个有价年份").run()
    assert len(app.multiselect[0].value) == 5 and not app.exception
