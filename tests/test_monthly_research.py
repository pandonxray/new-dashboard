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
    assert list(artifact.fig.data[1].x) == ["01"]
    tag = next(a for a in artifact.fig.layout.annotations if a.showarrow)
    assert (tag.x, tag.y) == (0, 6)
    assert "2024-02-29" in tag.text and "6.00" in tag.text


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


def test_equal_year_end_values_get_distinct_dated_labels():
    days = pd.to_datetime(["2023-12-29", "2024-12-29", "2024-12-30"])
    title = polymer_mopj_label(59)
    assert title == "L+PP-MOPJ(L59%+P41%)"
    chart = season_chart(pd.Series([9, 9, None], index=days), [2024, 2023], title, "元/吨",
                         "Test.xlsx", "2024-12-31", "测试配方")
    tags = [a for a in chart.fig.layout.annotations if a.showarrow]
    assert len(tags) == 2 and tags[0].x == tags[1].x and tags[0].ay != tags[1].ay
    assert all(a.y == 9 and "9.00" in a.text for a in tags)
    assert any("2024-12-29" in a.text for a in tags)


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
    assert [t.name for t in curves] == ["1 个月前", "1 周前", "最新"]
    assert curves[-1].line.width > curves[0].line.width
    assert curves[0].line.color != curves[1].line.color
    assert sum(a.text.startswith("最新 · ") for a in chart.fig.layout.annotations) == 1
