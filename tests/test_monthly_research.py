import pandas as pd
import pytest

from src.monthly_research import adjacent_spreads, curve_snapshots, month_spread
from src.research_charts import season_chart, structure_chart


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


def test_actual_season_endpoint_and_leap_day():
    days = pd.to_datetime(["2020-02-29", "2020-03-02", "2022-01-06", "2024-02-29"])
    series = pd.Series([1, 3, 6, 9], index=days)
    chart = season_chart(series, [2020, 2024], "测试", "元/吨", "Test.xlsx", days[-1], "测试配方")
    assert chart.meta["latest_date"] == "2024-02-29"
    assert list(chart.fig.data[0].customdata) == ["2024-02-29"]
    assert pd.Timestamp(chart.fig.data[0].x[0]).strftime("%m-%d") == "02-29"
    assert [line.name for line in chart.fig.data if line.showlegend is not False] == ["2024", "2020"]
