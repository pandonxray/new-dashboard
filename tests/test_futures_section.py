import pandas as pd

from src.futures_section import CALENDAR, PL_LPG, calendar_pairs, position_data, related_positions
from src.monthly_research import curve_snapshots
from src.research_charts import structure_chart


def test_direct_and_industry_links_respect_legs_and_enabled_state():
    strategies = pd.DataFrame({"Enabled": [True, True, False], "Category": ["PP-PL", "Domestic_PDH", "old"],
                               "Formula": ["PP01 - PL01", "PP01-1.18*LPG01", "PL01 - L01"]})
    families = {("wind", k): {} for k in ("LPG", "PL", "PP", "L")}
    links = related_positions("PL", strategies, families)
    assert next(iter(links)) == "PP-PL"
    assert links["Domestic_PDH"] == "产业链参照" and links[PL_LPG] == "直接头寸"
    assert "old" not in links and "PP-PL" not in related_positions("L", strategies, families)


def test_spread_sign_gaps_and_december_roll():
    dates = pd.to_datetime(["2026-11-30", "2026-12-01"])
    market = pd.DataFrame({"12": [500, 400], "01": [425, None]}, index=dates)
    data, unit, formulas = position_data(CALENDAR, market, "PP", {}, None, None, 50, "FX", 1, "元/吨")
    assert formulas == {"12": "PP12 − PP01"} and unit == "元/吨"
    assert data.at[dates[0],"12"] == 75 and pd.isna(data.at[dates[1],"12"])
    assert calendar_pairs(["01","05","09"], 4) == {"01":"05", "05":"09", "09":"01"}
    sources = {"wind": pd.DataFrame({"PL01": [1000, 1000], "LPG01": [500, None]}, index=dates)}
    data, _, formulas = position_data(PL_LPG, market, "PL", sources, None, None, 50, "FX", 1, "元/吨")
    assert data.at[dates[0],"01"] == 410 and pd.isna(data.at[dates[1],"01"])


def test_shared_axis_preserves_actual_quote_date_when_market_has_rolled():
    market_day = pd.Timestamp("2026-12-04")
    earlier = pd.DataFrame({"11":[100.], "12":[80.], "01":[70.]}, index=pd.to_datetime(["2026-11-30"]))
    art = structure_chart(curve_snapshots(earlier, market_day), ["最新"], False, "组合", "元/吨", "test",
                          market_day, axis_anchor=market_day)
    assert art.fig.layout.xaxis.ticktext == ("M<br>12月", "M+1<br>01月", "M+11<br>11月")
    assert art.meta["latest_date"] == "2026-11-30" and list(art.fig.data[0].y) == [80,70,100]
