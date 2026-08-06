import pandas as pd

from src.dashboard import _series_groups
from src.industry_engine import (
    POWDER_REGION_METRICS,
    build_pp_powder_price_dashboard,
    build_propylene_profit_dashboard,
)


def _base_frame(index: pd.DatetimeIndex) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "环氧丙烷：市场价：山东（日）": [7000 + i * 100 for i in range(len(index))],
            "液氯：市场价：山东（日）": [100 + i * 20 for i in range(len(index))],
            "双氧水：50%：市场价：山东（日）": [800 + i * 20 for i in range(len(index))],
            "软泡聚醚：市场价：山东（日）": [7600 + i * 50 for i in range(len(index))],
            "丙烯腈：市场价：山东（日）": [9000 + i * 100 for i in range(len(index))],
            "丙酮：市场价：山东（日）": [5000 + i * 50 for i in range(len(index))],
            "纯苯：自提价：山东（日）": [6200 + i * 50 for i in range(len(index))],
            "苯酚：市场价：山东（日）": [7600 + i * 20 for i in range(len(index))],
            "丙烯酸：普通级：市场价：华北地区（日）": [6900 + i * 100 for i in range(len(index))],
            "正丁醇：市场价：华北地区（日）": [7300 + i * 50 for i in range(len(index))],
            "辛醇：市场价：华北地区（日）": [8600 + i * 100 for i in range(len(index))],
            "合成氨：自提价：山东（日）": [2600 + i * 50 for i in range(len(index))],
            "丙烯：市场价：山东（日）": [6500 + i * 100 for i in range(len(index))],
            "PP粉：225：出厂价：山东：东方宏业（日）": [6900 + i * 20 for i in range(len(index))],
            "PP粉：300：出厂价：山东：山东凯日（日）": [6880 + i * 30 for i in range(len(index))],
        },
        index=index,
    )


def test_build_propylene_profit_dashboard_computes_key_metrics():
    index = pd.to_datetime(["2026-04-08", "2026-04-09"])
    frame = _base_frame(index)

    result, meta = build_propylene_profit_dashboard(frame)

    expected_po_profit = 7100 - 0.85 * (6600 + 100) - 1.4 * (120 + 100) - 1800
    expected_netback = (7000 - 1800) / 0.71 - 100

    assert round(result.loc[pd.Timestamp("2026-04-09"), "PO利润-氯醇法"], 6) == round(expected_po_profit, 6)
    assert round(result.loc[pd.Timestamp("2026-04-09"), "丙烯酸净回值"], 6) == round(expected_netback, 6)
    assert round(result.loc[pd.Timestamp("2026-04-09"), "粉料利润"], 6) == -140
    assert "下游综合利润" in result.columns
    assert "综合净回值" in result.columns
    assert not meta[meta["metric"] == "下游综合利润"].empty


def test_build_propylene_profit_dashboard_records_missing_ech_note():
    index = pd.to_datetime(["2026-04-09"])
    frame = _base_frame(index)

    _, meta = build_propylene_profit_dashboard(frame)

    note = meta.loc[meta["metric"] == "下游综合利润", "note"].iloc[0]
    assert "环氧氯丙烷" in note


def test_build_propylene_profit_dashboard_renormalizes_composite_when_ech_missing():
    index = pd.to_datetime(["2026-04-09"])
    frame = _base_frame(index)

    result, _ = build_propylene_profit_dashboard(frame)

    expected = (
        result.loc[pd.Timestamp("2026-04-09"), "PO利润-氯醇法"] * 0.2165754
        + result.loc[pd.Timestamp("2026-04-09"), "丙烯酸利润"] * 0.1008041
        + result.loc[pd.Timestamp("2026-04-09"), "丙烯腈利润"] * 0.2109155
        + result.loc[pd.Timestamp("2026-04-09"), "丁醇利润"] * 0.0593774
        + result.loc[pd.Timestamp("2026-04-09"), "辛醇利润"] * 0.0823884
        + result.loc[pd.Timestamp("2026-04-09"), "酚酮综合利润"] * 0.0474092
        + result.loc[pd.Timestamp("2026-04-09"), "粉料利润"] * 0.2693376
    ) / (0.2165754 + 0.1008041 + 0.2109155 + 0.0593774 + 0.0823884 + 0.0474092 + 0.2693376)

    assert round(float(result.loc[pd.Timestamp("2026-04-09"), "下游综合利润"]), 6) == round(float(expected), 6)


def test_build_pp_powder_prices_groups_region_grade_and_uses_daily_minimum():
    index = pd.to_datetime(["2026-07-28", "2026-07-29", "2026-07-30"])
    frame = pd.DataFrame(
        {
            "停-PP粉：045：出厂价：山东：寿光鲁清（日）": [7000, None, None],
            "PP粉：45：出厂价：山东：东方宏业（日）": [7100, 7050, None],
            "PP粉：300：出厂价：山东：山东凯日（日）": [7200, 7000, None],
            "PP粉：300：出厂价：山东：东方宏业（日）": [7150, None, None],
            "PP粉：013：出厂价：山东：青岛石化（日）": [None, 6900, None],
            "PP粉：45：出厂价：华东地区：卫星石化（日）": [7300, None, None],
        },
        index=index,
    )

    result, meta = build_pp_powder_price_dashboard(frame)

    shandong_45 = "PP粉料价格 · 山东 · 牌号45"
    shandong_300 = "PP粉料价格 · 山东 · 牌号300"
    shandong_013 = "PP粉料价格 · 山东 · 牌号013"
    east_45 = "PP粉料价格 · 华东 · 牌号45"
    assert result.loc[index[0], shandong_45] == 7000
    assert result.loc[index[0], shandong_300] == 7150
    assert result.loc[index[1], shandong_013] == 6900
    assert result.loc[index[0], POWDER_REGION_METRICS["山东"]] == 7000
    assert result.loc[index[1], POWDER_REGION_METRICS["山东"]] == 6900
    assert result.loc[index[0], east_45] == 7300
    assert pd.isna(result.loc[index[1], POWDER_REGION_METRICS["华东"]])
    assert result.loc[index[2]].isna().all()
    assert "045 与 45 已合并" in meta.loc[meta["metric"] == shandong_45, "note"].iloc[0]


def test_spot_series_groups_split_powder_controls_by_region():
    columns = [
        "PP粉：45：出厂价：山东：东方宏业（日）",
        "停-PP粉：045：出厂价：山东：寿光鲁清（日）",
        "PP粉：45：出厂价：华东地区：卫星石化（日）",
        "PP：拉丝：市场价：华北地区（日）",
    ]

    groups = _series_groups("spot", columns)

    assert groups["PP粉料 · 山东"] == columns[:2]
    assert groups["PP粉料 · 华东"] == [columns[2]]
    assert groups["PP拉丝"] == [columns[3]]
