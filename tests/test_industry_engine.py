import pandas as pd
import pytest

from src.dashboard import _series_groups
from src.industry_engine import (
    NETBACK_WEIGHTS,
    NORMALIZED_NETBACK,
    POWDER_REGION_METRICS,
    build_pp_powder_price_dashboard,
    build_propylene_profit_dashboard,
    _resolve_first_available,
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


def test_build_propylene_profit_dashboard_does_not_require_optional_ech():
    index = pd.to_datetime(["2026-04-09"])
    frame = _base_frame(index)

    _, meta = build_propylene_profit_dashboard(frame)

    warning = meta.loc[meta["metric"] == "下游综合利润", "quality_warning"].iloc[0]
    assert warning == ""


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


def test_current_quote_names_restore_margins_and_preserve_quote_notes():
    index = pd.to_datetime(["2026-09-28", "2026-09-30"])
    frame = _base_frame(index).rename(columns={
        "软泡聚醚：市场价：山东（日）": "软泡聚醚：散水：市场价：山东（日）",
        "纯苯：自提价：山东（日）": "纯苯：市场价：山东（日）",
    })
    frame.attrs["column_notes"] = {
        "软泡聚醚：散水：市场价：山东（日）": "厂提现汇；2026-07-20前为出厂现汇价",
        "纯苯：市场价：山东（日）": "厂提现汇；2026-08-31前为自提价",
    }

    result, meta = build_propylene_profit_dashboard(frame)

    assert result.loc[index[1], "软泡聚醚-PO价差"] == 7650 - 7100
    expected_phenol = (7620 + 0.6 * 5050) - (0.92 * 6250 + 0.505 * (6600 + 100) + 1500)
    assert result.loc[index[1], "酚酮综合利润"] == pytest.approx(expected_phenol)
    assert result["综合净回值"].notna().all()
    note = meta.set_index("metric").loc["酚酮综合利润", "source_notes"]
    assert "2026-08-31前为自提价" in note
    assert "软泡聚醚：散水" in result.attrs["metric_metadata"]["软泡聚醚-PO价差"]["input_fields"]


def test_alias_fallback_skips_empty_columns_without_switching_region():
    frame = pd.DataFrame({"new": [None, None], "old": [0.0, 100.0], "other_region": [500.0, 600.0]})

    series, source = _resolve_first_available(frame, ["new", "old"])

    assert source == "old"
    assert series.tolist() == [0.0, 100.0]
    series, source = _resolve_first_available(frame, ["missing", "new"])
    assert source is None
    assert series.isna().all()


def test_current_ammonia_quote_restores_acrylonitrile_and_composites():
    index = pd.to_datetime(["2026-11-05", "2026-11-06"])
    frame = _base_frame(index).rename(columns={
        "合成氨：自提价：山东（日）": "合成氨：市场价：山东（日）",
    })
    frame["合成氨：自提价：山东（日）"] = 1.0
    frame.attrs["column_notes"] = {"合成氨：市场价：山东（日）": "自提价"}

    result, meta = build_propylene_profit_dashboard(frame)

    expected = 9100 - 1.05 * (6600 + 100) - 0.5 * 2650 - 1500
    assert result.loc[index[-1], "丙烯腈利润"] == pytest.approx(expected)
    assert result["下游综合利润"].notna().all()
    assert result["综合净回值"].notna().all()
    metadata = meta.set_index("metric").loc["丙烯腈利润"]
    assert "合成氨：市场价：山东（日）" in metadata["input_fields"]
    assert "自提价" in metadata["source_notes"]
    assert metadata["quality_warning"] == ""


def test_composites_stop_at_last_complete_date_without_filling_or_reweighting_core_inputs():
    index = pd.to_datetime(["2026-09-28", "2026-09-30"])
    frame = _base_frame(index)
    frame.loc[index[1], "纯苯：自提价：山东（日）"] = float("nan")
    powder_columns = [column for column in frame if column.startswith("PP粉：")]
    frame.loc[index[1], powder_columns] = float("nan")

    result, meta = build_propylene_profit_dashboard(frame)

    assert pd.isna(result.loc[index[1], "下游综合利润"])
    assert result["下游综合利润"].dropna().index[-1] == index[0]
    assert pd.isna(result.loc[index[1], "综合净回值"])
    assert result["综合净回值"].dropna().index[-1] == index[0]
    pd.testing.assert_series_equal(result[NORMALIZED_NETBACK],
                                   result["综合净回值"] / sum(NETBACK_WEIGHTS.values()), check_names=False)
    assert "七项均有有效报价" in meta.set_index("metric").loc[NORMALIZED_NETBACK, "formula"]
    profit_note = meta.set_index("metric").loc["下游综合利润", "quality_warning"]
    assert all(name in profit_note for name in ("2026-09-30", "酚酮综合利润", "粉料利润", "2026-09-28"))
    assert "环氧氯丙烷" not in profit_note
    netback_note = meta.set_index("metric").loc["综合净回值", "quality_warning"]
    assert "酚酮净回值" in netback_note
    assert "粉料净回值" in netback_note


def test_shandong_alcohol_quotes_restore_profits_netbacks_and_report_charts():
    from src.report_pages import _chart_from_spec
    index = pd.to_datetime(["2026-10-28", "2026-10-30"])
    frame = _base_frame(index).rename(columns={
        "正丁醇：市场价：华北地区（日）": "正丁醇：市场价：山东（日）",
        "辛醇：市场价：华北地区（日）": "辛醇：市场价：山东（日）",
    })
    # Current Shandong quotes take priority if the legacy fields also exist.
    frame["正丁醇：市场价：华北地区（日）"] = 1.0
    frame["辛醇：市场价：华北地区（日）"] = 1.0
    frame.loc[index[-1], [c for c in frame if c.startswith("PP粉：")]] = float("nan")
    result, meta = build_propylene_profit_dashboard(frame)
    assert result.loc[index[-1], "丁醇利润"] == pytest.approx(7350 - 0.62 * 6700 - 1800)
    assert result.loc[index[-1], "辛醇利润"] == pytest.approx(8700 - 0.72 * 6700 - 2300)
    assert result["丁醇净回值"].notna().all()
    assert result["辛醇净回值"].notna().all()
    for metric, last in [("丁醇利润", "2026-10-30"), ("辛醇利润", "2026-10-30"),
                         ("粉料利润", "2026-10-28"), ("下游综合利润", "2026-10-28"), ("综合净回值", "2026-10-28")]:
        artifact = _chart_from_spec(metric, {"type": "seasonal", "source": "downstream", "candidates": [metric]}, {"downstream": result}, [], "PPT 16:9")
        assert artifact.status == "ready"
        assert artifact.meta["latest_date"] == last
        current = next(t for t in artifact.fig.data if t.name == "2026")
        assert current.y[-1] != current.y[-1]  # The unused year-end tail stays NaN.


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
    assert shandong_013 not in result.columns
    assert result.loc[index[0], POWDER_REGION_METRICS["山东"]] == 7000
    assert result.loc[index[1], POWDER_REGION_METRICS["山东"]] == 7000
    assert result.loc[index[0], east_45] == 7300
    assert pd.isna(result.loc[index[1], POWDER_REGION_METRICS["华东"]])
    assert result.loc[index[2]].isna().all()
    assert "045 与 45 已合并" in meta.loc[meta["metric"] == shandong_45, "note"].iloc[0]


def test_powder_uses_shandong_then_satellite_excludes_qingdao_and_never_carries_forward():
    index = pd.to_datetime(["2026-10-27", "2026-10-28", "2026-10-29", "2026-10-30"])
    frame = _base_frame(index).drop(columns=["PP粉：225：出厂价：山东：东方宏业（日）"])
    frame["PP粉：300：出厂价：山东：山东凯日（日）"] = [11000, None, None, 0.0]
    frame["PP粉：040：挂牌价：山东：青岛石化（日）"] = [1.0, 2.0, 3.0, 4.0]
    frame["PP粉：45：出厂价：华东地区：卫星石化（日）"] = [10000, 12050, None, 12000]
    # An unrelated East China producer must not be used as the backup.
    frame["PP粉：45：出厂价：华东地区：其他厂家（日）"] = [100, 100, 100, 100]
    result, meta = build_propylene_profit_dashboard(frame)
    for date, price in [(index[0], 11000), (index[1], 12050), (index[3], 0.0)]:
        propylene = frame.loc[date, "丙烯：市场价：山东（日）"]
        assert result.loc[date, "粉料利润"] == price - 50 - propylene - 100 - 300
        assert result.loc[date, "粉料净回值"] == price - 50 - 300 - 100
        assert pd.notna(result.loc[date, "下游综合利润"])
        assert pd.notna(result.loc[date, "综合净回值"])
    assert pd.isna(result.loc[index[1], POWDER_REGION_METRICS["山东"]])
    for metric in ["粉料利润", "粉料净回值", "下游综合利润", "综合净回值"]:
        assert pd.isna(result.loc[index[2], metric])
    assert not any("青岛石化" in fields for fields in meta["input_fields"].dropna())


def test_latest_satellite_fallback_is_disclosed_in_profit_and_composite_exports():
    from src.report_pages import _chart_from_spec
    index = pd.to_datetime(["2026-10-28", "2026-10-30"])
    frame = _base_frame(index)
    frame.loc[index[-1], [c for c in frame if c.startswith("PP粉：")]] = float("nan")
    frame["PP粉：45：出厂价：华东地区：卫星石化（日）"] = [12000, 12050]
    result, meta = build_propylene_profit_dashboard(frame)
    for metric in ["粉料利润", "粉料净回值", "下游综合利润", "综合净回值"]:
        artifact = _chart_from_spec(metric, {"type":"seasonal", "source":"downstream", "candidates":[metric]}, {"downstream":result}, [], "PPT 16:9")
        assert artifact.meta["latest_date"] == "2026-10-30"
        assert "卫星石化" in artifact.meta["quality_warning"]
        assert "12,050" in artifact.meta["quality_warning"]
        assert any("卫星石化" in annotation.text for annotation in artifact.fig.layout.annotations)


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
