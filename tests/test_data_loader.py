import pandas as pd
from openpyxl import Workbook

from src.data_loader import load_timeseries_from_excel


def test_load_timeseries_from_excel_supports_multi_header_and_excel_serial_dates(tmp_path):
    workbook = tmp_path / "wind_like.xlsx"
    rows = [
        ["Wind", "PP01", "LPG01"],
        ["指标名称", "期货收盘价(1月交割连续):聚丙烯", "期货收盘价(1月交割连续):LPG"],
        [46098, 7771, 4387],
        [46097, 7870, 4412],
    ]
    pd.DataFrame(rows).to_excel(workbook, sheet_name="wind_raw_data", header=False, index=False)

    df = load_timeseries_from_excel(
        workbook,
        "wind_raw_data",
        date_column="Wind",
        header_rows=[0, 1],
        column_name_row=0,
    )

    assert list(df.columns) == ["PP01", "LPG01"]
    assert df.index.tolist() == [pd.Timestamp("2026-03-16"), pd.Timestamp("2026-03-17")]
    assert df.loc[pd.Timestamp("2026-03-17"), "PP01"] == 7771


def test_load_timeseries_from_excel_ignores_na_and_blank_values(tmp_path):
    workbook = tmp_path / "wind_like_missing.xlsx"
    rows = [
        ["Wind", "PP01", "LPG01", "EMPTY"],
        ["指标名称", "聚丙烯", "LPG", "空列"],
        [46098, "7771", "NA", ""],
        [46097, " ", "4380", "N/A"],
    ]
    pd.DataFrame(rows).to_excel(workbook, sheet_name="wind_raw_data", header=False, index=False)

    df = load_timeseries_from_excel(
        workbook,
        "wind_raw_data",
        date_column="Wind",
        header_rows=[0, 1],
        column_name_row=0,
    )

    assert list(df.columns) == ["PP01", "LPG01"]
    assert pd.isna(df.loc[pd.Timestamp("2026-03-17"), "LPG01"])
    assert pd.isna(df.loc[pd.Timestamp("2026-03-16"), "PP01"])


def test_load_timeseries_from_excel_drops_duplicate_date_columns(tmp_path):
    workbook = tmp_path / "spot_like.xlsx"
    wb = Workbook()
    ws = wb.active
    ws.title = "spot_data_propylene_industry"

    rows = [
        ["钢联数据", "钢联数据", "钢联数据", "钢联数据"],
        ["指标名称", "环氧丙烷：市场价：山东（日）", "指标名称", "丙烯：市场价：山东（日）"],
        ["频度", "日", "频度", "日"],
        ["指标描述", "", "指标描述", ""],
        [pd.Timestamp("2026-04-09"), 7000, pd.Timestamp("2026-04-09"), 6600],
        [pd.Timestamp("2026-04-08"), 6950, pd.Timestamp("2026-04-08"), 6550],
    ]
    for row in rows:
        ws.append(row)
    wb.save(workbook)

    df = load_timeseries_from_excel(
        workbook,
        "spot_data_propylene_industry",
        date_column="指标名称",
        header_rows=[0, 1, 2, 3],
        column_name_row=1,
    )

    assert list(df.columns) == ["环氧丙烷：市场价：山东（日）", "丙烯：市场价：山东（日）"]
    assert df.loc[pd.Timestamp("2026-04-09"), "环氧丙烷：市场价：山东（日）"] == 7000


def test_spot_loader_retains_source_quote_definition_notes(tmp_path):
    workbook = tmp_path / "quote_notes.xlsx"
    wb = Workbook()
    ws = wb.active
    ws.title = "spot"
    for row in [
        ["钢联数据", "钢联数据", "钢联数据"],
        ["指标名称", "纯苯：市场价：山东（日）", "软泡聚醚：散水：市场价：山东（日）"],
        ["频度", "日", "日"],
        ["指标描述", "厂提现汇；2026-08-31前为自提价", "厂提现汇；2026-07-20前为出厂现汇价"],
        [pd.Timestamp("2026-09-30"), 10046, 11300],
    ]:
        ws.append(row)
    wb.save(workbook)

    result = load_timeseries_from_excel(workbook, "spot", "指标名称", [0, 1, 2, 3], 1)

    assert result.attrs["column_notes"] == {
        "纯苯：市场价：山东（日）": "厂提现汇；2026-08-31前为自提价",
        "软泡聚醚：散水：市场价：山东（日）": "厂提现汇；2026-07-20前为出厂现汇价",
    }


def test_horizontal_exports_join_on_own_dates_with_different_calendars_and_lengths(tmp_path):
    workbook = tmp_path / "independent_calendars.xlsx"
    rows = [
        ["钢联数据", "钢联数据", "钢联数据", "钢联数据"],
        ["指标名称", "报价", "指标名称", "报价"],
        ["频度", "日", "频度", "日"],
        ["指标描述", "第一块口径", "指标描述", "第二块口径"],
        [pd.Timestamp("2026-11-06"), 100, pd.Timestamp("2026-11-06"), 200],
        [pd.Timestamp("2026-11-04"), 0, pd.Timestamp("2026-11-05"), 210],
        [None, None, pd.Timestamp("2026-11-04"), None],
        [None, None, pd.Timestamp("2026-11-03"), 230],
    ]
    pd.DataFrame(rows).to_excel(workbook, sheet_name="spot", header=False, index=False)

    result = load_timeseries_from_excel(workbook, "spot", "指标名称", [0, 1, 2, 3], 1)

    expected = pd.DataFrame(
        {"报价": [None, 0.0, None, 100.0], "报价__2": [230.0, None, 210.0, 200.0]},
        index=pd.DatetimeIndex(["2026-11-03", "2026-11-04", "2026-11-05", "2026-11-06"], name="指标名称"),
    )
    pd.testing.assert_frame_equal(result, expected)
    assert result.attrs["column_notes"] == {"报价": "第一块口径", "报价__2": "第二块口径"}


def test_powder_extra_metadata_rows_do_not_shift_quotes_or_become_prices(tmp_path):
    workbook = tmp_path / "powder_metadata.xlsx"
    powder = "PP粉：45：出厂价：华东地区：卫星石化（日）"
    rows = [
        ["钢联数据", "钢联数据", "钢联数据", None],
        ["指标名称", "丙烯", "指标名称", powder],
        ["频度", "日", "单位", "元/吨"],
        ["指标描述", "厂提现汇", "指标编码", "ID00398645"],
        [pd.Timestamp("2026-11-06"), 11585, "频度", "日"],
        [pd.Timestamp("2026-11-05"), 11500, "更新时间", pd.Timestamp("2026-11-06 11:06")],
        [pd.Timestamp("2026-11-04"), 11495, pd.Timestamp("2026-11-06"), 11500],
        [None, None, pd.Timestamp("2026-11-05"), 11700],
        [None, None, pd.Timestamp("2026-11-04"), 11850],
    ]
    pd.DataFrame(rows).to_excel(workbook, sheet_name="spot", header=False, index=False)

    result = load_timeseries_from_excel(workbook, "spot", "指标名称", [0, 1, 2, 3], 1)

    assert result[powder].to_dict() == {
        pd.Timestamp("2026-11-04"): 11850,
        pd.Timestamp("2026-11-05"): 11700,
        pd.Timestamp("2026-11-06"): 11500,
    }
    assert result.loc[pd.Timestamp("2026-11-06"), "丙烯"] == 11585
    assert result.index.is_unique
