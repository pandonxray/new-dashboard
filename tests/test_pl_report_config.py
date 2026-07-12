from pathlib import Path

import pandas as pd
import yaml

from src.chart_factory import _resolve_tenor_order
from src.portfolio_engine import build_portfolios


BASE_DIR = Path(__file__).resolve().parents[1]


def _load_yaml(name: str) -> dict:
    with (BASE_DIR / "config" / name).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def test_pl_monthly_spreads_cover_all_twelve_contract_months():
    config = _load_yaml("strategy.yaml")
    strategies = [item for item in config["strategies"] if item.get("category") == "PP-PL"]

    assert [item["name"] for item in strategies] == [f"PP_PL_{month:02d}_spread" for month in range(1, 13)]

    index = pd.to_datetime(["2026-07-10"])
    values = {f"PP{month:02d}": [7000 + month] for month in range(1, 13)}
    values.update({f"PL{month:02d}": [6000 + month] for month in range(1, 13)})
    source = pd.DataFrame(values, index=index)
    strategy_table = pd.DataFrame(strategies).rename(
        columns={"name": "StrategyName", "formula": "Formula", "enabled": "Enabled"}
    )

    result = build_portfolios(source, strategy_table)

    assert list(result.columns) == [f"PP_PL_{month:02d}_spread" for month in range(1, 13)]
    assert (result.iloc[0] == 1000).all()


def test_pl_report_charts_are_wired_to_weekly_and_daily_pages():
    config = _load_yaml("report_charts.yaml")

    curve = config["charts"]["pl_curve_snapshots"]
    assert curve["source"] == "wind"
    assert curve["curve_family"] == "PL"
    assert curve["tenor_count"] == 12

    weekly_sections = {section["id"]: section for section in config["weekly"]["sections"]}
    assert weekly_sections["propylene_futures"]["charts"] == [
        "pl_curve_snapshots",
        "pp_pl_structure",
        "pp_pl_main_month_seasonal",
    ]
    assert weekly_sections["propylene_basis"]["charts"] == [
        "propylene_basis_m_seasonal",
        "propylene_basis_m1_seasonal",
        "propylene_basis_m2_seasonal",
        "propylene_basis_structure",
    ]
    assert weekly_sections["downstream_margin_core"]["charts"] == [
        "downstream_profit_seasonal",
        "po_chlorohydrin_margin_seasonal",
        "hppo_margin_seasonal",
        "powder_margin_seasonal",
    ]

    daily_chart_ids = {
        chart_id
        for section in config["daily"]["sections"]
        for chart_id in section.get("charts", [])
    }
    assert {"pl_curve_snapshots", "pp_pl_structure"}.issubset(daily_chart_ids)


def test_rolling_structure_months_use_latest_data_date():
    order = _resolve_tenor_order(
        [f"{month:02d}" for month in range(1, 13)],
        tenor_mode="rolling_month",
        tenor_count=4,
        reference_date=pd.Timestamp("2026-12-30"),
    )

    assert order == ["12", "01", "02", "03"]
