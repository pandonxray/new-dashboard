from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from .basis_engine import build_basis_tables
from .data_loader import load_timeseries_from_excel
from .industry_engine import build_propylene_profit_dashboard
from .portfolio_engine import build_portfolios, polymer_mopj_strategies
from .utils import load_yaml


SOURCE_LABELS = {
    "wind": "Wind期货",
    "wind_continue": "连续/活跃合约",
    "manual": "Manual外盘",
    "spot": "现货产业链",
    "basis": "基差",
    "downstream": "下游衍生指标",
}


@dataclass(frozen=True)
class DashboardDataBundle:
    sources: dict[str, pd.DataFrame]
    portfolios: pd.DataFrame
    strategy_df: pd.DataFrame
    downstream_meta: pd.DataFrame
    basis_meta: pd.DataFrame
    basis_formula_df: pd.DataFrame


def merge_formula_inputs(wind_df, wind_continue_df, manual_df, spot_df, basis_formula_df):
    """Align all formula inputs on their observation dates, keeping each raw column once."""
    base_formula_cols = set(wind_df.columns) | set(wind_continue_df.columns) | set(manual_df.columns) | set(spot_df.columns)
    basis_helper_df = basis_formula_df.drop(
        columns=[column for column in basis_formula_df.columns if column in base_formula_cols],
        errors="ignore",
    )
    return (
        wind_df.join(wind_continue_df, how="outer")
        .join(manual_df, how="outer")
        .join(spot_df, how="outer")
        .join(basis_helper_df, how="outer")
        .sort_index()
    )


def load_dashboard_data(
    workbook_path: str | Path,
    app_config: dict[str, Any],
    project_root: str | Path,
) -> DashboardDataBundle:
    excel_cfg = app_config["excel"]
    workbook = Path(workbook_path)
    root = Path(project_root)

    wind_df = load_timeseries_from_excel(
        workbook,
        excel_cfg["data_sheet"],
        excel_cfg["date_column"],
        excel_cfg.get("header_rows", 0),
        excel_cfg.get("column_name_row", 0),
    )
    manual_df = load_timeseries_from_excel(
        workbook,
        excel_cfg["manual_sheet"],
        excel_cfg.get("manual_date_column", "price_date"),
        excel_cfg.get("manual_header_rows", 0),
        excel_cfg.get("manual_column_name_row", 0),
    )
    spot_df = load_timeseries_from_excel(
        workbook,
        excel_cfg["spot_sheet"],
        excel_cfg.get("spot_date_column", "指标名称"),
        excel_cfg.get("spot_header_rows", [0, 1, 2, 3]),
        excel_cfg.get("spot_column_name_row", 1),
    )
    wind_continue_df = load_timeseries_from_excel(
        workbook,
        excel_cfg.get("wind_continue_sheet", "wind_continue"),
        excel_cfg["date_column"],
        excel_cfg.get("header_rows", 0),
        excel_cfg.get("column_name_row", 0),
    )

    downstream_df, downstream_meta = build_propylene_profit_dashboard(spot_df)
    basis_formula_df, basis_display_df, basis_meta = build_basis_tables(
        wind_df,
        wind_continue_df,
        manual_df,
        spot_df,
        fx_column=excel_cfg.get("fx_column", "USDCHY"),
    )
    merged_for_formula = merge_formula_inputs(wind_df, wind_continue_df, manual_df, spot_df, basis_formula_df)

    strategy_cfg = load_yaml(root / "config" / "strategy.yaml")
    strategy_df = pd.DataFrame(strategy_cfg.get("strategies", []))
    strategy_df = strategy_df.rename(columns={
        "name": "StrategyName", "formula": "Formula", "enabled": "Enabled",
        "category": "Category", "notes": "Notes",
    })
    polymer_rows = polymer_mopj_strategies(fx_column=excel_cfg.get("fx_column", "USDCHY"))
    strategy_df = pd.concat([strategy_df, polymer_rows], ignore_index=True)
    portfolios = build_portfolios(merged_for_formula, strategy_df)

    return DashboardDataBundle(
        sources={
            "wind": wind_df,
            "wind_continue": wind_continue_df,
            "manual": manual_df,
            "spot": spot_df,
            "basis": basis_display_df,
            "downstream": downstream_df,
        },
        portfolios=portfolios,
        strategy_df=strategy_df,
        downstream_meta=downstream_meta,
        basis_meta=basis_meta,
        basis_formula_df=basis_formula_df,
    )


def series_groups(
    source_key: str,
    columns: list[str],
    downstream_meta: pd.DataFrame | None = None,
) -> dict[str, list[str]]:
    """Return the same first/second-level grouping currently used by the dashboard."""
    if source_key == "downstream" and downstream_meta is not None and not downstream_meta.empty:
        grouped: dict[str, list[str]] = {}
        meta = downstream_meta[downstream_meta["metric"].isin(columns)]
        for _, row in meta.iterrows():
            category = str(row["category"])
            if category == "原始映射":
                continue
            grouped.setdefault(category, []).append(str(row["metric"]))
        return {group: sorted(items) for group, items in grouped.items()}

    if source_key == "spot":
        rules = {
            "PO链": ["环氧丙烷", "液氯", "双氧水", "聚醚"],
            "丙烯下游": ["丙烯酸", "丙烯腈", "正丁醇", "辛醇", "合成氨", "苯酚", "丙酮", "纯苯", "丙烯"],
            "甲醇链": ["甲醇"],
            "乙烯与汇率": ["乙烯", "汇率"],
            "PP拉丝": ["PP：拉丝"],
        }
        grouped = {name: [] for name in rules}
        grouped["PP粉料 · 山东"] = []
        grouped["PP粉料 · 华东"] = []
        grouped["其他"] = []
        for column in columns:
            if "PP粉" in column:
                region_group = "PP粉料 · 华东" if "华东" in column else "PP粉料 · 山东"
                grouped[region_group].append(column)
                continue
            placed = False
            for group, keywords in rules.items():
                if any(keyword in column for keyword in keywords):
                    grouped[group].append(column)
                    placed = True
                    break
            if not placed:
                grouped["其他"].append(column)
        return {group: sorted(items) for group, items in grouped.items() if items}

    if source_key == "basis":
        rules = {
            "PP基差": ["PP_basis_"],
            "丙烯基差": ["PL_basis_"],
            "MA基差": ["MA_basis_"],
        }
        grouped = {name: [] for name in rules}
        grouped["其他"] = []
        for column in columns:
            placed = False
            for group, keywords in rules.items():
                if any(keyword in column for keyword in keywords):
                    grouped[group].append(column)
                    placed = True
                    break
            if not placed:
                grouped["其他"].append(column)
        return {group: sorted(items) for group, items in grouped.items() if items}

    if source_key == "manual":
        rules = [
            ("丙烷现货与区域", ["AFEI", "MB Spot"]),
            ("丙烷运费/套利成本", ["USGC terminal", "Ras Tanura-Chiba", "Houston-Chiba"]),
            ("石脑油现货与贴水", ["Naphtha MOPJ strip", "Naphtha C+F Japan"]),
            ("丙烷纸货曲线", ["FEI", "CP", "MB"]),
            ("石脑油纸货曲线", ["NAP", "MOPJ"]),
            ("外盘丙烯", ["ICIS"]),
        ]
        grouped = {name: [] for name, _ in rules}
        grouped["其他"] = []
        for column in columns:
            placed = False
            for group, keywords in rules:
                if any(keyword in column for keyword in keywords):
                    grouped[group].append(column)
                    placed = True
                    break
            if not placed:
                grouped["其他"].append(column)
        return {group: sorted(items) for group, items in grouped.items() if items}

    grouped: dict[str, list[str]] = {}
    for column in columns:
        match = re.match(r"([A-Za-z]+)", column)
        prefix = match.group(1) if match else "Other"
        grouped.setdefault(prefix, []).append(column)
    return {group: sorted(items) for group, items in sorted(grouped.items())}
