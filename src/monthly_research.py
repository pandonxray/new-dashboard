"""Monthly market and position series shared by the dashboard and the read-only MCP."""

import re

import pandas as pd

from .metric_metadata import resolve_metric_metadata
from .portfolio_engine import POLYMER_MOPJ_CATEGORY, build_portfolios, polymer_mopj_strategies

MONTHS = [f"{i:02d}" for i in range(1, 13)]
SNAPSHOTS = ("最新", "1 有价日前", "3 有价日前", "1 周前", "2 周前", "1 个月前", "3 个月前")
L_MINUS_PP = "L − PP"


STRUCTURE_VIEWS = {"rolling": "滚动月份", "fixed": "固定交割月"}


def delivery_axis(months, anchor, view="rolling"):
    """Order fixed-month observations against one anchor, including adjacent spread pairs."""
    if view not in STRUCTURE_VIEWS:
        raise ValueError("structure_view must be rolling or fixed")
    rows = []
    for key in months:
        first_month = int(str(key).split("−")[0])
        offset = (first_month - anchor.month) % 12
        rows.append({"month": key, "offset": offset, "relative_month": "M" if offset == 0 else f"M+{offset}"})
    return sorted(rows, key=lambda row: row["offset"] if view == "rolling" else str(row["month"]))


def market_families(sources):
    families = {}
    for source in ("wind", "manual"):
        for column in sources.get(source, ()):
            match = re.fullmatch(r"([A-Za-z]+)(0[1-9]|1[0-2])", str(column))
            if match:
                product, month = match.groups()
                families.setdefault((source, product), {})[month] = column
    return families


def market_months(sources, source, product):
    mapping = market_families(sources)[source, product]
    return sources[source][list(mapping.values())].rename(columns={v: k for k, v in mapping.items()}).sort_index(axis=1)


def strategy_month(name):
    months = set(re.findall(r"(?<!\d)(0[1-9]|1[0-2])(?!\d)", str(name)))
    return next(iter(months)) if len(months) == 1 else None


def position_months(sources, portfolios, strategies, category, weight=50, fx="USDCHY"):
    """Return monthly observations, unit and exact per-month formulas."""
    if category == L_MINUS_PP:
        families = market_families(sources)
        if ("wind", "L") not in families or ("wind", "PP") not in families:
            return pd.DataFrame(), "元/吨", {}
        left = market_months(sources, "wind", "L")
        right = market_months(sources, "wind", "PP")
        common = left.columns.intersection(right.columns)
        return left[common] - right[common], "元/吨", {m: f"L{m} − PP{m}" for m in common}
    if category == POLYMER_MOPJ_CATEGORY:
        selected = polymer_mopj_strategies(weight, fx)
        if weight != 50:
            domestic = sources.get("wind", pd.DataFrame())
            manual = sources.get("manual", pd.DataFrame())
            legs = domestic.combine_first(manual)
            portfolios = build_portfolios(legs, selected)
    elif "Category" in strategies:
        selected = strategies[strategies["Category"] == category]
    else:
        return pd.DataFrame(), "", {}
    mapping, formulas = {}, {}
    for row in selected.itertuples():
        month = strategy_month(row.StrategyName)
        if month and month not in mapping and row.StrategyName in portfolios:
            mapping[month] = row.StrategyName
            formulas[month] = row.Formula
    if not mapping:
        return pd.DataFrame(), "", {}
    unit = resolve_metric_metadata("portfolios", next(iter(mapping.values())))["unit"]
    frame = portfolios[list(mapping.values())].rename(columns={v: k for k, v in mapping.items()})
    return frame.sort_index(axis=1), unit, formulas


def month_spread(frame, first, second):
    if first == second or first not in frame or second not in frame:
        raise ValueError("请选择两个不同且有数据列的交割月")
    return frame[first] - frame[second]


def adjacent_spreads(frame):
    result = {}
    for i, month in enumerate(MONTHS):
        following = MONTHS[(i + 1) % 12]
        if month in frame and following in frame:
            result[f"{month}−{following}"] = month_spread(frame, month, following)
    return pd.DataFrame(result, index=frame.index)


def curve_snapshots(frame, cutoff):
    """Each row uses one observed date across months. Never backfill missing legs."""
    available = frame.sort_index().loc[:pd.Timestamp(cutoff)].dropna(how="all")
    samples = {}
    if available.empty:
        return samples
    dates = available.index
    latest = dates[-1]
    targets = [latest, *(dates[-n-1] if len(dates) > n else None for n in (1, 3)),
               latest - pd.Timedelta(weeks=1), latest - pd.Timedelta(weeks=2), latest - pd.DateOffset(months=1),
               latest - pd.DateOffset(months=3)]
    for label, target in zip(SNAPSHOTS, targets):
        if target is None:
            continue
        pos = dates.searchsorted(target, side="right") - 1
        if pos >= 0:
            samples[label] = (dates[pos], available.iloc[pos])
    return samples
