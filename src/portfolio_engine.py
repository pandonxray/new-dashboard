from __future__ import annotations

import pandas as pd

from .formula_engine import evaluate_formula


POLYMER_MOPJ_CATEGORY = "L+PP-MOPJ"


def polymer_mopj_label(l_percent: int) -> str:
    return f"{POLYMER_MOPJ_CATEGORY}(L{l_percent}%+P{100 - l_percent}%)"


def polymer_mopj_strategies(l_percent: int = 50, fx_column: str = "USDCHY") -> pd.DataFrame:
    """One spread per delivery month, with both polymer weights expressed by mass."""
    if not isinstance(l_percent, int) or not 0 <= l_percent <= 100:
        raise ValueError("L 权重须为 0 至 100 的整数百分比")
    rows = []
    for month in range(1, 13):
        suffix = f"{month:02d}"
        terms = []
        components = []
        for product, percent in (("L", l_percent), ("PP", 100 - l_percent)):
            if percent:
                field = f"{product}{suffix}"
                terms.append(f"{percent / 100:g} * {field}")
                components.append({"key": field, "label": field, "expr": field})
        nap = f"NAP{suffix}"
        formula = f"{' + '.join(terms)} - {nap} * {fx_column}"
        components.extend([
            {"key": nap, "label": f"MOPJ {suffix}月", "expr": nap},
            {"key": fx_column, "label": fx_column, "expr": fx_column},
        ])
        rows.append({
            "StrategyName": f"L_PP_MOPJ_{suffix}",
            "Category": POLYMER_MOPJ_CATEGORY,
            "Formula": formula,
            "Enabled": True,
            "Notes": f"L {l_percent}% / PP {100 - l_percent}%，同交割月份。MOPJ 取 {nap}（美元/吨），按当日汇率折人民币；仅使用非零权重腿共同有报价的日期。",
            "decomposition": {"target_expr": formula, "components": components},
        })
    return pd.DataFrame(rows)


def build_portfolios(data: pd.DataFrame, strategy_df: pd.DataFrame) -> pd.DataFrame:
    series_by_name = {}
    enabled = strategy_df[strategy_df["Enabled"]]

    for _, row in enabled.iterrows():
        name = row["StrategyName"]
        formula = row["Formula"]
        series_by_name[name] = evaluate_formula(data, formula)

    return pd.DataFrame(series_by_name, index=data.index)
