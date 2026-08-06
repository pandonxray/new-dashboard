from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd

from .formula_engine import evaluate_formula


@dataclass(frozen=True)
class IndustryMetric:
    name: str
    category: str
    formula: str
    note: str = ""


RAW_ALIAS_MAP: dict[str, list[str]] = {
    "po_shandong": ["环氧丙烷：市场价：山东（日）"],
    "propylene_shandong": ["丙烯：市场价：山东（日）", "山东丙烯"],
    "chlorine_shandong": ["液氯：市场价：山东（日）"],
    "h2o2_shandong": ["双氧水：50%：市场价：山东（日）"],
    "polyether_soft_shandong": ["软泡聚醚：市场价：山东（日）"],
    "acrylic_acid_shandong": ["丙烯酸：普通级：市场价：华北地区（日）"],
    "acrylonitrile_shandong": ["丙烯腈：市场价：山东（日）"],
    "ammonia_shandong": ["合成氨：自提价：山东（日）"],
    "butanol_shandong": ["正丁醇：市场价：华北地区（日）"],
    "octanol_shandong": ["辛醇：市场价：华北地区（日）"],
    "phenol_shandong": ["苯酚：市场价：山东（日）"],
    "acetone_shandong": ["丙酮：市场价：山东（日）"],
    "benzene_shandong": ["纯苯：自提价：山东（日）"],
    "ech_shandong": ["环氧氯丙烷", "环氧氯丙烷：市场价：山东（日）"],
}

POWDER_COLUMN_PATTERN = re.compile(
    r"^(?:停-)?PP粉：(?P<grade>[^：]+)：[^：]+：(?P<region>山东|华东地区|华东)："
)
POWDER_GRADE_ALIASES = {"045": "45"}
POWDER_REGION_METRICS = {
    "山东": "PP粉料价格 · 山东 · 区域最低",
    "华东": "PP粉料价格 · 华东 · 区域最低",
}

PROFIT_METRICS: list[IndustryMetric] = [
    IndustryMetric(
        "PO利润-氯醇法",
        "利润",
        "po_shandong - 0.85 * (propylene_shandong + 100) - 1.4 * (chlorine_shandong + 100) - chlorohydrin_fee",
        "山东PO - 0.85×(山东丙烯+100) - 1.4×(山东液氯+100) - 氯醇法加工费",
    ),
    IndustryMetric(
        "HPPO利润",
        "利润",
        "po_shandong - 0.8 * (propylene_shandong + 100) - 1.4 * h2o2_shandong - hppo_fee",
        "山东PO - 0.8×(山东丙烯+100) - 1.4×山东双氧水 - 1800",
    ),
    IndustryMetric(
        "软泡聚醚-PO价差",
        "利润",
        "polyether_soft_shandong - po_shandong",
        "山东软泡聚醚 - 山东PO",
    ),
    IndustryMetric(
        "丙烯酸利润",
        "利润",
        "acrylic_acid_shandong - 0.71 * (propylene_shandong + 100) - acrylic_fee",
        "山东丙烯酸 - 0.71×(山东丙烯+100) - 1800",
    ),
    IndustryMetric(
        "丙烯腈利润",
        "利润",
        "acrylonitrile_shandong - 1.05 * (propylene_shandong + 100) - 0.5 * ammonia_shandong - acrylonitrile_fee",
        "山东丙烯腈 - 1.05×(山东丙烯+100) - 0.5×山东合成氨 - 1500",
    ),
    IndustryMetric(
        "丁醇利润",
        "利润",
        "butanol_shandong - 0.62 * (propylene_shandong + 100) - butanol_fee",
        "山东丁醇 - 0.62×(山东丙烯+100) - 1800",
    ),
    IndustryMetric(
        "辛醇利润",
        "利润",
        "octanol_shandong - 0.72 * (propylene_shandong + 100) - octanol_fee",
        "山东辛醇 - 0.72×(山东丙烯+100) - 2300",
    ),
    IndustryMetric(
        "酚酮综合利润",
        "利润",
        "(phenol_shandong + acetone_shandong * 0.6) - (benzene_shandong * 0.92 + 0.505 * (propylene_shandong + 100) + phenol_acetone_fee)",
        "(山东苯酚×1 + 山东丙酮×0.6) - (山东纯苯×0.92 + 0.505×(山东丙烯+100) + 1500)",
    ),
    IndustryMetric(
        "粉料利润",
        "利润",
        "(powder_proxy_shandong - 50) - (propylene_shandong + 100) - powder_fee",
        "(山东粉料-50) - (山东丙烯+100) - 300",
    ),
]

NETBACK_METRICS: list[IndustryMetric] = [
    IndustryMetric(
        "氯醇法-PO净回值",
        "净回值",
        "(po_shandong - 1.4 * (chlorine_shandong + 100) - chlorohydrin_fee) / 0.85 - 100",
        "(山东PO - 1.4×(山东液氯+100) - 氯醇法加工费) / 0.85 - 100",
    ),
    IndustryMetric(
        "丙烯酸净回值",
        "净回值",
        "(acrylic_acid_shandong - acrylic_fee) / 0.71 - 100",
        "(山东丙烯酸 - 1800) / 0.71 - 100",
    ),
    IndustryMetric(
        "丙烯腈净回值",
        "净回值",
        "(acrylonitrile_shandong - 0.5 * ammonia_shandong - acrylonitrile_fee) / 1.05 - 100",
        "(山东丙烯腈 - 0.5×山东合成氨 - 1500) / 1.05 - 100",
    ),
    IndustryMetric(
        "丁醇净回值",
        "净回值",
        "(butanol_shandong - butanol_fee) / 0.62 - 100",
        "(山东丁醇 - 1800) / 0.62 - 100",
    ),
    IndustryMetric(
        "辛醇净回值",
        "净回值",
        "(octanol_shandong - octanol_fee) / 0.72 - 100",
        "(山东辛醇 - 2300) / 0.72 - 100",
    ),
    IndustryMetric(
        "酚酮净回值",
        "净回值",
        "((phenol_shandong + 0.6 * acetone_shandong) - 0.92 * benzene_shandong - phenol_acetone_fee) / 0.505 - 100",
        "((山东苯酚 + 0.6×山东丙酮) - 0.92×山东纯苯 - 1500) / 0.505 - 100",
    ),
    IndustryMetric(
        "粉料净回值",
        "净回值",
        "(powder_proxy_shandong - 50) - powder_fee - 100",
        "(山东粉料 - 50) - 300 - 100",
    ),
]

PROFIT_WEIGHTS = {
    "PO利润-氯醇法": 0.2165754,
    "丙烯酸利润": 0.1008041,
    "丙烯腈利润": 0.2109155,
    "丁醇利润": 0.0593774,
    "辛醇利润": 0.0823884,
    "酚酮综合利润": 0.0474092,
    "粉料利润": 0.2693376,
    "环氧氯丙烷": 0.0089241,
}

NETBACK_WEIGHTS = {
    "氯醇法-PO净回值": 0.2165754,
    "丙烯酸净回值": 0.1008041,
    "丙烯腈净回值": 0.2109155,
    "丁醇净回值": 0.0593774,
    "辛醇净回值": 0.0823884,
    "酚酮净回值": 0.0474092,
    "粉料净回值": 0.2693376,
}


def _resolve_first_available(frame: pd.DataFrame, candidates: list[str]) -> tuple[pd.Series, str | None]:
    for name in candidates:
        if name in frame.columns:
            return pd.to_numeric(frame[name], errors="coerce"), name
    return pd.Series(float("nan"), index=frame.index), None


def _powder_grade_sort_key(grade: str) -> tuple[int, float | str, str]:
    try:
        return 0, float(grade), grade
    except ValueError:
        return 1, grade, grade


def build_pp_powder_price_dashboard(spot_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    grouped_columns: dict[str, dict[str, list[str]]] = {"山东": {}, "华东": {}}
    for column in spot_df.columns:
        column_name = re.sub(r"__\d+$", "", str(column)).strip()
        match = POWDER_COLUMN_PATTERN.match(column_name)
        if match is None:
            continue

        region = "华东" if match.group("region") in {"华东", "华东地区"} else "山东"
        raw_grade = match.group("grade").strip()
        grade = POWDER_GRADE_ALIASES.get(raw_grade, raw_grade)
        grouped_columns[region].setdefault(grade, []).append(str(column))

    result = pd.DataFrame(index=spot_df.index)
    metadata_rows: list[dict[str, object]] = []
    for region in ["山东", "华东"]:
        grade_metrics: list[str] = []
        for grade in sorted(grouped_columns[region], key=_powder_grade_sort_key):
            source_columns = grouped_columns[region][grade]
            metric_name = f"PP粉料价格 · {region} · 牌号{grade}"
            result[metric_name] = spot_df[source_columns].apply(pd.to_numeric, errors="coerce").min(axis=1)
            grade_metrics.append(metric_name)

            alias_note = "045 与 45 已合并为同一牌号；" if grade == "45" else ""
            metadata_rows.append(
                {
                    "metric": metric_name,
                    "category": "粉料价格",
                    "formula": f"{region}牌号{grade}当日有效厂家报价的最低值",
                    "note": (
                        f"{alias_note}共汇总 {len(source_columns)} 条报价序列；"
                        "“停-”列在其有历史数据的日期仍参与计算；当日全部缺失时为 NA。"
                    ),
                }
            )

        region_metric = POWDER_REGION_METRICS[region]
        if grade_metrics:
            result[region_metric] = result[grade_metrics].min(axis=1)
            grade_text = "、".join(metric.rsplit("牌号", 1)[-1] for metric in grade_metrics)
            note = f"覆盖牌号：{grade_text}；当日全部牌号均无报价时为 NA。"
        else:
            result[region_metric] = pd.Series(float("nan"), index=spot_df.index)
            note = f"未找到{region}PP粉料报价列，当前全部日期显示 NA。"
        metadata_rows.append(
            {
                "metric": region_metric,
                "category": "粉料价格",
                "formula": f"{region}全部牌号当日有效粉料价格的最低值",
                "note": note,
            }
        )

    return result, pd.DataFrame(metadata_rows)


def _weighted_sum_strict(frame: pd.DataFrame, weights: dict[str, float]) -> pd.Series:
    weighted = pd.DataFrame(index=frame.index)
    for column, weight in weights.items():
        weighted[column] = frame[column] * weight
    return weighted.sum(axis=1, min_count=len(weights))


def _weighted_sum_renormalized(frame: pd.DataFrame, weights: dict[str, float]) -> pd.Series:
    weighted = pd.DataFrame(index=frame.index)
    available_weight = pd.Series(0.0, index=frame.index)
    for column, weight in weights.items():
        value = frame[column]
        weighted[column] = value * weight
        available_weight = available_weight + value.notna().astype(float) * weight

    total = weighted.sum(axis=1, min_count=1)
    return total.where(available_weight > 0) / available_weight.where(available_weight > 0)


def build_propylene_profit_dashboard(spot_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    alias_df = pd.DataFrame(index=spot_df.index)
    metadata_rows: list[dict[str, object]] = []

    for alias, candidates in RAW_ALIAS_MAP.items():
        series, source_name = _resolve_first_available(spot_df, candidates)
        alias_df[alias] = series
        metadata_rows.append(
            {
                "metric": alias,
                "category": "原始映射",
                "formula": source_name or "未找到对应列",
                "note": "" if source_name else "原始列缺失，当前以 NaN 处理",
            }
        )

    powder_prices, powder_meta = build_pp_powder_price_dashboard(spot_df)
    alias_df["powder_proxy_shandong"] = powder_prices[POWDER_REGION_METRICS["山东"]]
    metadata_rows.extend(powder_meta.to_dict("records"))
    metadata_rows.append(
        {
            "metric": "powder_proxy_shandong",
            "category": "原始映射",
            "formula": POWDER_REGION_METRICS["山东"],
            "note": "粉料利润和粉料净回值统一使用山东区域当日有效报价最低值。",
        }
    )

    constants = {
        "chlorohydrin_fee": 1800.0,
        "hppo_fee": 1800.0,
        "acrylic_fee": 1800.0,
        "acrylonitrile_fee": 1500.0,
        "butanol_fee": 1800.0,
        "octanol_fee": 2300.0,
        "phenol_acetone_fee": 1500.0,
        "powder_fee": 300.0,
    }
    for name, value in constants.items():
        alias_df[name] = value

    result = powder_prices.copy()
    for metric in PROFIT_METRICS + NETBACK_METRICS:
        result[metric.name] = evaluate_formula(alias_df, metric.formula)
        metadata_rows.append(
            {"metric": metric.name, "category": metric.category, "formula": metric.formula, "note": metric.note}
        )

    composite_profit_frame = pd.DataFrame(index=result.index)
    for metric_name in PROFIT_WEIGHTS:
        if metric_name == "环氧氯丙烷":
            composite_profit_frame[metric_name] = alias_df["ech_shandong"]
        else:
            composite_profit_frame[metric_name] = result[metric_name]
    result["下游综合利润"] = _weighted_sum_renormalized(composite_profit_frame, PROFIT_WEIGHTS)

    composite_netback_frame = pd.DataFrame(index=result.index)
    for metric_name in NETBACK_WEIGHTS:
        composite_netback_frame[metric_name] = result[metric_name]
    result["综合净回值"] = _weighted_sum_strict(composite_netback_frame, NETBACK_WEIGHTS)

    ech_note = ""
    if alias_df["ech_shandong"].dropna().empty:
        ech_note = "工作簿中未找到环氧氯丙烷列；下游综合利润会对其余可用权重做归一化后再计算"

    metadata_rows.append(
        {
            "metric": "下游综合利润",
            "category": "综合",
            "formula": "按给定权重汇总利润项，并额外叠加 0.0089241×环氧氯丙烷；缺失项会按剩余可用权重归一化后计算",
            "note": ech_note,
        }
    )
    metadata_rows.append(
        {
            "metric": "综合净回值",
            "category": "综合",
            "formula": "按同样权重汇总各净回值（不含环氧氯丙烷净回值）；任一项缺失时该日不计算",
            "note": "",
        }
    )

    return result.sort_index(), pd.DataFrame(metadata_rows)
