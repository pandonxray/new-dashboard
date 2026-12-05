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
    "polyether_soft_shandong": ["软泡聚醚：散水：市场价：山东（日）", "软泡聚醚：市场价：山东（日）"],
    "acrylic_acid_shandong": ["丙烯酸：普通级：市场价：华北地区（日）"],
    "acrylonitrile_shandong": ["丙烯腈：市场价：山东（日）"],
    "ammonia_shandong": ["合成氨：市场价：山东（日）", "合成氨：自提价：山东（日）"],
    "butanol_shandong": ["正丁醇：市场价：山东（日）", "正丁醇：市场价：华北地区（日）"],
    "octanol_shandong": ["辛醇：市场价：山东（日）", "辛醇：市场价：华北地区（日）"],
    "phenol_shandong": ["苯酚：市场价：山东（日）"],
    "acetone_shandong": ["丙酮：市场价：山东（日）"],
    "benzene_shandong": ["纯苯：市场价：山东（日）", "纯苯：自提价：山东（日）"],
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
        "(粉料取价-50) - (山东丙烯+100) - 300；山东其他厂家缺价时回退卫星石化，排除青岛石化",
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
        "(粉料取价 - 50) - 300 - 100；山东其他厂家缺价时回退卫星石化，排除青岛石化",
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

NORMALIZED_NETBACK = "综合净回值（七项归一）"


def _resolve_first_available(frame: pd.DataFrame, candidates: list[str]) -> tuple[pd.Series, str | None]:
    for name in candidates:
        if name in frame.columns:
            series = pd.to_numeric(frame[name], errors="coerce")
            if series.notna().any():
                return series, name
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
        if "青岛石化" in column_name:
            continue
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
                        "排除青岛石化；“停-”列在其有历史数据的日期仍参与计算；当日全部缺失时为 NA。"
                    ),
                }
            )

        region_metric = POWDER_REGION_METRICS[region]
        if grade_metrics:
            result[region_metric] = result[grade_metrics].min(axis=1)
            grade_text = "、".join(metric.rsplit("牌号", 1)[-1] for metric in grade_metrics)
            note = f"排除青岛石化；覆盖牌号：{grade_text}；当日全部牌号均无报价时为 NA。"
        else:
            result[region_metric] = pd.Series(float("nan"), index=spot_df.index)
            note = f"排除青岛石化后未找到{region}PP粉料报价列，当前全部日期显示 NA。"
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
    alias_sources: dict[str, str] = {}
    column_notes = spot_df.attrs.get("column_notes", {})

    for alias, candidates in RAW_ALIAS_MAP.items():
        series, source_name = _resolve_first_available(spot_df, candidates)
        alias_df[alias] = series
        if source_name:
            alias_sources[alias] = source_name
        metadata_rows.append(
            {
                "metric": alias,
                "category": "原始映射",
                "formula": source_name or "未找到对应列",
                "note": str(column_notes.get(source_name, "")) if source_name else "原始列缺失，当前以 NaN 处理",
            }
        )

    powder_prices, powder_meta = build_pp_powder_price_dashboard(spot_df)
    shandong_powder = powder_prices[POWDER_REGION_METRICS["山东"]]
    satellite_columns = [
        str(column) for column in spot_df.columns
        if POWDER_COLUMN_PATTERN.match(str(column)) and "：卫星石化（日）" in str(column)
    ]
    satellite_powder = spot_df[satellite_columns].apply(pd.to_numeric, errors="coerce").min(axis=1)
    alias_df["powder_proxy_shandong"] = shandong_powder.combine_first(satellite_powder)
    powder_rule = "粉料取价排除青岛石化；优先山东其他厂家当日最低价，山东全部缺价时使用卫星石化同日最低价；均缺失时为NA，不沿用旧价。"
    powder_fields = [
        str(column) for column in spot_df.columns
        if POWDER_COLUMN_PATTERN.match(str(column)) and "青岛石化" not in str(column)
        and ("：山东：" in str(column) or str(column) in satellite_columns)
    ]
    powder_warning = ""
    valid_powder = alias_df["powder_proxy_shandong"].dropna()
    if not valid_powder.empty:
        latest_powder_date = valid_powder.index.max()
        if pd.isna(shandong_powder.loc[latest_powder_date]):
            powder_warning = (
                f"{latest_powder_date.date().isoformat()} 山东其他厂家粉料报价全部缺失，"
                f"回退使用卫星石化同日报价 {valid_powder.loc[latest_powder_date]:,.0f} 元/吨（排除青岛石化）。"
            )
    metadata_rows.extend(powder_meta.to_dict("records"))
    metadata_rows.append(
        {
            "metric": "powder_proxy_shandong",
            "category": "原始映射",
            "formula": "山东其他厂家当日最低价；缺失时回退卫星石化同日报价",
            "note": powder_rule,
            "source_notes": powder_rule,
            "input_fields": "；".join(powder_fields),
            "quality_warning": powder_warning,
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
        formula_fields = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", metric.formula))
        dependencies = [alias for alias in RAW_ALIAS_MAP if alias in formula_fields]
        input_fields = [alias_sources[alias] for alias in dependencies if alias in alias_sources]
        source_notes = "；".join(f"{name}：{column_notes[name]}" for name in input_fields if column_notes.get(name))
        missing_inputs = [RAW_ALIAS_MAP[alias][0] for alias in dependencies if alias_df[alias].isna().all()]
        if "powder_proxy_shandong" in formula_fields:
            input_fields.extend(powder_fields)
            source_notes = "；".join(text for text in (source_notes, powder_rule) if text)
            if alias_df["powder_proxy_shandong"].isna().all():
                missing_inputs.append("山东其他厂家及卫星石化粉料报价")
        quality_warning = "原始输入缺失：" + "、".join(missing_inputs) if missing_inputs else ""
        if "powder_proxy_shandong" in formula_fields:
            quality_warning = "；".join(text for text in (quality_warning, powder_warning) if text)
        metadata_rows.append(
            {
                "metric": metric.name,
                "category": metric.category,
                "formula": metric.formula,
                "note": "；".join(text for text in (metric.note, source_notes, quality_warning) if text),
                "source_notes": source_notes,
                "input_fields": "；".join(input_fields),
                "quality_warning": quality_warning,
            }
        )

    composite_profit_frame = pd.DataFrame(index=result.index)
    for metric_name in PROFIT_WEIGHTS:
        if metric_name == "环氧氯丙烷":
            composite_profit_frame[metric_name] = alias_df["ech_shandong"]
        else:
            composite_profit_frame[metric_name] = result[metric_name]
    # Keep the seven core industries comparable across dates. ECH is optional;
    # missing a core component must not change the composition of the index.
    required_profit_components = [name for name in PROFIT_WEIGHTS if name != "环氧氯丙烷"]
    complete_profit = composite_profit_frame[required_profit_components].notna().all(axis=1)
    result["下游综合利润"] = _weighted_sum_renormalized(composite_profit_frame, PROFIT_WEIGHTS).where(complete_profit)

    composite_netback_frame = pd.DataFrame(index=result.index)
    for metric_name in NETBACK_WEIGHTS:
        composite_netback_frame[metric_name] = result[metric_name]
    result["综合净回值"] = _weighted_sum_strict(composite_netback_frame, NETBACK_WEIGHTS)
    netback_coverage = sum(NETBACK_WEIGHTS.values())
    result[NORMALIZED_NETBACK] = result["综合净回值"] / netback_coverage

    source_reference = spot_df.dropna(how="all").index.max() if not spot_df.empty else pd.NaT
    profit_warning = ""
    valid_profit = result["下游综合利润"].dropna()
    if pd.notna(source_reference):
        missing_components = [name for name in required_profit_components if pd.isna(composite_profit_frame.loc[source_reference, name])]
        if missing_components:
            cutoff_note = (
                f"图表截至最近完整观察日 {valid_profit.index.max().date().isoformat()}。"
                if not valid_profit.empty else "暂无七项利润同日有效的样本。"
            )
            profit_warning = (
                f"{source_reference.date().isoformat()} 综合利润缺失：{'、'.join(missing_components)}；"
                f"七项主要利润须同日有效，缺失日不计算、不前向填充；{cutoff_note}"
            )

    netback_warning = ""
    if pd.notna(source_reference):
        missing_components = [name for name in NETBACK_WEIGHTS if pd.isna(composite_netback_frame.loc[source_reference, name])]
        if missing_components:
            netback_warning = (
                f"{source_reference.date().isoformat()} 综合净回值缺失：{'、'.join(missing_components)}；"
                "该日不计算，图表与快照使用最近有效观察日并标明日期。"
            )

    metadata_rows.append(
        {
            "metric": "下游综合利润",
            "category": "综合",
            "formula": "七项主要利润须同日有效，按给定权重归一化汇总；环氧氯丙烷有值时以0.0089241权重参与，无值时暂不要求；主要利润缺失日不计算",
            "note": "；".join(text for text in (profit_warning, powder_rule) if text),
            "source_notes": powder_rule,
            "quality_warning": "；".join(text for text in (profit_warning, powder_warning) if text),
        }
    )
    metadata_rows.append(
        {
            "metric": "综合净回值",
            "category": "综合",
            "formula": f"七项净回值按原始权重直接加总（合计 {netback_coverage:.5%}）；任一项缺失时该日不计算",
            "note": "；".join(text for text in (netback_warning, powder_rule) if text),
            "source_notes": powder_rule,
            "quality_warning": "；".join(text for text in (netback_warning, powder_warning) if text),
        }
    )

    metadata_rows.append({
        **metadata_rows[-1],
        "metric": NORMALIZED_NETBACK,
        "formula": f"同日原权重综合净回值 ÷ {netback_coverage:.7f}；七项均有有效报价时计算",
    })
    metadata = pd.DataFrame(metadata_rows).fillna("")
    result = result.sort_index()
    result.attrs["metric_metadata"] = {str(row["metric"]): row for row in metadata.to_dict("records")}
    return result, metadata
