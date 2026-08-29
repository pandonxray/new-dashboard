from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any, Mapping

import pandas as pd


_TOKEN = re.compile(r"[\u4e00-\u9fffA-Za-z_][\u4e00-\u9fffA-Za-z0-9_\/]*")
_IGNORED_TOKENS = {"and", "or", "DATE_INT"}
_FRAME_ORDER = (
    "wind",
    "wind_continue",
    "manual",
    "spot",
    "basis_formula",
    "basis",
    "downstream",
    "merged",
    "portfolios",
)
SOURCE_LABELS = {
    "wind": "Wind期货",
    "wind_continue": "连续/活跃合约",
    "manual": "Manual外盘",
    "spot": "现货产业链",
    "basis_formula": "基差引擎",
    "basis": "基差引擎",
    "downstream": "下游利润引擎",
    "merged": "合并数据",
    "portfolios": "预设组合",
    "derived": "派生计算",
}


@dataclass(frozen=True)
class FreshnessDiagnostic:
    metric: str
    source: str
    latest_date: str
    reference_date: str
    lag_days: int | None
    missing_business_days: int
    missing_date_range: str
    missing_inputs: tuple[str, ...]
    dependency_latest: Mapping[str, str]
    dependency_sources: Mapping[str, str]
    reason: str
    status: str
    formula: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _numeric_series(series: pd.Series | None) -> pd.Series:
    if series is None:
        return pd.Series(dtype=float)
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if clean.empty:
        return clean
    if not isinstance(clean.index, pd.DatetimeIndex):
        clean.index = pd.to_datetime(clean.index, errors="coerce")
        clean = clean[clean.index.notna()]
    return clean.sort_index()


def latest_reference_date(frames: Mapping[str, pd.DataFrame]) -> pd.Timestamp | None:
    latest_dates: list[pd.Timestamp] = []
    for source in _FRAME_ORDER:
        if source in {"merged", "portfolios"}:
            continue
        frame = frames.get(source)
        if frame is None or frame.empty or not isinstance(frame.index, pd.DatetimeIndex):
            continue
        populated = frame.dropna(how="all")
        if not populated.empty:
            latest_dates.append(pd.Timestamp(populated.index.max()))
    if not latest_dates:
        for source in ("merged", "portfolios"):
            frame = frames.get(source)
            if frame is None or frame.empty or not isinstance(frame.index, pd.DatetimeIndex):
                continue
            populated = frame.dropna(how="all")
            if not populated.empty:
                latest_dates.append(pd.Timestamp(populated.index.max()))
    return max(latest_dates) if latest_dates else None


def _strategy_formula(strategy_df: pd.DataFrame | None, metric: str) -> str:
    if strategy_df is None or strategy_df.empty:
        return ""
    if not {"StrategyName", "Formula"}.issubset(strategy_df.columns):
        return ""
    matches = strategy_df.loc[strategy_df["StrategyName"].astype(str) == str(metric), "Formula"]
    return str(matches.iloc[0]) if not matches.empty else ""


def formula_dependencies(formula: str, available_columns: set[str]) -> list[str]:
    dependencies: list[str] = []
    for token in _TOKEN.findall(str(formula)):
        if token in _IGNORED_TOKENS or token not in available_columns or token in dependencies:
            continue
        dependencies.append(token)
    return dependencies


def _column_series(frames: Mapping[str, pd.DataFrame], column: str) -> tuple[str, pd.Series]:
    for source in _FRAME_ORDER:
        if source == "portfolios":
            continue
        frame = frames.get(source)
        if frame is not None and column in frame.columns:
            return source, frame[column]
    return "", pd.Series(dtype=float)


def _available_columns(frames: Mapping[str, pd.DataFrame]) -> set[str]:
    columns: set[str] = set()
    for source in _FRAME_ORDER:
        frame = frames.get(source)
        if frame is not None:
            columns.update(str(column) for column in frame.columns)
    return columns


def _missing_business_range(latest: pd.Timestamp, reference: pd.Timestamp) -> tuple[int, str]:
    missing = pd.bdate_range(latest.normalize() + pd.Timedelta(days=1), reference.normalize())
    if missing.empty:
        return 0, ""
    start = pd.Timestamp(missing.min()).date().isoformat()
    end = pd.Timestamp(missing.max()).date().isoformat()
    return len(missing), start if start == end else f"{start} 至 {end}"


def _reason_for_staleness(source: str, missing_sources: set[str], missing_inputs: list[str]) -> str:
    inputs = "、".join(missing_inputs)
    if source == "manual" or "manual" in missing_sources:
        prefix = f"派生结果被 {inputs} 截断；" if source == "portfolios" and inputs else ""
        return prefix + "manual_data 未延长到参考日；请同步外链源文件，并补齐 price_date 与 XLOOKUP 公式。"
    if source == "portfolios" and inputs:
        return f"派生结果被 {inputs} 截断；请先更新这些底层输入。"
    if source in {"wind", "wind_continue", "spot"}:
        return f"{SOURCE_LABELS.get(source, source)} 未更新到参考日；请检查 Excel 刷新与对应数据公式。"
    return "该序列未更新到参考日；请检查上游数据与计算链路。"


def diagnose_metric_freshness(
    source: str,
    metric: str,
    series: pd.Series,
    frames: Mapping[str, pd.DataFrame],
    strategy_df: pd.DataFrame | None = None,
    reference_date: pd.Timestamp | None = None,
    tolerance_days: int = 3,
) -> FreshnessDiagnostic:
    clean = _numeric_series(series)
    reference = pd.Timestamp(reference_date) if reference_date is not None else latest_reference_date(frames)
    formula = _strategy_formula(strategy_df, metric) if source == "portfolios" else ""

    if clean.empty:
        return FreshnessDiagnostic(
            metric=str(metric),
            source=str(source),
            latest_date="N/A",
            reference_date=reference.date().isoformat() if reference is not None else "N/A",
            lag_days=None,
            missing_business_days=0,
            missing_date_range="",
            missing_inputs=(str(metric),),
            dependency_latest={},
            dependency_sources={},
            reason="未找到有效样本；请检查字段名称、源表数据和计算公式。",
            status="missing",
            formula=formula,
        )

    latest = pd.Timestamp(clean.index.max())
    reference = pd.Timestamp(reference or latest)
    lag_days = int(max((reference.normalize() - latest.normalize()).days, 0))
    missing_business_days, missing_date_range = _missing_business_range(latest, reference)
    status = "normal" if lag_days <= int(tolerance_days) else "stale"

    dependencies = formula_dependencies(formula, _available_columns(frames)) if formula else []
    if not dependencies:
        dependencies = [str(metric)]

    dependency_latest: dict[str, str] = {}
    dependency_sources: dict[str, str] = {}
    missing_inputs: list[str] = []
    missing_sources: set[str] = set()
    for dependency in dependencies:
        dependency_source, dependency_series = _column_series(frames, dependency)
        if dependency == str(metric) and dependency_source == "":
            dependency_source, dependency_series = source, series
        dependency_clean = _numeric_series(dependency_series)
        dependency_sources[dependency] = SOURCE_LABELS.get(dependency_source, dependency_source or "未知来源")
        if dependency_clean.empty:
            dependency_latest[dependency] = "N/A"
            missing_inputs.append(dependency)
            if dependency_source:
                missing_sources.add(dependency_source)
            continue
        dependency_date = pd.Timestamp(dependency_clean.index.max())
        dependency_latest[dependency] = dependency_date.date().isoformat()
        dependency_lag = int(max((reference.normalize() - dependency_date.normalize()).days, 0))
        if dependency_lag > int(tolerance_days):
            missing_inputs.append(dependency)
            if dependency_source:
                missing_sources.add(dependency_source)

    if status == "normal":
        reason = "更新正常。"
        missing_inputs = []
        missing_date_range = ""
        missing_business_days = 0
    else:
        if not missing_inputs:
            missing_inputs = [str(metric)]
            missing_sources.add(source)
        reason = _reason_for_staleness(source, missing_sources, missing_inputs)

    return FreshnessDiagnostic(
        metric=str(metric),
        source=str(source),
        latest_date=latest.date().isoformat(),
        reference_date=reference.date().isoformat(),
        lag_days=lag_days,
        missing_business_days=missing_business_days,
        missing_date_range=missing_date_range,
        missing_inputs=tuple(missing_inputs),
        dependency_latest=dependency_latest,
        dependency_sources=dependency_sources,
        reason=reason,
        status=status,
        formula=formula,
    )


def format_freshness_warning(diagnostic: FreshnessDiagnostic) -> str:
    if diagnostic.status == "missing":
        return f"数据缺失：{diagnostic.metric} 没有有效样本。{diagnostic.reason}"
    if diagnostic.status != "stale":
        return ""
    missing = "、".join(diagnostic.missing_inputs) or diagnostic.metric
    range_text = ""
    if diagnostic.missing_date_range:
        range_text = f"；缺失区间 {diagnostic.missing_date_range}（{diagnostic.missing_business_days} 个工作日）"
    return (
        f"数据滞后：{diagnostic.metric} 最新 {diagnostic.latest_date}，参考日 {diagnostic.reference_date}；"
        f"缺失输入 {missing}{range_text}。{diagnostic.reason}"
    )
