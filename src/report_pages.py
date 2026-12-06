from __future__ import annotations

import ctypes
import io
import math
import subprocess
import sys
import time
import tempfile
import textwrap
from dataclasses import replace
from datetime import datetime
from html import escape
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageFont

from .chart_factory import (
    ASPECT_SIZES,
    ChartArtifact,
    build_curve_snapshot_chart,
    build_move_leaderboard,
    build_move_leaderboard_chart,
    build_seasonal_chart,
    build_spread_structure_chart,
    build_state_matrix,
    export_report_charts,
    metric_raw_snapshots,
)
from .data_freshness import (
    FreshnessDiagnostic,
    diagnose_metric_freshness,
    format_freshness_warning,
    latest_reference_date,
)
from .metric_metadata import resolve_metric_metadata
from .monthly_research import MONTHS, STRUCTURE_VIEWS, position_months
from .portfolio_engine import POLYMER_MOPJ_CATEGORY, polymer_mopj_label
from .season_controls import season_controls
from .season_legend import freeze_season, show_chart
from .static_export import configure_static_export_browser


CF_DIB = 8
GMEM_MOVEABLE = 0x0002


def _report_frames(
    sources: dict[str, pd.DataFrame],
    portfolios: pd.DataFrame,
    basis_formula_df: pd.DataFrame,
    merged_for_formula: pd.DataFrame,
    strategy_df: pd.DataFrame | None = None,
) -> dict[str, pd.DataFrame]:
    frames = dict(sources)
    frames["portfolios"] = portfolios
    frames["basis_formula"] = basis_formula_df
    frames["merged"] = merged_for_formula
    frames["strategies"] = strategy_df if strategy_df is not None else pd.DataFrame()
    return frames


def _resolve_series(spec: dict[str, Any], frames: dict[str, pd.DataFrame]) -> tuple[str, pd.Series]:
    frame = frames.get(str(spec.get("source", "")))
    if frame is None or frame.empty:
        return "", pd.Series(dtype=float)
    for candidate in spec.get("candidates", []):
        if candidate in frame.columns:
            series = pd.to_numeric(frame[candidate], errors="coerce")
            series.name = str(candidate)
            return str(candidate), series
    return "", pd.Series(dtype=float)


def _normalize_tenor(value: Any) -> str:
    text = str(value).strip()
    return text.zfill(2) if text.isdigit() and len(text) <= 2 else text


def _relative_month_tenor(offset: int, reference_date: pd.Timestamp | None = None) -> str:
    anchor = pd.Timestamp(reference_date or pd.Timestamp.today())
    month = ((int(anchor.month) - 1 + int(offset)) % 12) + 1
    return f"{month:02d}"


def _resolve_dynamic_tenor(rule: dict[str, Any] | None, reference_date=None) -> tuple[str, str]:
    rule = rule or {}
    offset = int(rule.get("offset", 0))
    selected_offset = offset
    tenor = _relative_month_tenor(offset, reference_date)
    avoid = {_normalize_tenor(item) for item in rule.get("avoid", [])}
    if tenor in avoid:
        selected_offset = int(rule.get("fallback_offset", offset + 1))
        tenor = _relative_month_tenor(selected_offset, reference_date)
    label = "M" if selected_offset == 0 else f"M+{selected_offset}"
    return tenor, label


def _format_title(template: str, **values: Any) -> str:
    try:
        return template.format(**values)
    except Exception:
        return template


def _find_tenor_column(prefix: str, tenor: str, columns: pd.Index) -> str | None:
    tenor = _normalize_tenor(tenor)
    candidates = [
        f"{prefix}{tenor}",
        f"{prefix}_{tenor}",
        f"{prefix}-{tenor}",
        f"{prefix}_{tenor}_spread",
        f"{prefix}{tenor}_spread",
    ]
    colset = {str(col): col for col in columns}
    for candidate in candidates:
        if candidate in colset:
            return str(colset[candidate])
    return None


def _seasonal_anchor(spec: dict, frames: dict, mode: str) -> pd.Timestamp | None:
    if mode == "当前自然月":
        return pd.Timestamp.today().normalize()
    dates = []
    legs = [spec] if spec.get("dynamic_tenor") else [spec["left"], spec["right"]]
    for leg in legs:
        frame = frames.get(leg.get("source"), pd.DataFrame())
        if frame.empty:
            return None
        if leg.get("candidate_templates"):
            # Resolve the first quoted family, consistent with candidate preference.
            for template in leg["candidate_templates"]:
                cols = [template.format(tenor=f"{m:02d}") for m in range(1, 13)]
                data = frame.reindex(columns=cols).dropna(how="all")
                if not data.empty:
                    break
        elif leg.get("family"):
            tenors = range(1, 13) if "tenor_offset" in leg else [leg["tenor"]]
            cols = [_find_tenor_column(leg["family"], _normalize_tenor(m), frame.columns) for m in tenors]
            data = frame[[c for c in cols if c is not None]].dropna(how="all")
        else:
            _, data = _resolve_series(leg, frames)
            data = data.dropna()
        dates.append(data.index)
    common = dates[0]
    for index in dates[1:]:
        common = common.intersection(index)
    return pd.Timestamp(common.max()) if len(common) else None


def _resolve_leg_series(leg: dict[str, Any], frames: dict[str, pd.DataFrame], reference_date=None) -> tuple[str, pd.Series, dict[str, str]]:
    frame = frames.get(str(leg.get("source", "")), pd.DataFrame())
    if frame is None or frame.empty:
        return "", pd.Series(dtype=float), {}
    if leg.get("family"):
        tenor = _normalize_tenor(leg.get("tenor", ""))
        month_label = ""
        if "tenor_offset" in leg:
            tenor = _relative_month_tenor(int(leg.get("tenor_offset", 0)), reference_date)
            month_label = "M" if int(leg.get("tenor_offset", 0)) == 0 else f"M+{int(leg.get('tenor_offset', 0))}"
        column = _find_tenor_column(str(leg.get("family", "")), tenor, frame.columns)
        if column and column in frame.columns:
            series = pd.to_numeric(frame[column], errors="coerce")
            series.name = column
            return column, series, {"tenor": tenor, "month_label": month_label}
        return "", pd.Series(dtype=float), {"tenor": tenor, "month_label": month_label}
    for candidate in leg.get("candidates", []):
        if candidate in frame.columns:
            series = pd.to_numeric(frame[candidate], errors="coerce")
            series.name = str(candidate)
            return str(candidate), series, {}
    return "", pd.Series(dtype=float), {}


def _build_derived_spread(spec: dict[str, Any], frames: dict[str, pd.DataFrame], reference_date=None) -> tuple[str, pd.Series, str]:
    left_name, left, left_meta = _resolve_leg_series(spec.get("left", {}), frames, reference_date)
    right_name, right, right_meta = _resolve_leg_series(spec.get("right", {}), frames, reference_date)
    if left.empty or right.empty:
        return "", pd.Series(dtype=float), ""
    left_aligned, right_aligned = left.align(right, join="outer")
    series = left_aligned - right_aligned
    default_name = f"{left_name}-{right_name}"
    series.name = str(spec.get("series_name") or default_name)
    title = _format_title(
        str(spec.get("title_template", spec.get("title", default_name))),
        left=left_name,
        right=right_name,
        left_tenor=left_meta.get("tenor", ""),
        right_tenor=right_meta.get("tenor", ""),
        left_month_label=left_meta.get("month_label", ""),
        right_month_label=right_meta.get("month_label", ""),
    )
    return title, series, default_name


def _prepare_seasonal_spec(spec: dict[str, Any], reference_date=None) -> tuple[dict[str, Any], str]:
    prepared = dict(spec)
    title = str(prepared.get("title", "seasonal"))
    if prepared.get("dynamic_tenor"):
        tenor, month_label = _resolve_dynamic_tenor(prepared.get("dynamic_tenor"), reference_date)
        if prepared.get("candidate_templates"):
            prepared["candidates"] = [str(template).format(tenor=tenor) for template in prepared.get("candidate_templates", [])]
        title = _format_title(str(prepared.get("title_template", title)), tenor=tenor, month_label=month_label)
    return prepared, title


def _metric_series_map(config: dict[str, Any], frames: dict[str, pd.DataFrame]) -> dict[str, pd.Series]:
    metrics: dict[str, pd.Series] = {}
    for spec in config.get("state_metrics", []):
        _, series = _resolve_series(spec, frames)
        metrics[str(spec.get("label", spec.get("id", "")))] = series
    return metrics


def _reference_date(metrics: dict[str, pd.Series]) -> pd.Timestamp | None:
    latest_dates = []
    for series in metrics.values():
        clean = pd.to_numeric(series, errors="coerce").dropna()
        if not clean.empty and isinstance(clean.index, pd.DatetimeIndex):
            latest_dates.append(clean.index.max())
    if not latest_dates:
        return None
    return pd.Timestamp(max(latest_dates))


def _freshness_report(config: dict[str, Any], frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    metrics = _metric_series_map(config, frames)
    ref = latest_reference_date(frames) or _reference_date(metrics)
    strategy_df = frames.get("strategies", pd.DataFrame())
    rows: list[dict[str, Any]] = []
    specs_by_label = {str(spec.get("label", spec.get("id", ""))): spec for spec in config.get("state_metrics", [])}
    for label, series in metrics.items():
        spec = specs_by_label.get(label, {})
        source_name, _ = _resolve_series(spec, frames)
        metadata = resolve_metric_metadata(
            str(spec.get("source", "")),
            source_name or str(spec.get("id", label)),
            label=label,
        )
        tolerance = int(metadata["lag_tolerance_days"])
        diagnostic = diagnose_metric_freshness(
            str(spec.get("source", "")),
            source_name or str(spec.get("id", label)),
            series,
            frames,
            strategy_df=strategy_df,
            reference_date=ref,
            tolerance_days=tolerance,
        )
        if diagnostic.status == "missing":
            status = "数据缺失"
        elif diagnostic.status == "stale":
            status = f"数据滞后{diagnostic.lag_days}天"
        else:
            status = "正常"
        rows.append(
            {
                "指标": label,
                "数据源": metadata["source_label"],
                "更新频率": metadata["frequency"],
                "最新日期": diagnostic.latest_date,
                "滞后天数": diagnostic.lag_days if diagnostic.lag_days is not None else np.nan,
                "允许滞后": tolerance,
                "数据状态": status,
                "缺失区间": diagnostic.missing_date_range or "—",
                "缺失数据": "、".join(diagnostic.missing_inputs) or "—",
                "原因提示": diagnostic.reason,
            }
        )
    return pd.DataFrame(rows)


def _attach_metric_metadata(
    artifact: ChartArtifact,
    source: str,
    metric: str,
    title: str,
    formula: str | None = None,
    frame: pd.DataFrame | None = None,
) -> ChartArtifact:
    metadata = resolve_metric_metadata(source, metric, label=title, formula=formula)
    if frame is not None:
        derived_metadata = frame.attrs.get("metric_metadata", {}).get(metric, {})
        for field in ("formula", "source_notes", "input_fields", "quality_warning"):
            if derived_metadata.get(field):
                metadata[field] = derived_metadata[field]
    artifact.meta.update(metadata)
    if metadata.get("quality_warning"):
        artifact.fig.update_layout(margin=dict(b=max(int(artifact.fig.layout.margin.b or 0), 150)))
        artifact.fig.add_annotation(
            text="<br>".join(escape(line) for line in textwrap.wrap(str(metadata["quality_warning"]), width=64)),
            x=0,
            y=-0.20,
            xref="paper",
            yref="paper",
            xanchor="left",
            yanchor="top",
            showarrow=False,
            align="left",
            font=dict(size=11, color="#8b5c27"),
        )
    unit = str(metadata.get("unit", ""))
    current_axis_title = str(getattr(getattr(artifact.fig.layout.yaxis, "title", None), "text", "") or "")
    if unit:
        if current_axis_title in {"", "value"}:
            axis_title = unit
        elif unit not in current_axis_title:
            axis_title = f"{current_axis_title}（{unit}）"
        else:
            axis_title = current_axis_title
        artifact.fig.update_yaxes(title_text=axis_title)
    return artifact


def _attach_freshness_diagnostics(
    artifact: ChartArtifact,
    inputs: list[tuple[str, str, pd.Series]],
    frames: dict[str, pd.DataFrame],
) -> ChartArtifact:
    reference = latest_reference_date(frames)
    strategy_df = frames.get("strategies", pd.DataFrame())
    diagnostics: list[FreshnessDiagnostic] = []
    for source, metric, series in inputs:
        metadata = resolve_metric_metadata(source, metric, label=metric)
        diagnostics.append(
            diagnose_metric_freshness(
                source,
                metric,
                series,
                frames,
                strategy_df=strategy_df,
                reference_date=reference,
                tolerance_days=int(metadata["lag_tolerance_days"]),
            )
        )

    problems = [item for item in diagnostics if item.status in {"stale", "missing"}]
    artifact.meta["freshness_diagnostics"] = [item.to_dict() for item in diagnostics]
    artifact.meta["freshness_reference_date"] = reference.date().isoformat() if reference is not None else "N/A"
    if not problems:
        artifact.meta["freshness_status"] = "normal"
        artifact.meta["freshness_message"] = ""
        return artifact

    artifact.meta["freshness_status"] = "warning"
    if len(problems) == 1:
        artifact.meta["freshness_message"] = format_freshness_warning(problems[0])
        return artifact

    missing_inputs = list(dict.fromkeys(item for problem in problems for item in problem.missing_inputs))
    metric_names = list(dict.fromkeys(problem.metric for problem in problems))
    metric_text = "、".join(metric_names[:4]) + (f" 等{len(metric_names)}项" if len(metric_names) > 4 else "")
    input_text = "、".join(missing_inputs[:8]) + (f" 等{len(missing_inputs)}项" if len(missing_inputs) > 8 else "")
    dated = [problem.latest_date for problem in problems if problem.latest_date != "N/A"]
    oldest = min(dated) if dated else "N/A"
    reasons = list(dict.fromkeys(problem.reason for problem in problems))
    artifact.meta["freshness_message"] = (
        f"数据滞后：{metric_text} 未更新到参考日 {artifact.meta['freshness_reference_date']}；"
        f"缺失输入 {input_text or '待核对'}，最早仅到 {oldest}。{' '.join(reasons[:2])}"
    )
    return artifact


def _artifact_metric_inputs(
    artifact: ChartArtifact,
    source: str,
    frame: pd.DataFrame,
) -> list[tuple[str, str, pd.Series]]:
    names = [name.strip() for name in str(artifact.source_series).split(",") if name.strip()]
    inputs = [(source, name, frame[name]) for name in names if name in frame.columns]
    if inputs:
        return inputs
    return [(source, artifact.source_series or artifact.chart_id, pd.Series(dtype=float))]


def _objective_notes(raw_metrics: dict[str, dict[str, Any]]) -> pd.DataFrame:
    rows: list[dict[str, str]] = []
    for label, raw in raw_metrics.items():
        status = str(raw.get("status", ""))
        pct_1y = raw.get("pct_1y", np.nan)
        pct_3y = raw.get("pct_3y", np.nan)
        zscore = raw.get("zscore", np.nan)
        d5 = raw.get("d5", np.nan)
        if status.startswith("数据滞后") or status == "数据缺失":
            rows.append({"指标": label, "提示": status})
        if pd.notna(pct_3y) and (float(pct_3y) >= 80 or float(pct_3y) <= 20):
            rows.append({"指标": label, "提示": f"3Y {float(pct_3y):.1f}% 分位"})
        elif pd.notna(pct_1y) and (float(pct_1y) >= 80 or float(pct_1y) <= 20):
            rows.append({"指标": label, "提示": f"1Y {float(pct_1y):.1f}% 分位"})
        if pd.notna(zscore) and abs(float(zscore)) >= 2:
            rows.append({"指标": label, "提示": f"Z-score {float(zscore):.2f}"})
        if pd.notna(d5):
            rows.append({"指标": label, "提示": f"5D变化 {float(d5):.2f}"})
    if not rows:
        return pd.DataFrame([{"指标": "核心指标", "提示": "未触发高/低分位或数据滞后提示"}])
    return pd.DataFrame(rows).drop_duplicates().head(20)


def _meta_strip(artifact: ChartArtifact) -> None:
    meta = artifact.meta or {}
    items = [
        ("最新日期", meta.get("latest_date")),
        ("最新值", meta.get("latest")),
        ("5D变化", meta.get("d5")),
        ("20D变化", meta.get("d20")),
        ("1Y分位", meta.get("pct_1y")),
        ("3Y分位", meta.get("pct_3y")),
        ("季节性偏离", meta.get("seasonal_deviation")),
        ("近端斜率 M+1-M", meta.get("near_slope")),
        ("M+2-M", meta.get("m_to_m2")),
        ("结构高点", meta.get("curve_high")),
        ("结构低点", meta.get("curve_low")),
        ("较一周前曲线均变", meta.get("week_mean_change")),
        ("近端斜率周变化", meta.get("near_slope_week_change")),
        ("单位", meta.get("unit")),
    ]
    rendered = []
    for label, value in items:
        if value is None or (isinstance(value, float) and pd.isna(value)):
            continue
        if isinstance(value, (int, float, np.integer, np.floating)) and "分位" in label:
            value_text = f"{float(value):.1f}%"
        elif isinstance(value, (int, float, np.integer, np.floating)):
            value_text = f"{float(value):,.2f}"
        else:
            value_text = str(value)
        rendered.append(f"<span><b>{label}</b> {value_text}</span>")
    if rendered:
        st.markdown(
            "<div class='report-meta-strip'>" + "".join(rendered) + "</div>",
            unsafe_allow_html=True,
        )


def _chart_from_spec(
    chart_id: str,
    spec: dict[str, Any],
    frames: dict[str, pd.DataFrame],
    snapshot_offsets: list[dict[str, Any]],
    aspect: str,
    structure_anchor: str = "数据最新日期",
) -> ChartArtifact:
    chart_type = str(spec.get("type", ""))
    title = str(spec.get("title", chart_id))
    source = str(spec.get("source", ""))
    frame = frames.get(source, pd.DataFrame())
    if chart_type == "weekly_research":
        from .weekly_research import weekly_research_chart

        return weekly_research_chart(chart_id, frames, aspect, l_percent=int(spec.get("l_percent", 50)))
    if chart_type == "position_curve":
        category = spec["category"]
        weight = int(spec.get("l_percent", 50))
        if category == POLYMER_MOPJ_CATEGORY:
            title = polymer_mopj_label(weight)
        monthly, _, formulas = position_months(frames, frames.get("portfolios", pd.DataFrame()),
                                               frames.get("strategies", pd.DataFrame()), category, weight)
        data = monthly.add_prefix(f"{category}_")
        chart = build_spread_structure_chart(
            category, MONTHS, snapshot_offsets, data, structure_view=spec.get("structure_view", "rolling"), title=f"{title} · 逐月结构", chart_id=chart_id,
            display_family=title, aspect=aspect,
            tenor_mode="calendar_month" if structure_anchor == "当前自然月" else "data_latest_month",
        )
        if chart.status != "ready":
            return chart
        chart = _attach_metric_metadata(chart, "derived", category, title, formulas.get("01") or category)
        inputs = [("derived", str(col), data[col]) for col in data]
        return _attach_freshness_diagnostics(chart, inputs, frames)
    anchor_date = None
    if spec.get("dynamic_tenor") or any("tenor_offset" in spec.get(leg, {}) for leg in ("left", "right")):
        anchor_date = _seasonal_anchor(spec, frames, structure_anchor)
        if anchor_date is None:
            return build_seasonal_chart(pd.Series(dtype=float), title=title, chart_id=chart_id, aspect=aspect)
    if chart_type == "seasonal":
        prepared, seasonal_title = _prepare_seasonal_spec(spec, anchor_date)
        source_name, series = _resolve_series(prepared, frames)
        artifact = build_seasonal_chart(series, title=seasonal_title, chart_id=chart_id, aspect=aspect, **spec.get("season_window", {}))
        artifact.source_series = source_name
        artifact = _attach_metric_metadata(artifact, source, source_name or chart_id, seasonal_title, source_name or chart_id, frame=frame)
        return _attach_freshness_diagnostics(artifact, [(source, source_name or chart_id, series)], frames)
    if chart_type == "seasonal_spread":
        spread_title, series, source_name = _build_derived_spread(spec, frames, anchor_date)
        title = spread_title or title
        artifact = build_seasonal_chart(series, title=title, chart_id=chart_id, aspect=aspect, **spec.get("season_window", {}))
        artifact.source_series = source_name
        metadata_source = str(spec.get("left", {}).get("source", "derived"))
        artifact = _attach_metric_metadata(artifact, metadata_source, source_name or chart_id, title, source_name or chart_id)
        leg_inputs: list[tuple[str, str, pd.Series]] = []
        for leg_key in ("left", "right"):
            leg = spec.get(leg_key, {})
            leg_name, leg_series, _ = _resolve_leg_series(leg, frames, anchor_date)
            leg_inputs.append((str(leg.get("source", "derived")), leg_name or f"{chart_id}_{leg_key}", leg_series))
        return _attach_freshness_diagnostics(artifact, leg_inputs, frames)
    if chart_type == "curve_snapshot":
        tenor_mode = spec.get("tenor_mode")
        if tenor_mode in {"rolling_month", "data_latest_month", "current_month", "calendar_month"}:
            tenor_mode = "calendar_month" if structure_anchor == "当前自然月" else "data_latest_month"
        artifact = build_curve_snapshot_chart(
            curve_family=str(spec.get("curve_family", "")),
            display_family=spec.get("display_family"),
            tenors=[str(item) for item in spec.get("tenors", [])],
            tenor_mode=tenor_mode,
            tenor_count=int(spec.get("tenor_count", 12)),
            structure_view=spec.get("structure_view", "rolling"),
            snapshot_offsets=snapshot_offsets,
            frame=frame,
            title=title,
            chart_id=chart_id,
            aspect=aspect,
        )
        artifact = _attach_metric_metadata(
            artifact,
            source,
            artifact.source_series.split(",", 1)[0].strip() or chart_id,
            title,
            f"{spec.get('curve_family', '')} 月份期限结构",
        )
        return _attach_freshness_diagnostics(artifact, _artifact_metric_inputs(artifact, source, frame), frames)
    if chart_type == "spread_structure":
        tenor_mode = spec.get("tenor_mode")
        if tenor_mode in {"rolling_month", "data_latest_month", "current_month", "calendar_month"}:
            tenor_mode = "calendar_month" if structure_anchor == "当前自然月" else "data_latest_month"
        artifact = build_spread_structure_chart(
            spread_family=str(spec.get("spread_family", "")),
            display_family=spec.get("display_family"),
            tenors=[str(item) for item in spec.get("tenors", [])],
            tenor_mode=tenor_mode,
            tenor_count=int(spec.get("tenor_count", 12)),
            structure_view=spec.get("structure_view", "rolling"),
            snapshot_offsets=snapshot_offsets,
            frame=frame,
            title=title,
            chart_id=chart_id,
            aspect=aspect,
        )
        artifact = _attach_metric_metadata(
            artifact,
            source,
            artifact.source_series.split(",", 1)[0].strip() or chart_id,
            title,
            f"{spec.get('spread_family', '')} 月份结构",
        )
        return _attach_freshness_diagnostics(artifact, _artifact_metric_inputs(artifact, source, frame), frames)
    artifact = build_seasonal_chart(pd.Series(dtype=float), title=title, chart_id=chart_id, aspect=aspect)
    artifact = _attach_metric_metadata(artifact, source or "derived", chart_id, title, chart_id)
    return _attach_freshness_diagnostics(artifact, [(source or "derived", chart_id, pd.Series(dtype=float))], frames)


def _figure_to_png_bytes(fig, aspect: str, scale: int = 2) -> bytes:
    width, height = ASPECT_SIZES.get(aspect, ASPECT_SIZES["PPT 16:9"])
    layout_width = int(fig.layout.width or width)
    layout_height = int(fig.layout.height or height)
    browser_path = configure_static_export_browser()
    try:
        return fig.to_image(format="png", width=layout_width, height=layout_height, scale=scale)
    except Exception as exc:
        browser_label = str(browser_path) if browser_path else "未找到内置渲染浏览器"
        raise RuntimeError(f"静态图片渲染失败（浏览器：{browser_label}）") from exc


def _copy_image_to_windows_clipboard(image: Image.Image) -> None:
    if sys.platform != "win32":
        raise RuntimeError("当前复制图片到剪贴板仅支持 Windows 本地运行。")

    # PowerPoint handles images placed through the Windows Forms clipboard more
    # reliably than a hand-written CF_DIB block in some Streamlit sessions.
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        image.convert("RGB").save(tmp_path, "PNG")
        escaped = str(tmp_path).replace("'", "''")
        script = f"""
Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing
$img = [System.Drawing.Image]::FromFile('{escaped}')
try {{
    [System.Windows.Forms.Clipboard]::SetImage($img)
}} finally {{
    $img.Dispose()
}}
"""
        result = subprocess.run(
            ["powershell", "-NoProfile", "-STA", "-Command", script],
            capture_output=True,
            text=True,
            timeout=20,
        )
        if result.returncode == 0:
            return
    except Exception:
        pass
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except Exception:
                pass

    rgb = image.convert("RGB")
    output = io.BytesIO()
    rgb.save(output, "BMP")
    dib = output.getvalue()[14:]

    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32
    kernel32.GlobalAlloc.argtypes = [ctypes.c_uint, ctypes.c_size_t]
    kernel32.GlobalAlloc.restype = ctypes.c_void_p
    kernel32.GlobalLock.argtypes = [ctypes.c_void_p]
    kernel32.GlobalLock.restype = ctypes.c_void_p
    kernel32.GlobalUnlock.argtypes = [ctypes.c_void_p]
    kernel32.GlobalFree.argtypes = [ctypes.c_void_p]
    user32.SetClipboardData.argtypes = [ctypes.c_uint, ctypes.c_void_p]
    user32.SetClipboardData.restype = ctypes.c_void_p

    opened = False
    for _ in range(12):
        if user32.OpenClipboard(None):
            opened = True
            break
        time.sleep(0.06)
    if not opened:
        raise RuntimeError("剪贴板暂时被占用，请稍后再点一次复制。")

    handle = None
    try:
        user32.EmptyClipboard()
        handle = kernel32.GlobalAlloc(GMEM_MOVEABLE, len(dib))
        if not handle:
            raise RuntimeError("申请剪贴板内存失败。")
        locked = kernel32.GlobalLock(handle)
        if not locked:
            kernel32.GlobalFree(handle)
            handle = None
            raise RuntimeError("锁定剪贴板内存失败。")
        ctypes.memmove(locked, dib, len(dib))
        kernel32.GlobalUnlock(handle)
        if not user32.SetClipboardData(CF_DIB, handle):
            kernel32.GlobalFree(handle)
            handle = None
            raise RuntimeError("写入剪贴板失败。")
        handle = None
    finally:
        user32.CloseClipboard()


def _copy_artifact_to_clipboard(artifact: ChartArtifact, aspect: str) -> tuple[bool, str]:
    if artifact.status != "ready" or not artifact.fig.data:
        return False, f"未复制：{artifact.title} 没有有效数据。"
    try:
        png_bytes = _figure_to_png_bytes(artifact.fig, aspect=aspect, scale=2)
        image = Image.open(io.BytesIO(png_bytes))
        _copy_image_to_windows_clipboard(image)
        return True, f"已复制：{artifact.title}"
    except Exception as exc:
        return False, f"复制失败：{exc}"


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        r"C:\Windows\Fonts\msyhbd.ttc" if bold else r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\arial.ttf",
    ]
    for path in candidates:
        try:
            if Path(path).exists():
                return ImageFont.truetype(path, size=size)
        except Exception:
            continue
    return ImageFont.load_default()


def _section_tile_boxes(count: int, width: int, height: int) -> list[tuple[int, int, int, int]]:
    left, top, right, bottom, gap = 24, 82, width - 24, height - 20, 12
    if count == 3:
        split = left + round((right - left - gap) * 0.54)
        middle = top + (bottom - top - gap) // 2
        return [(left, top, split, bottom), (split + gap, top, right, middle),
                (split + gap, middle + gap, right, bottom)]
    columns = min(count, 2)
    rows = math.ceil(count / columns)
    boxes = []
    for index in range(count):
        row, col = divmod(index, columns)
        x0 = left + (right - left + gap) * col // columns
        y0 = top + (bottom - top + gap) * row // rows
        x1 = left + (right - left + gap) * (col + 1) // columns - gap
        y1 = top + (bottom - top + gap) * (row + 1) // rows - gap
        boxes.append((x0, y0, x1, y1))
    return boxes


def _section_tile_figure(artifact: ChartArtifact, width: int, height: int):
    # Reflow the original traces at the tile's native size. Zooming a rendered slide
    # would also shrink every tick, endpoint and legend entry.
    fig = type(artifact.fig)(artifact.fig)
    compact = height < 350
    annotations = list(fig.layout.annotations or ())
    # Research cards print the source/method below the tile; the standalone
    # figures place that same line outside the plot with a negative pixel shift.
    annotations = [a for a in annotations if not (
        a.xref == "paper" and a.yref == "paper" and (a.yshift or 0) < 0 and artifact.meta.get("first_date")
    )]
    quality_note = str(artifact.meta.get("quality_warning") or "")
    if quality_note:
        annotations = [a for a in annotations if not (
            a.xref == "paper" and a.yref == "paper" and isinstance(a.y, (float, int)) and a.y < 0
            and a.font.color == "#8b5c27"
        )]
    if compact:
        annotations = [a for a in annotations if not str(a.text).startswith(("最高 ", "最低 "))]
    fig.layout.annotations = annotations
    table = next((trace for trace in fig.data if trace.type == "table"), None)
    if table is not None and len(fig.data) == 1:
        row_count = max((len(column) for column in table.cells.values), default=0)
        row_height = min(41, (height - 10) // max(row_count + 1, 1))
        size = min(13 if compact else 15, max(9, row_height - 6))
        if artifact.meta.get("rows") and "position" in artifact.meta["rows"][0]:
            quote = str(artifact.meta.get("latest_date") or "")[-5:]
            prior = str(artifact.meta.get("reference_date") or "无")[-5:]
            table.columnwidth = [2.43, .83, 1.2, 1.2, .97]
            table.header.values = [f"<b>{x}</b>" for x in ("头寸", "交割月", f"报价 {quote}", f"参照 {prior}", "周变动")]
        table.header.update(height=row_height, font_size=size)
        table.cells.update(height=row_height, font_size=size)
        fig.update_layout(width=width, height=height, title_text="", showlegend=False,
                          margin=dict(l=1, r=1, t=2, b=2, autoexpand=False))
        return fig
    ends = [a for a in fig.layout.annotations if a.showarrow and a.xref == "x" and a.yref == "y"
            and "<br><b>" in str(a.text)]
    paper_ends = [a for a in fig.layout.annotations if a.xref == "paper" and a.yref == "paper"
                  and isinstance(a.x, (int, float)) and a.x > 1 and not a.showarrow]
    horizontal_bars = [trace for trace in fig.data if trace.type == "bar" and trace.orientation == "h"]
    top, bottom = (13, 62) if compact else (17, 58)
    if compact and sum(t.showlegend is not False for t in fig.data) > 5:
        bottom = 74
    if fig.layout.showlegend is False:
        bottom = 30
    left = 56
    right = (132 if compact else 110) if ends else 16
    if horizontal_bars:
        longest = max((len(str(v)) for trace in horizontal_bars for v in trace.y), default=0)
        left, right = max(64, min(int(width * .3), longest * 12 + 12)), 56
        for trace in horizontal_bars:
            trace.textfont.size = 12
    if artifact.meta.get("rows") and fig.layout.yaxis.ticktext:
        left, right = 85, 30
        for trace in fig.data:
            if trace.type == "scatter" and "text" in (trace.mode or ""):
                trace.textfont.size = 12
    if artifact.meta.get("futures_board") and artifact.meta.get("structure_view"):
        top, bottom = 30, 91 if len(fig.data) <= 5 else 108
        for trace in fig.data:
            day = pd.Timestamp(trace.meta["date"])
            trace.name = f"{trace.meta['period'].replace(' ', '')} · {day:%m/%d}"
    if paper_ends:
        right = 138
        for a in paper_ends:
            a.update(font_size=11, borderpad=2, yanchor="middle")
        # The positions were computed within each subplot's own data extent.
        # Preserve each subplot domain and fan close labels apart in that domain.
        plot_height = max(1, height - top - bottom)
        axes = fig.select_yaxes()
        for axis in axes:
            lo, hi = axis.domain or (0, 1)
            labels = sorted((a for a in paper_ends if lo <= a.y <= hi), key=lambda a: a.y)
            if len(labels) == 2 and (labels[1].y - labels[0].y) * plot_height < 33:
                half = min(16.5 / plot_height, (hi - lo) / 4)
                middle = float(np.clip((labels[0].y + labels[1].y) / 2, lo + 2*half, hi - 2*half))
                labels[0].y, labels[1].y = middle - half, middle + half
    fig.update_layout(
        width=width, height=height, title_text="",
        margin=dict(l=left, r=right, t=top, b=bottom, autoexpand=False),
        font=dict(size=12, color="#334859"), paper_bgcolor="white",
        legend=dict(orientation="h", x=.04, xref="container", xanchor="left", y=0.01, yanchor="bottom",
                    yref="container", font=dict(size=11), itemwidth=30, bgcolor="rgba(255,255,255,0)"),
    )
    fig.update_xaxes(tickfont_size=11, title_text="", automargin=False)
    fig.update_yaxes(tickfont_size=11, title_font_size=12, title_standoff=4, automargin=False)
    if artifact.meta.get("latest_values") and artifact.meta.get("first_date"):
        fig.update_xaxes(tickformat="%m月", dtick="M2" if compact else "M1",
                         range=[artifact.meta["first_date"], artifact.meta["latest_date"]])
    if paper_ends:
        fig.update_yaxes(nticks=3, tickformat=",.0f")
    axis = fig.layout.xaxis
    month_ticks = [] if artifact.meta.get("structure_view") else list(axis.categoryarray or axis.ticktext or ())
    if month_ticks and all(str(t)[-2:].isdigit() for t in month_ticks):
        if len({str(t)[:-2] for t in month_ticks}) == 1 or all("<br>" in str(t) for t in month_ticks):
            positions = month_ticks if axis.type == "category" else list(axis.tickvals)
            fig.update_xaxes(tickmode="array", tickvals=positions,
                             ticktext=[str(t)[-2:] + "月" for t in month_ticks],
                             range=[-0.4, len(month_ticks) - 0.6], tickangle=0)
    elif axis.dtick == "M1":
        fig.update_xaxes(dtick="M2" if compact else "M1", tickformat="%m月")
    for trace in fig.data:
        name = str(trace.name or "")
        first, sep, rest = name.partition(" ")
        if sep and len(first.split("/")) == 3 and first[:4].isdigit():
            day = pd.Timestamp(first)
            trace.name = f"{rest} {day:%m/%d}" if artifact.meta.get("structure_view") else rest

    if ends and fig.layout.yaxis.range:
        low, high = map(float, fig.layout.yaxis.range)
        if max(abs(low), abs(high)) >= 1000 and high - low >= 10:
            fig.update_yaxes(tickformat=",.0f")
        if high > low:
            plot_height = max(1, height - top - bottom)
            ends.sort(key=lambda a: float(a.y), reverse=True)
            anchors = [(high - float(a.y)) / (high - low) * plot_height for a in ends]
            padding = 10 if compact else 19
            gap = min(20 if compact else 38, max(0, plot_height - 2 * padding) / max(1, len(ends) - 1))
            centers = []
            for anchor in anchors:
                centers.append(max(anchor, centers[-1] + gap if centers else padding))
            centers[-1] = min(centers[-1], plot_height - padding)
            for i in reversed(range(len(centers) - 1)):
                centers[i] = min(centers[i], centers[i + 1] - gap)
            for a, anchor, center in zip(ends, anchors, centers):
                if compact:
                    a.text = str(a.text).replace("最新 · ", "").replace("<br>", " · ")
                a.update(ay=round(center - anchor), ax=7, borderpad=2,
                         font_size=11 if compact else a.font.size or 11)
    return fig


def _fit_sheet_text(draw, text: str, font, max_width: int) -> str:
    if draw.textlength(text, font=font) <= max_width:
        return text
    while text and draw.textlength(text + "…", font=font) > max_width:
        text = text[:-1]
    return text + "…"


def _build_section_contact_sheet(
    artifacts: list[ChartArtifact],
    section_title: str,
    description: str,
    aspect: str,
) -> Image.Image:
    width, height = ASPECT_SIZES.get(aspect, ASPECT_SIZES["PPT 16:9"])
    scale = 2
    canvas = Image.new("RGB", (width * scale, height * scale), "#f2f5f7")
    draw = ImageDraw.Draw(canvas)
    ready = [item for item in artifacts if item.status == "ready" and item.fig.data]
    if not ready:
        raise ValueError("本板块没有有效图表")
    heading = _font(26 * scale, bold=True)
    label = _font(17 * scale, bold=True)
    detail = _font(12 * scale)
    draw.text((24 * scale, 9 * scale), section_title, font=heading, fill="#173548")
    references = {str(item.meta["freshness_reference_date"]) for item in ready if item.meta.get("freshness_reference_date")}
    if len(references) == 1:
        draw.text(((width - 25) * scale, 26 * scale), f"研究截至 {references.pop()}", anchor="rm",
                  font=detail, fill="#526878")
    if description:
        draw.text((25 * scale, 51 * scale), _fit_sheet_text(draw, description, detail, (width - 48) * scale),
                  font=detail, fill="#536978")

    for artifact, (left, top, right, bottom) in zip(ready, _section_tile_boxes(len(ready), width, height)):
        draw.rectangle((left * scale, top * scale, right * scale, bottom * scale), fill="white")
        inner_width = right - left - 20
        draw.text(((left + 11) * scale, (top + 7) * scale),
                  _fit_sheet_text(draw, artifact.title, label, inner_width * scale), font=label, fill="#193b50")
        meta = artifact.meta or {}
        details = [str(meta[key]) for key in ("source_label", "unit") if meta.get(key)]
        if meta.get("latest_date"):
            details.append(f"报价截至 {meta['latest_date']}")
        if meta.get("reference_date"):
            details.append(f"参照 {meta['reference_date']}")
        for key, label_text, number_format in (("d5", "5D", "+,.1f"), ("pct_3y", "3Y分位", ".1f")):
            value = meta.get(key)
            if value is not None and pd.notna(value):
                statistic = f"{label_text} {value:{number_format}}" + ("%" if key == "pct_3y" else "")
                if draw.textlength("  ·  ".join([*details, statistic]), font=detail) <= inner_width * scale:
                    details.append(statistic)
        caption = "  ·  ".join(details)
        if caption:
            draw.text(((left + 11) * scale, (top + 32) * scale),
                      _fit_sheet_text(draw, caption, detail, inner_width * scale), font=detail, fill="#526878")
        chart_top = top + (54 if caption else 38)
        chart_bottom = bottom - 6
        footnotes = []
        if meta.get("first_date") and any((a.yshift or 0) < 0 for a in (artifact.fig.layout.annotations or ())):
            method = str(meta.get("formula") or "")
            if meta.get("position_label"):
                method = str(meta["position_label"]) + "　" + method
            if meta.get("contributions"):
                method = f"期初 {meta['start_value']:,.2f} → 期末 {meta['end_value']:,.2f}。　" + method
            if meta.get("rows") and "q10" in meta["rows"][0]:
                method = "圆点为当日月差，灰线为近一年 P10–P90。　" + method
            if method:
                footnotes.append((method, "#536978"))
        if meta.get("quality_warning"):
            footnotes.append((str(meta["quality_warning"]), "#805427"))
        for note, color in reversed(footnotes):
            # Keep the complete qualification visible, including Chinese text with no spaces.
            lines, line = [], ""
            for char in note:
                if line and draw.textlength(line + char, font=detail) > inner_width * scale:
                    lines.append(line)
                    line = ""
                line += char
            if line:
                lines.append(line)
            chart_bottom -= 16 * len(lines)
            for i, line in enumerate(lines):
                draw.text(((left + 11) * scale, (chart_bottom + 16 * i) * scale),
                          line, font=detail, fill=color)
        fig = _section_tile_figure(artifact, inner_width, chart_bottom - chart_top)
        try:
            png_bytes = _figure_to_png_bytes(fig, aspect=aspect, scale=scale)
            with Image.open(io.BytesIO(png_bytes)) as image:
                canvas.paste(image.convert("RGB"), ((left + 10) * scale, chart_top * scale))
        except Exception as exc:
            raise RuntimeError(f"{artifact.title} 静态图片渲染失败：{exc}") from exc
    return canvas


def _copy_section_to_clipboard(artifacts: list[ChartArtifact], section: dict[str, Any], aspect: str) -> tuple[bool, str]:
    ready_artifacts = [artifact for artifact in artifacts if artifact.status == "ready" and artifact.fig.data]
    if not ready_artifacts:
        return False, "本板块没有有效图表，未复制。"
    try:
        image = _build_section_contact_sheet(
            ready_artifacts,
            str(section.get("title", section.get("id", "板块"))),
            str(section.get("description", "")),
            aspect,
        )
        _copy_image_to_windows_clipboard(image)
        skipped = len(artifacts) - len(ready_artifacts)
        suffix = f"，跳过 {skipped} 张缺图" if skipped else ""
        return True, f"已复制板块：{section.get('title', section.get('id', ''))}（{len(ready_artifacts)} 张有效图{suffix}）"
    except Exception as exc:
        return False, f"复制板块失败：{exc}"


def _render_chart_card(
    page_type: str,
    artifact: ChartArtifact,
    output_dir: str,
    aspect: str,
    label: str | None = None,
    render_key: str | None = None,
) -> ChartArtifact:
    width, height = ASPECT_SIZES.get(aspect, ASPECT_SIZES["PPT 16:9"])
    element_key = render_key or f"{page_type}_{artifact.chart_id}"
    metadata = artifact.meta or {}
    if label:
        st.caption(label)
    if metadata.get("freshness_status") == "warning" and metadata.get("freshness_message"):
        st.warning(str(metadata["freshness_message"]))
    if metadata.get("quality_warning"):
        st.warning(str(metadata["quality_warning"]))
    chart_key = f"report_chart_{element_key}"
    if (artifact.fig.layout.meta or {}).get("season_current"):
        saved = st.session_state.setdefault("report_year_selections", {}).get(chart_key)
        if saved and st.session_state.get(chart_key) is None:
            st.session_state[chart_key] = saved
    view = show_chart(
        artifact.fig,
        key=chart_key,
        config={
            "displaylogo": False,
            "toImageButtonOptions": {
                "format": "png",
                "filename": f"{page_type}_{artifact.chart_id}",
                "width": width,
                "height": height,
                "scale": 2,
            },
        },
    )
    if (artifact.fig.layout.meta or {}).get("season_current"):
        state = st.session_state.get(chart_key) or {}
        saved = st.session_state["report_year_selections"]
        if state.get("hidden"):
            saved[chart_key] = state
        elif state:
            saved.pop(chart_key, None)
    artifact = replace(artifact, fig=freeze_season(artifact, view).fig)
    _meta_strip(artifact)
    diagnostics = [item for item in metadata.get("freshness_diagnostics", []) if item.get("status") in {"stale", "missing"}]
    if diagnostics:
        with st.expander("数据缺口明细", expanded=False):
            detail_rows = []
            for item in diagnostics:
                dependencies = "；".join(
                    f"{name}: {date}" for name, date in item.get("dependency_latest", {}).items()
                )
                detail_rows.append(
                    {
                        "序列": item.get("metric", ""),
                        "最新日期": item.get("latest_date", "N/A"),
                        "参考日期": item.get("reference_date", "N/A"),
                        "缺失区间": item.get("missing_date_range", "") or "—",
                        "缺失输入": "、".join(item.get("missing_inputs", [])) or "—",
                        "依赖最新日期": dependencies or "—",
                        "原因": item.get("reason", ""),
                    }
                )
            st.dataframe(pd.DataFrame(detail_rows), use_container_width=True, hide_index=True)
    if metadata.get("source_label"):
        with st.expander("指标口径", expanded=False):
            st.markdown(
                f"**数据源：** {metadata.get('source_label', 'N/A')}  "
                f"\n**单位：** {metadata.get('unit', 'N/A')}  "
                f"\n**更新频率：** {metadata.get('frequency', 'N/A')}  "
                f"\n**允许滞后：** {metadata.get('lag_tolerance_days', 'N/A')} 天  "
                f"\n**计算口径：** {metadata.get('formula', artifact.source_series)}"
            )
            if metadata.get("input_fields"):
                st.markdown(f"**实际输入字段：** {metadata['input_fields']}")
            if metadata.get("source_notes"):
                st.markdown(f"**工作簿报价备注：** {metadata['source_notes']}")
    if artifact.status != "ready" and artifact.message:
        st.caption(artifact.message)
    action_cols = st.columns(2)
    with action_cols[0]:
        if st.button("复制图片", key=f"copy_{element_key}", disabled=artifact.status != "ready" or not artifact.fig.data):
            ok, message = _copy_artifact_to_clipboard(artifact, aspect)
            if ok:
                st.success(message)
            else:
                st.error(message)
    with action_cols[1]:
        if st.button("导出 PNG", key=f"export_{element_key}", disabled=artifact.status != "ready" or not artifact.fig.data):
            result = export_report_charts(page_type, output_dir, [artifact.chart_id], [artifact])
            _show_export_result(result)
    return artifact


def _show_export_result(result: dict[str, Any]) -> None:
    if result.get("retried"):
        st.info(f"已对 {len(result['retried'])} 张未完成的批量图片逐张重试。")
    if result.get("batch_warning"):
        st.warning(f"批量渲染提示：{result['batch_warning']}")
    if result["errors"]:
        st.error("图表导出失败：" + "；".join(result["errors"]))
    if result.get("skipped"):
        names = "、".join(item["title"] for item in result["skipped"])
        st.warning(f"跳过 {len(result['skipped'])} 张缺图：{names}。未将占位图计入成功数量。")
    if result["exported"]:
        st.success(f"成功导出 {len(result['exported'])}/{result['requested_count']} 张有效图到 {result['output_dir']}")
    elif not result["errors"]:
        st.warning("没有可导出的有效图表，请检查数据缺口。")


def _section_grid_columns(count: int) -> int:
    if count == 3:
        return 3
    if count >= 2:
        return 2
    return 1


def _build_section_artifacts(
    section: dict[str, Any],
    chart_specs: dict[str, Any],
    frames: dict[str, pd.DataFrame],
    snapshot_offsets: list[dict[str, Any]],
    aspect: str,
    structure_anchor: str,
) -> list[ChartArtifact]:
    artifacts: list[ChartArtifact] = []
    for chart_id in section.get("charts", []):
        spec = chart_specs.get(chart_id)
        if spec is None:
            artifacts.append(build_seasonal_chart(pd.Series(dtype=float), title=f"{chart_id}: 数据缺失/未找到配置", chart_id=str(chart_id), aspect=aspect))
            continue
        artifacts.append(_chart_from_spec(chart_id, spec, frames, snapshot_offsets, aspect, structure_anchor))
    return artifacts


def _render_weekly_section(
    section: dict[str, Any],
    artifacts: list[ChartArtifact],
    output_dir: str,
    aspect: str,
) -> list[ChartArtifact]:
    title = section.get("title", section.get("id", ""))
    st.markdown(f"#### {title}")
    ready_count = sum(artifact.status == "ready" and bool(artifact.fig.data) for artifact in artifacts)
    stale_count = sum(artifact.meta.get("freshness_status") == "warning" for artifact in artifacts)
    st.caption(f"{ready_count} 张有效图 · {len(artifacts) - ready_count} 张缺图 · {stale_count} 张有滞后提示")
    actions = st.container()
    displayed = []
    section_key = str(section.get("id", title))
    for idx, artifact in enumerate(artifacts):
        render_key = f"weekly_{section_key}_{idx}_{artifact.chart_id}"
        displayed.append(_render_chart_card("weekly", artifact, output_dir, aspect, render_key=render_key))
        if idx < len(artifacts) - 1:
            st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)
    if displayed:
        with actions:
            ready = any(a.status == "ready" and a.fig.data for a in displayed)
            if st.button("复制本板块", key=f"copy_section_{section_key}", disabled=not ready):
                ok, message = _copy_section_to_clipboard(displayed, section, aspect)
                if ok:
                    st.success(message + "，可直接 Ctrl+V 粘贴。")
                else:
                    st.error(message)
    return displayed


def _render_research_selection(workbook_path, output_dir, aspect):
    from .research_workbench import weekly_pins

    pins = weekly_pins(workbook_path)
    st.subheader("本周选图")
    st.caption("保留加入时的图面、配方和观察日期。选图保存在本次会话，可单张下载或整组导出。")
    for key, artifact in list(pins.items()):
        if st.button(f"移除 · {artifact.title}", key=f"drop_{key}"):
            del pins[key]
            st.rerun()
    if pins:
        return _render_weekly_section({"id": "research_pins", "title": "研究图"}, list(pins.values()), output_dir, aspect)
    st.info("在品种行情、现货或固定头寸的图下选择「加入本周选图」。")
    return []


def _render_controls(page_type: str, workbook_path: str, on_refresh) -> tuple[str, str, str, bool]:
    weekly = page_type == "weekly"
    heading, action = st.columns([3, 1])
    heading.subheader("周报出图" if weekly else "日报出图")
    export_all = action.button("导出整份周报" if weekly else "导出整份日报", key=f"{page_type}_export_all")
    with st.expander("出图设置与工作簿"):
        left, right = st.columns(2)
        aspect = left.selectbox("图表比例", list(ASPECT_SIZES), key=f"{page_type}_aspect")
        structure_anchor = right.selectbox("结构与动态合约月份锚点", ["数据最新日期", "当前自然月"],
                                           key=f"{page_type}_structure_anchor")
        default_dir = str(Path("outputs") / "report_charts" / page_type)
        output_dir = st.text_input("导出目录", value=default_dir, key=f"{page_type}_output_dir")
        last_refresh = st.session_state.get(f"{page_type}_last_refresh", "本次会话未刷新")
        st.caption(f"数据文件：{workbook_path} ｜ 最近一次刷新：{last_refresh}")
        if st.button("重新读取工作簿", key=f"{page_type}_refresh_excel"):
            if on_refresh():
                st.session_state[f"{page_type}_last_refresh"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                st.rerun()
            else:
                st.warning("读取未完成")
    return output_dir, aspect, structure_anchor, export_all


def _report_metric_units(config, metrics):
    units = {}
    for spec in config.get("state_metrics", []):
        label = str(spec.get("label", spec.get("id", "")))
        metric = metrics.get(label)
        key = metric.name if metric is not None and metric.name else spec.get("id", label)
        units[label] = resolve_metric_metadata(str(spec.get("source", "")), str(key), label=label)["unit"]
    return units


def _saved_weekly_view(artifact, section_key, index):
    """Reapply a previously previewed chapter's year choices when exporting the entire report."""
    import hashlib
    from .season_legend import visible_season

    widget = f"report_chart_weekly_{section_key}_{index}_{artifact.chart_id}"
    saved = st.session_state.get("report_year_selections", {}).get(widget)
    if not saved or not saved.get("hidden"):
        return artifact
    token = hashlib.sha256(artifact.fig.to_json().encode()).hexdigest()[:16]
    if saved.get("chart") != token:
        return artifact
    return replace(artifact, fig=freeze_season(artifact, visible_season(artifact.fig, set(saved["hidden"]))).fig)


def _weekly_report(report_config, frames, output_dir, aspect, structure_anchor, workbook_path, export_all):
    from .research_workbench import select_polymer_weight, weekly_pins

    content = st.radio("周报内容", ["原有模板", "本周选图", "模板与选图"], horizontal=True, key="weekly_scope")
    sections = list(report_config.get("weekly", {}).get("sections", [])) if content != "本周选图" else []
    pins = list(weekly_pins(workbook_path).values()) if content != "原有模板" else []
    labels = {s["id"]: f"{s.get('title', s['id'])} · {len(s.get('charts', []))} 图" for s in sections}
    if content != "原有模板":
        labels["research_pins"] = f"本周选图 · {len(pins)} 图"
    if not labels:
        st.info("当前周报没有配置章节。")
        return []
    if len(labels) > 1:
        labels["__all__"] = "全部章节"
        selected = st.selectbox("预览章节", list(labels), format_func=labels.get, key="weekly_preview_section")
    else:
        selected = next(iter(labels))
    total = sum(len(s.get("charts", [])) for s in sections) + len(pins)
    st.caption(f"整份周报包含所选内容范围内的全部 {total} 个图位，当前章节可单独复制或导出单图。")
    chart_specs = report_config.get("charts", {})
    if any(chart_specs.get(key, {}).get("type") in {"weekly_research", "position_curve"}
           for section in sections for key in section.get("charts", [])):
        with st.expander("周报固定头寸配方"):
            weight = select_polymer_weight(st, "weekly_position_l_weight")
        chart_specs = {key: {**spec, "l_percent": weight} if spec.get("type") in {"weekly_research", "position_curve"}
                       else spec for key, spec in chart_specs.items()}

    results = []
    for section in sections:
        key = section["id"]
        visible = selected in (key, "__all__")
        if not visible and not export_all:
            continue
        artifacts = _build_section_artifacts(section, chart_specs, frames, report_config.get("snapshot_offsets", []),
                                             aspect, structure_anchor)
        if visible:
            artifacts = _render_weekly_section(section, artifacts, output_dir, aspect)
        else:
            artifacts = [_saved_weekly_view(a, key, i) for i, a in enumerate(artifacts)]
        results.extend(artifacts)
    if content != "原有模板":
        if selected in ("research_pins", "__all__"):
            results.extend(_render_research_selection(workbook_path, output_dir, aspect))
        elif export_all:
            results.extend(_saved_weekly_view(a, "research_pins", i) for i, a in enumerate(pins))
    return results


def _daily_rankings(metrics, units, output_dir, aspect, export_all):
    import hashlib
    from .chart_factory import move_leaderboard_groups

    st.markdown("#### 日度异动")
    window = st.radio("变化窗口", [1, 5, 20], format_func=lambda value: f"{value} 个有价期",
                      horizontal=True, key="daily_move_window")
    table = build_move_leaderboard(metrics, window, units=units)
    groups = dict(move_leaderboard_groups(table))
    if not groups:
        st.info(f"没有指标具备 {window + 1} 次有效报价。")
        return [], {f"move_leaderboard_{window}d": table}
    selected = st.selectbox("可比组", list(groups), key="daily_move_group",
                            format_func=lambda g: f"{g[0]} · 截至 {g[1]}" + (f" · {g[2]}" if g[2] else ""))
    st.caption(f"共 {len(groups)} 个报价组。整份日报导出本窗口全部组，每组一张图；每组最多列出 12 项。")
    results = []
    for key, group in groups.items():
        if key != selected and not export_all:
            continue
        unit, date, single = key
        token = hashlib.sha256(f"{unit}|{single}".encode()).hexdigest()[:8]
        chart_id = f"move_leaderboard_{window}d_{date}_{token}"
        artifact = build_move_leaderboard_chart(metrics, window, chart_id, aspect, table=group)
        if key == selected:
            artifact = _render_chart_card("daily", artifact, output_dir, aspect)
        results.append(artifact)
    return results, {f"move_leaderboard_{window}d": table}


def render_report_page(
    page_type: str,
    workbook_path: str,
    sources: dict[str, pd.DataFrame],
    portfolios: pd.DataFrame,
    basis_formula_df: pd.DataFrame,
    merged_for_formula: pd.DataFrame,
    strategy_df: pd.DataFrame,
    report_config: dict[str, Any],
    on_refresh,
) -> None:
    frames = _report_frames(sources, portfolios, basis_formula_df, merged_for_formula, strategy_df)
    output_dir, aspect, structure_anchor, export_all = _render_controls(page_type, workbook_path, on_refresh)
    structure_view = st.radio("结构图横轴", list(STRUCTURE_VIEWS), format_func=STRUCTURE_VIEWS.get,
                              horizontal=True, key=f"{page_type}_structure_view")
    date_indices = [frame.index for frame in sources.values() if not frame.empty and isinstance(frame.index, pd.DatetimeIndex)]
    season_window = {}
    if date_indices:
        with st.expander("模板季节图时间区间"):
            season_window = season_controls(f"{page_type}_season", min(idx.min() for idx in date_indices),
                                           max(idx.max() for idx in date_indices))
            if season_window is None:
                return
    report_config = {**report_config, "charts": {key: {**spec, "structure_view": structure_view, "season_window": season_window}
                     for key, spec in report_config["charts"].items()}}
    metrics = _metric_series_map(report_config, frames)
    units = _report_metric_units(report_config, metrics)
    tables = {}
    if page_type == "weekly":
        results = _weekly_report(report_config, frames, output_dir, aspect, structure_anchor, workbook_path, export_all)
    else:
        results, tables = _daily_rankings(metrics, units, output_dir, aspect, export_all)
        seen = set()
        for section in report_config.get("daily", {}).get("sections", []):
            unique = [chart for chart in section.get("charts", []) if chart not in seen]
            if not unique:
                continue
            st.markdown(f"#### {section.get('title', section.get('id', ''))}")
            if section.get("description"):
                st.caption(str(section["description"]))
            artifacts = _build_section_artifacts({**section, "charts": unique}, report_config.get("charts", {}),
                                                 frames, report_config.get("snapshot_offsets", []), aspect,
                                                 structure_anchor)
            for artifact in artifacts:
                seen.add(artifact.chart_id)
                results.append(_render_chart_card("daily", artifact, output_dir, aspect))

    show_tables = st.checkbox("查看状态矩阵与数据覆盖", key=f"{page_type}_show_tables")
    if show_tables or export_all:
        reference = _reference_date(metrics)
        state_matrix = build_state_matrix(metrics, reference_date=reference)
        freshness = _freshness_report(report_config, frames)
        tables.update(state_matrix=state_matrix, freshness_report=freshness)
        if show_tables:
            st.markdown("#### 状态矩阵")
            st.dataframe(state_matrix, use_container_width=True, hide_index=True)
            st.markdown("#### 数据覆盖")
            st.dataframe(freshness, use_container_width=True, hide_index=True)
            if page_type == "daily":
                st.markdown("#### 客观提示")
                st.dataframe(_objective_notes(metric_raw_snapshots(metrics, reference_date=reference)),
                             use_container_width=True, hide_index=True)
    if export_all:
        if not results:
            st.warning("当前内容范围内没有可导出的图表。")
            return
        if page_type == "weekly":
            tables.update({f"move_leaderboard_{n}d": build_move_leaderboard(metrics, n, units=units)
                           for n in (1, 5, 20)})
        _show_export_result(export_report_charts(page_type, output_dir, chart_results=results, tables=tables))
