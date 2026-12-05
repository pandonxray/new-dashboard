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


def _resolve_dynamic_tenor(rule: dict[str, Any] | None) -> tuple[str, str]:
    rule = rule or {}
    offset = int(rule.get("offset", 0))
    selected_offset = offset
    tenor = _relative_month_tenor(offset)
    avoid = {_normalize_tenor(item) for item in rule.get("avoid", [])}
    if tenor in avoid:
        selected_offset = int(rule.get("fallback_offset", offset + 1))
        tenor = _relative_month_tenor(selected_offset)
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


def _resolve_leg_series(leg: dict[str, Any], frames: dict[str, pd.DataFrame]) -> tuple[str, pd.Series, dict[str, str]]:
    frame = frames.get(str(leg.get("source", "")), pd.DataFrame())
    if frame is None or frame.empty:
        return "", pd.Series(dtype=float), {}
    if leg.get("family"):
        tenor = _normalize_tenor(leg.get("tenor", ""))
        month_label = ""
        if "tenor_offset" in leg:
            tenor = _relative_month_tenor(int(leg.get("tenor_offset", 0)))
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


def _build_derived_spread(spec: dict[str, Any], frames: dict[str, pd.DataFrame]) -> tuple[str, pd.Series, str]:
    left_name, left, left_meta = _resolve_leg_series(spec.get("left", {}), frames)
    right_name, right, right_meta = _resolve_leg_series(spec.get("right", {}), frames)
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


def _prepare_seasonal_spec(spec: dict[str, Any]) -> tuple[dict[str, Any], str]:
    prepared = dict(spec)
    title = str(prepared.get("title", "seasonal"))
    if prepared.get("dynamic_tenor"):
        tenor, month_label = _resolve_dynamic_tenor(prepared.get("dynamic_tenor"))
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
    if chart_type == "seasonal":
        prepared, seasonal_title = _prepare_seasonal_spec(spec)
        source_name, series = _resolve_series(prepared, frames)
        artifact = build_seasonal_chart(series, title=seasonal_title, chart_id=chart_id, aspect=aspect)
        artifact.source_series = source_name
        artifact = _attach_metric_metadata(artifact, source, source_name or chart_id, seasonal_title, source_name or chart_id, frame=frame)
        return _attach_freshness_diagnostics(artifact, [(source, source_name or chart_id, series)], frames)
    if chart_type == "seasonal_spread":
        spread_title, series, source_name = _build_derived_spread(spec, frames)
        title = spread_title or title
        artifact = build_seasonal_chart(series, title=title, chart_id=chart_id, aspect=aspect)
        artifact.source_series = source_name
        metadata_source = str(spec.get("left", {}).get("source", "derived"))
        artifact = _attach_metric_metadata(artifact, metadata_source, source_name or chart_id, title, source_name or chart_id)
        leg_inputs: list[tuple[str, str, pd.Series]] = []
        for leg_key in ("left", "right"):
            leg = spec.get(leg_key, {})
            leg_name, leg_series, _ = _resolve_leg_series(leg, frames)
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


def _truncate_text(text: str, limit: int = 34) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _paste_fit(canvas: Image.Image, image: Image.Image, box: tuple[int, int, int, int]) -> None:
    left, top, right, bottom = box
    max_width = max(right - left, 1)
    max_height = max(bottom - top, 1)
    fitted = image.convert("RGB").copy()
    fitted.thumbnail((max_width, max_height), Image.Resampling.LANCZOS)
    x = left + (max_width - fitted.width) // 2
    y = top + (max_height - fitted.height) // 2
    canvas.paste(fitted, (x, y))


def _build_section_contact_sheet(
    artifacts: list[ChartArtifact],
    section_title: str,
    description: str,
    aspect: str,
) -> Image.Image:
    base_width, base_height = ASPECT_SIZES.get(aspect, ASPECT_SIZES["PPT 16:9"])
    scale = 2
    width, height = base_width * scale, base_height * scale
    canvas = Image.new("RGB", (width, height), "#ffffff")
    draw = ImageDraw.Draw(canvas)
    title_font = _font(42, bold=True)
    label_font = _font(22, bold=True)

    margin = 56
    header_h = 104
    gap = 26
    footer_h = 28
    count = max(len(artifacts), 1)
    columns = 2 if count in (2, 4) else 3 if count == 3 else min(count, 2)
    rows = math.ceil(count / columns)
    grid_w = width - margin * 2
    grid_h = height - header_h - footer_h - margin
    tile_w = int((grid_w - gap * (columns - 1)) / columns)
    tile_h = int((grid_h - gap * (rows - 1)) / rows)

    draw.text((margin, 34), section_title, fill="#243447", font=title_font)

    for idx, artifact in enumerate(artifacts):
        row, col = divmod(idx, columns)
        x0 = margin + col * (tile_w + gap)
        y0 = header_h + row * (tile_h + gap)
        x1 = x0 + tile_w
        y1 = y0 + tile_h
        draw.rounded_rectangle((x0, y0, x1, y1), radius=18, fill="#ffffff", outline="#e8e8e8", width=1)
        label = _truncate_text(artifact.title, 36)
        draw.text((x0 + 18, y0 + 14), label, fill="#243447", font=label_font)
        try:
            png_bytes = _figure_to_png_bytes(artifact.fig, aspect=aspect, scale=2)
            image = Image.open(io.BytesIO(png_bytes))
            _paste_fit(canvas, image, (x0 + 16, y0 + 56, x1 - 16, y1 - 14))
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
    view = show_chart(
        artifact.fig,
        key=f"report_chart_{element_key}",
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
    st.markdown(f"### {'周报出图' if page_type == 'weekly' else '日报出图'}")
    col1, col2, col3, col4, col5 = st.columns([1, 1, 1.2, 2, 1])
    with col1:
        if st.button("重新读取工作簿", key=f"{page_type}_refresh_excel"):
            ok = on_refresh()
            st.session_state[f"{page_type}_last_refresh"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            st.success("已重新读取" if ok else "读取未完成")
            st.rerun()
    with col2:
        aspect = st.selectbox("图表比例", list(ASPECT_SIZES), key=f"{page_type}_aspect")
    with col3:
        structure_anchor = st.selectbox(
            "结构月份锚点",
            ["数据最新日期", "当前自然月"],
            key=f"{page_type}_structure_anchor",
        )
    with col4:
        default_dir = str(Path("outputs") / "report_charts" / page_type)
        output_dir = st.text_input("导出目录", value=default_dir, key=f"{page_type}_output_dir")
    with col5:
        export_all = st.button("导出本页所有图", key=f"{page_type}_export_all")
    last_refresh = st.session_state.get(f"{page_type}_last_refresh", "本次会话未刷新")
    st.caption(f"数据文件：{workbook_path} ｜ 最近一次刷新：{last_refresh}")
    return output_dir, aspect, structure_anchor, export_all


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

    pinned = []
    if page_type == "weekly":
        scope = st.radio("周报内容", ["原有模板", "本周选图", "模板与选图"], horizontal=True, key="weekly_scope")
        if scope != "原有模板":
            pinned = _render_research_selection(workbook_path, output_dir, aspect)
        if scope == "本周选图":
            if export_all and pinned:
                _show_export_result(export_report_charts("weekly", output_dir, chart_results=pinned))
            return
    metrics = _metric_series_map(report_config, frames)
    ref_date = _reference_date(metrics)
    state_matrix = build_state_matrix(metrics, reference_date=ref_date)
    freshness = _freshness_report(report_config, frames)
    raw = metric_raw_snapshots(metrics, reference_date=ref_date)
    leaderboards = {f"move_leaderboard_{window}d": build_move_leaderboard(metrics, window) for window in (1, 5, 20)}

    st.markdown("#### 顶部状态矩阵")
    st.dataframe(state_matrix, use_container_width=True, hide_index=True)

    if page_type == "daily":
        st.markdown("#### 数据新鲜度")
        st.dataframe(freshness, use_container_width=True, hide_index=True)
        st.markdown("#### 日度变化排行榜")
        cols = st.columns(3)
        for col, window in zip(cols, (1, 5, 20)):
            with col:
                table = leaderboards[f"move_leaderboard_{window}d"].copy()
                if table.empty:
                    st.info(f"{window}D样本不足")
                else:
                    st.caption(f"{window}D变化")
                    st.dataframe(table, use_container_width=True, hide_index=True)
        st.markdown("#### 客观提示")
        st.dataframe(_objective_notes(raw), use_container_width=True, hide_index=True)

    chart_results: list[ChartArtifact] = list(pinned)
    if page_type == "daily":
        for window in (1, 5, 20):
            chart_results.append(build_move_leaderboard_chart(metrics, window, chart_id=f"move_leaderboard_{window}d", aspect=aspect))

    page_cfg = report_config.get(page_type, {})
    chart_specs = report_config.get("charts", {})
    snapshot_offsets = report_config.get("snapshot_offsets", [])
    for section in page_cfg.get("sections", []):
        if page_type == "weekly":
            section_artifacts = _build_section_artifacts(
                section,
                chart_specs,
                frames,
                snapshot_offsets,
                aspect,
                structure_anchor,
            )
            chart_results.extend(_render_weekly_section(section, section_artifacts, output_dir, aspect))
            continue

        st.markdown(f"#### {section.get('title', section.get('id', ''))}")
        if section.get("description"):
            st.caption(str(section.get("description")))
        section_key = str(section.get("id", "section"))
        for chart_idx, chart_id in enumerate(section.get("charts", [])):
            spec = chart_specs.get(chart_id)
            if spec is None:
                st.info(f"{chart_id}: 数据缺失/未找到配置")
                continue
            artifact = _chart_from_spec(chart_id, spec, frames, snapshot_offsets, aspect, structure_anchor)
            render_key = f"{page_type}_{section_key}_{chart_idx}_{chart_id}"
            chart_results.append(_render_chart_card(page_type, artifact, output_dir, aspect, render_key=render_key))

    tables = {
        "state_matrix": state_matrix,
        "freshness_report": freshness,
        **leaderboards,
    }
    if export_all:
        result = export_report_charts(page_type, output_dir, chart_results=chart_results, tables=tables)
        _show_export_result(result)
