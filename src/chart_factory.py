from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .monthly_research import delivery_axis
from .risk_engine import percentile_of_value, zscore_of_value
from .seasonal_engine import remove_feb29, season_axis_range, seasonal_matrix, seasonal_sample, seasonal_stats
from .static_export import configure_static_export_browser


CURRENT_INK = "#075585"
SEASON_CURRENT_INK = "#BD3042"
SEASON_YEAR_INKS = ("#427EAD", "#338673", "#987028", "#8065A0", "#55899A", "#89674E", "#637C4A", "#69738D")
HISTORY_INKS = ("#6289a3", "#799db2", "#8fabbc", "#a0b8c5", "#b0c4cf", "#bacbd4", "#c3d1d9")
HISTORY_DASHES = ("solid", "dash", "solid", "dash", "dot", "dashdot", "dot")
SEASONAL_MEAN_COLOR = "#768895"
SEASONAL_BAND_COLOR = "rgba(112, 140, 156, 0.08)"
SEASONAL_IQR_COLOR = "rgba(108, 147, 171, 0.09)"


def comparison_line(lag: int, current: bool, seasonal: bool = False) -> dict:
    if seasonal:
        if current:
            return dict(color=SEASON_CURRENT_INK, width=4, dash="solid")
        index = max(lag - 1, 0)
        return dict(color=SEASON_YEAR_INKS[index % len(SEASON_YEAR_INKS)], width=1.7,
                    dash=("solid", "dash", "dot")[index // len(SEASON_YEAR_INKS) % 3])
    if current:
        return dict(color=CURRENT_INK, width=4, dash="solid")
    step = min(int(np.searchsorted([2, 5, 10, 21, 45, 100], lag)), len(HISTORY_INKS) - 1)
    return dict(color=HISTORY_INKS[step], width=1.65, dash=HISTORY_DASHES[step])


ASPECT_SIZES = {
    "PPT 16:9": (1280, 720),
    "Dashboard 宽屏": (1600, 900),
}


@dataclass
class ChartArtifact:
    chart_id: str
    title: str
    fig: go.Figure
    meta: dict[str, Any] = field(default_factory=dict)
    status: str = "ready"
    message: str = ""
    source_series: str = ""


@dataclass(frozen=True)
class CurveEnd:
    x: Any
    date: pd.Timestamp
    value: float
    color: str
    primary: bool = False
    group: str | None = None


def label_curve_ends(fig: go.Figure, ends: list[CurveEnd], low: float, high: float) -> None:
    """Anchor tags in data coordinates, staggering close values in screen pixels."""
    if not ends:
        return
    if any(end.group for end in ends):
        metadata = dict(fig.layout.meta or {})
        metadata["season_ends"] = [
            dict(x=end.x.isoformat() if isinstance(end.x, pd.Timestamp) else end.x,
                 date=end.date.date().isoformat(), value=end.value, color=end.color, primary=end.primary, group=end.group)
            for end in ends if end.group
        ]
        fig.update_layout(meta=metadata)
        # Keep all dated quotes in metadata for the legend and MCP, but label just the latest visible one.
        ends = [max(ends, key=lambda end: end.date)]
        current_end = ends[0] if ends[0].primary else None
        if current_end:
            asof_x = current_end.x.isoformat() if isinstance(current_end.x, pd.Timestamp) else current_end.x
            fig.add_shape(name="season_asof", type="line", xref="x", yref="paper",
                          x0=asof_x, x1=asof_x, y0=0, y1=1, layer="below",
                          line=dict(color="rgba(189,48,66,0.32)", width=1, dash="dot"))
    margin = fig.layout.margin
    plot_height = fig.layout.height - margin.t - margin.b
    pad = (high - low) * 0.08 if high > low else max(abs(low) * 0.02, 1)
    bottom, top = low - pad, high + pad
    fig.update_yaxes(range=[bottom, top])
    fig.update_layout(margin_r=max(margin.r or 0, 100))
    ordered = sorted(ends, key=lambda end: end.value, reverse=True)
    anchors = [(top - end.value) / (top - bottom) * plot_height for end in ordered]
    gap = min(38, (plot_height - 38) / max(len(ends) - 1, 1))
    centers = []
    for anchor in anchors:
        centers.append(max(anchor, centers[-1] + gap if centers else 19))
    centers[-1] = min(centers[-1], plot_height - 19)
    for i in reversed(range(len(centers) - 1)):
        centers[i] = min(centers[i], centers[i + 1] - gap)
    for end, anchor, center in zip(ordered, anchors, centers):
        prefix = "最新 · " if end.primary else "可见最新 · " if end.group else ""
        fig.add_annotation(
            x=end.x.isoformat() if isinstance(end.x, pd.Timestamp) else end.x,
            y=end.value, xref="x", yref="y", name=end.group,
            text=f"{prefix}{end.date:%Y-%m-%d}<br><b>{end.value:,.2f}</b>",
            showarrow=True, arrowhead=0, arrowwidth=1, arrowcolor=end.color,
            ax=12, ay=round(center - anchor), xanchor="left", yanchor="middle", align="left",
            font=dict(size=11 if end.primary else 10,
                      color="white" if end.primary else "#516d7e" if end.color in HISTORY_INKS else end.color),
            bgcolor=end.color if end.primary else "#ffffff",
            bordercolor=end.color, borderwidth=1, borderpad=3, captureevents=False,
        )


def _clean_series(series: pd.Series | None) -> pd.Series:
    if series is None:
        return pd.Series(dtype=float)
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if not isinstance(clean.index, pd.DatetimeIndex):
        clean.index = pd.to_datetime(clean.index, errors="coerce")
        clean = clean[clean.index.notna()]
    return clean.sort_index()


def _format_number(value: Any, digits: int = 2) -> str:
    if value is None or pd.isna(value):
        return "N/A"
    try:
        return f"{float(value):,.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _format_percent(value: Any) -> str:
    if value is None or pd.isna(value):
        return "N/A"
    return f"{float(value):.1f}%"


def _delta(series: pd.Series, observations: int) -> float:
    clean = _clean_series(series)
    if len(clean) <= observations:
        return np.nan
    return float(clean.iloc[-1] - clean.iloc[-observations - 1])


def _full_window_percentile(clean: pd.Series, years: int) -> float:
    size = 252 * years
    if len(clean) < size:
        return np.nan
    return percentile_of_value(clean, float(clean.iloc[-1]), size)


def _metric_snapshot(label: str, series: pd.Series, reference_date: pd.Timestamp | None = None) -> dict[str, Any]:
    clean = _clean_series(series)
    if clean.empty:
        return {
            "指标": label,
            "最新值": "数据缺失",
            "1D变化": "N/A",
            "5D变化": "N/A",
            "20D变化": "N/A",
            "1Y分位": "N/A",
            "3Y分位": "N/A",
            "5Y分位": "N/A",
            "Z-score": "N/A",
            "季节性偏离": "N/A",
            "数据日期": "N/A",
            "数据状态": "数据缺失",
            "_raw": {},
        }

    latest_date = clean.index.max()
    latest_value = float(clean.iloc[-1])
    seasonal = seasonal_stats(clean, years=5)
    ref = pd.Timestamp(reference_date) if reference_date is not None else latest_date
    lag_days = int(max((ref.normalize() - latest_date.normalize()).days, 0))
    status = "正常" if lag_days <= 1 else f"数据滞后{lag_days}天"
    raw = {
        "latest": latest_value,
        "d1": _delta(clean, 1),
        "d5": _delta(clean, 5),
        "d20": _delta(clean, 20),
        "pct_1y": _full_window_percentile(clean, 1),
        "pct_3y": _full_window_percentile(clean, 3),
        "pct_5y": _full_window_percentile(clean, 5),
        "zscore": zscore_of_value(clean, latest_value, min(60, len(clean))),
        "seasonal_deviation": seasonal.get("seasonal_deviation", np.nan),
        "latest_date": latest_date.date().isoformat(),
        "status": status,
    }
    return {
        "指标": label,
        "最新值": _format_number(raw["latest"]),
        "1D变化": _format_number(raw["d1"]),
        "5D变化": _format_number(raw["d5"]),
        "20D变化": _format_number(raw["d20"]),
        "1Y分位": _format_percent(raw["pct_1y"]),
        "3Y分位": _format_percent(raw["pct_3y"]),
        "5Y分位": _format_percent(raw["pct_5y"]),
        "Z-score": _format_number(raw["zscore"]),
        "季节性偏离": _format_number(raw["seasonal_deviation"]),
        "数据日期": raw["latest_date"],
        "数据状态": status,
        "_raw": raw,
    }


def _apply_report_layout(fig: go.Figure, title: str, aspect: str = "PPT 16:9", showlegend: bool = True) -> go.Figure:
    width, height = ASPECT_SIZES.get(aspect, ASPECT_SIZES["PPT 16:9"])
    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor="center", font=dict(size=24, color="#3f3f3f")),
        width=width,
        height=height,
        paper_bgcolor="white",
        plot_bgcolor="white",
        margin=dict(l=64, r=36, t=74, b=92),
        font=dict(family="Microsoft YaHei, Arial, sans-serif", size=14, color="#555555"),
        legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5),
        showlegend=showlegend,
        xaxis=dict(showgrid=False, zeroline=False, tickfont=dict(size=13)),
        yaxis=dict(gridcolor="#d8d8d8", zeroline=False, tickfont=dict(size=13)),
    )
    return fig


def _placeholder_chart(chart_id: str, title: str, message: str, aspect: str = "PPT 16:9") -> ChartArtifact:
    fig = go.Figure()
    fig.add_annotation(text=message, x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False, font=dict(size=22, color="#777777"))
    _apply_report_layout(fig, title, aspect=aspect, showlegend=False)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return ChartArtifact(chart_id=chart_id, title=title, fig=fig, status="missing", message=message)


def build_seasonal_chart(
    series: pd.Series,
    title: str,
    mode: str = "price",
    chart_id: str = "seasonal",
    aspect: str = "PPT 16:9",
    years: int | None = 5,
    show_mean: bool = True,
    show_iqr: bool = True,
    show_decile_band: bool = True,
    start_date=None,
    end_date=None,
    months=(1, 12),
) -> ChartArtifact:
    raw = _clean_series(series)
    if raw.empty:
        return _placeholder_chart(chart_id, title, "数据缺失/未找到序列", aspect)
    seasonal_source = seasonal_sample(remove_feb29(raw.to_frame("value"))["value"], years, start_date, end_date, months)
    if seasonal_source.empty:
        return _placeholder_chart(chart_id, title, "所选日期和月份内没有有效报价", aspect)
    clean = seasonal_source
    matrix = seasonal_matrix(clean, years=None, interpolate=True)
    if matrix.empty:
        return _placeholder_chart(chart_id, title, "数据缺失/季节性样本不足", aspect)

    plot_index = pd.to_datetime("2001-" + matrix.index.astype(str)).to_pydatetime().tolist()
    current_year = int(clean.index.max().year)
    fig = go.Figure()
    history_matrix = matrix.drop(columns=[current_year], errors="ignore")
    history_year_count = int(history_matrix.shape[1])

    if show_decile_band and history_year_count >= 3:
        q10 = history_matrix.quantile(0.10, axis=1)
        q90 = history_matrix.quantile(0.90, axis=1)
        fig.add_trace(go.Scatter(x=plot_index, y=q10, legendgroup="decile", meta={"quantile": .1}, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(
            go.Scatter(
                x=plot_index,
                y=q90, legendgroup="decile", meta={"quantile": .9},
                mode="lines",
                fill="tonexty",
                fillcolor=SEASONAL_BAND_COLOR,
                line=dict(width=0),
                name="10%-90%",
                hoverinfo="skip",
            )
        )
    if show_iqr and history_year_count >= 3:
        q25 = history_matrix.quantile(0.25, axis=1)
        q75 = history_matrix.quantile(0.75, axis=1)
        fig.add_trace(go.Scatter(x=plot_index, y=q25, legendgroup="iqr", meta={"quantile": .25}, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(
            go.Scatter(
                x=plot_index,
                y=q75, legendgroup="iqr", meta={"quantile": .75},
                mode="lines",
                fill="tonexty",
                fillcolor=SEASONAL_IQR_COLOR,
                line=dict(width=0),
                name="25%-75%",
                hoverinfo="skip",
            )
        )
    if show_mean and history_year_count >= 1:
        fig.add_trace(
            go.Scatter(
                x=plot_index,
                y=history_matrix.mean(axis=1),
                mode="lines",
                name="历史均值", legendgroup="mean",
                line=dict(color=SEASONAL_MEAN_COLOR, width=1.4, dash="dash"),
                customdata=[str(key) for key in matrix.index],
                hovertemplate="日期 %{customdata}<br>历史均值: %{y:,.2f}<extra></extra>",
            )
        )

    ends = []
    for year in sorted(matrix.columns):
        year_int = int(year)
        group = str(year_int)
        lag = current_year - year_int
        line = comparison_line(lag, lag == 0, seasonal=True)
        observed = seasonal_source.loc[seasonal_source.index.year == year_int]
        quoted_days = set(observed.index.strftime("%m-%d"))
        fig.add_trace(go.Scatter(
            x=plot_index, y=matrix[year], mode="lines", name=group, legendgroup=group, legendrank=lag,
            line=line, connectgaps=False, customdata=[f"{year_int}-{key}" for key in matrix.index],
            text=["实际报价" if key in quoted_days else "线性插值（当日无报价）" for key in matrix.index],
            hovertemplate=f"日期 %{{customdata}}<br>%{{text}}　%{{y:,.2f}}<extra>{year_int}</extra>",
        ))
        if not observed.empty:
            last = observed.index[-1]
            ends.append(CurveEnd(last.replace(year=2001), last, float(observed.iloc[-1]), line["color"], lag == 0, group))

    latest_date = clean.index.max()
    latest_key = latest_date.strftime("%m-%d")
    latest_x = pd.to_datetime(f"2001-{latest_key}", errors="coerce")
    if latest_key in matrix.index and pd.notna(latest_x):
        latest_x = latest_x.to_pydatetime()
        fig.add_trace(
            go.Scatter(
                x=[latest_x],
                y=[float(clean.iloc[-1])],
                mode="markers",
                name="最新点",
                legendgroup=str(current_year), marker=dict(color=SEASON_CURRENT_INK, size=13, line=dict(color="white", width=2)),
                showlegend=False,
                customdata=[latest_date.date().isoformat()],
                hovertemplate="日期 %{customdata}<br>最新值: %{y:,.2f}<extra></extra>",
            )
        )

    _apply_report_layout(fig, title, aspect=aspect)
    # Trailing changes and percentiles use uninterrupted price history as of the displayed quote.
    meta = _metric_snapshot(title, raw.loc[:latest_date])["_raw"]
    comparison = history_matrix.loc[latest_key].dropna() if latest_key in history_matrix.index else pd.Series(dtype=float)
    meta["seasonal_deviation"] = float(clean.iloc[-1] - comparison.mean()) if not comparison.empty else np.nan
    subtitle = (
        f"{clean.index.min():%Y-%m-%d} 至 {latest_date:%Y-%m-%d} · {len(matrix.columns)} 个年份  |  "
        f"最新值 {_format_number(meta.get('latest'), 1)}  |  "
        f"5D {_format_number(meta.get('d5'), 1)}  |  "
        f"3Y分位 {_format_percent(meta.get('pct_3y'))}  |  "
        f"季节性偏离 {_format_number(meta.get('seasonal_deviation'), 1)}"
    )
    fig.update_layout(
        title=dict(
            text=f"{title}<br><sup>{subtitle}</sup>",
            x=0.02,
            xanchor="left",
            font=dict(size=22, color="#243447"),
        ),
        margin=dict(l=54, r=24, t=92, b=100),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.09,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(255,255,255,0.70)",
            borderwidth=0,
            font=dict(size=11),
            itemwidth=30,
        ),
        hovermode="x unified",
        hoverlabel=dict(namelength=-1),
    )
    fig.update_xaxes(
        tickformat="%b",
        hoverformat="%m-%d",
        dtick="M1",
        title_text="",
        range=season_axis_range(2001, months),
        automargin=False,
        gridcolor="rgba(36, 52, 71, 0.05)",
        linecolor="rgba(36, 52, 71, 0.16)",
        ticks="outside",
        tickfont=dict(size=12),
    )
    fig.update_yaxes(
        title_text="",
        automargin=False,
        gridcolor="rgba(36, 52, 71, 0.10)",
        zeroline=False,
        linecolor="rgba(36, 52, 71, 0.16)",
        ticks="outside",
        tickfont=dict(size=12),
    )
    fig.update_layout(meta=dict(season_current=current_year))
    label_curve_ends(fig, ends, matrix.min().min(), matrix.max().max())
    meta.update(
        {
            "mode": mode,
            "source_series": getattr(series, "name", "") or title,
            "history_years": history_year_count,
            "display_years": list(map(int, matrix.columns)),
            "window_start": clean.index.min().date().isoformat(), "window_end": latest_date.date().isoformat(),
            "season_months": list(months),
        }
    )
    return ChartArtifact(chart_id=chart_id, title=title, fig=fig, meta=meta, source_series=meta["source_series"])


def _nearest_snapshot_date(index: pd.DatetimeIndex, target: pd.Timestamp) -> pd.Timestamp | None:
    valid = pd.DatetimeIndex(index.dropna()).sort_values()
    if valid.empty:
        return None
    prior = valid[valid <= target]
    if not prior.empty:
        return prior[-1]
    return None


def _snapshot_date_for_offset(index: pd.DatetimeIndex, latest_date: pd.Timestamp, offset: Mapping[str, Any]) -> pd.Timestamp | None:
    valid = pd.DatetimeIndex(index.dropna()).sort_values()
    valid = valid[valid <= pd.Timestamp(latest_date)]
    if valid.empty:
        return None
    observations = offset.get("observations")
    if observations is not None:
        lookback = max(int(observations), 0)
        return valid[-lookback - 1] if len(valid) > lookback else None
    days = int(offset.get("days", 0))
    target = pd.Timestamp(latest_date) - pd.DateOffset(months=int(offset.get("months", 0)), days=days)
    return _nearest_snapshot_date(valid, target)


def _rolling_month_tenors(reference_date: pd.Timestamp | None = None, count: int = 12) -> list[str]:
    anchor = pd.Timestamp(reference_date or pd.Timestamp.today())
    start_month = int(anchor.month)
    return [f"{((start_month - 1 + offset) % 12) + 1:02d}" for offset in range(max(count, 1))]


def _normalize_tenor(tenor: Any) -> str:
    text = str(tenor).strip()
    return text.zfill(2) if text.isdigit() and len(text) <= 2 else text


def _resolve_tenor_order(
    tenors: list[str],
    tenor_mode: str | None = None,
    tenor_count: int = 12,
    reference_date: pd.Timestamp | None = None,
) -> list[str]:
    if tenor_mode in {"rolling_month", "data_latest_month", "front_month"}:
        return _rolling_month_tenors(reference_date, count=tenor_count)
    if tenor_mode in {"current_month", "calendar_month"}:
        return _rolling_month_tenors(pd.Timestamp.today(), count=tenor_count)
    return [_normalize_tenor(item) for item in tenors]


def _column_for_tenor(prefix: str, tenor: str, columns: pd.Index) -> str | None:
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
            return colset[candidate]
    return None


def _latest_family_date(data: pd.DataFrame, prefix: str, tenors: list[str]) -> pd.Timestamp | None:
    probe_tenors = list(dict.fromkeys([*[_normalize_tenor(item) for item in tenors], *[f"{month:02d}" for month in range(1, 13)]]))
    family_columns = [
        column
        for tenor in probe_tenors
        if (column := _column_for_tenor(prefix, tenor, data.columns)) is not None
    ]
    if not family_columns:
        return None
    family_frame = data[list(dict.fromkeys(family_columns))].dropna(how="all")
    return pd.Timestamp(family_frame.index.max()) if not family_frame.empty else None


def _snapshot_label(base_label: str, date: pd.Timestamp) -> str:
    return f"{date.year}/{date.month}/{date.day} {base_label}"


def _structure_metrics(
    tenors: list[str],
    latest_values: list[float | None],
    week_values: list[float | None] | None = None,
) -> dict[str, Any]:
    latest = pd.Series(latest_values, index=tenors, dtype="float64")
    available = latest.dropna()
    metrics: dict[str, Any] = {
        "near_slope": np.nan,
        "m_to_m2": np.nan,
        "curve_high": "N/A",
        "curve_low": "N/A",
        "week_mean_change": np.nan,
        "near_slope_week_change": np.nan,
    }
    if len(latest) >= 2 and pd.notna(latest.iloc[0]) and pd.notna(latest.iloc[1]):
        metrics["near_slope"] = float(latest.iloc[1] - latest.iloc[0])
    if len(latest) >= 3 and pd.notna(latest.iloc[0]) and pd.notna(latest.iloc[2]):
        metrics["m_to_m2"] = float(latest.iloc[2] - latest.iloc[0])
    if not available.empty:
        high_tenor = str(available.idxmax())
        low_tenor = str(available.idxmin())
        metrics["curve_high"] = f"{high_tenor}月 {_format_number(available.max(), 1)}"
        metrics["curve_low"] = f"{low_tenor}月 {_format_number(available.min(), 1)}"

    if week_values is not None:
        week = pd.Series(week_values, index=tenors, dtype="float64")
        aligned = pd.concat([latest.rename("latest"), week.rename("week")], axis=1).dropna()
        if not aligned.empty:
            metrics["week_mean_change"] = float((aligned["latest"] - aligned["week"]).mean())
        if len(week) >= 2 and all(pd.notna(value) for value in [latest.iloc[0], latest.iloc[1], week.iloc[0], week.iloc[1]]):
            latest_slope = float(latest.iloc[1] - latest.iloc[0])
            week_slope = float(week.iloc[1] - week.iloc[0])
            metrics["near_slope_week_change"] = latest_slope - week_slope
    return metrics


def apply_structure_axis(fig, axis, view):
    rolling = view == "rolling"
    months = [str(row["month"]) + "月" for row in axis]
    labels = [row["relative_month"] + "<br>" + month for row, month in zip(axis, months)] if rolling else months
    xs = list(range(len(axis)))
    fig.update_xaxes(type="linear", title_text="", tickmode="array", tickvals=xs, ticktext=labels,
                     tickangle=0, range=[-0.45, len(axis) - 0.55])
    if rolling and len(axis) >= 6:
        for sector, name in enumerate(("近端", "中段", "远端")):
            slots = [i for i, row in enumerate(axis) if row["offset"] // 4 == sector]
            if not slots:
                continue
            left, right = slots[0] - 0.5, slots[-1] + 0.5
            fig.add_vrect(x0=left, x1=right, fillcolor=("rgba(53,115,156,.055)" if sector != 1
                           else "rgba(53,115,156,.018)"), line_width=0, layer="below")
            fig.add_annotation(x=(left + right) / 2, y=1.015, xref="x", yref="paper", text=name,
                               yanchor="bottom", showarrow=False, font=dict(size=11, color="#627886"))
    fig.update_layout(meta={**(fig.layout.meta or {}), "structure_view": view})


def _structure_card_metrics(axis, latest, previous):
    if not latest:
        return {}
    by_offset = {row["offset"]: i for i, row in enumerate(axis)}
    anchor_month = (int(axis[0]["month"]) - axis[0]["offset"] - 1) % 12 + 1
    full_months = [f"{(anchor_month - 1 + i) % 12 + 1:02d}" for i in range(12)]
    def ordered(values):
        return [values[by_offset[i]] if i in by_offset else None for i in range(12)]
    return _structure_metrics(full_months, ordered(latest), ordered(previous) if previous else None)


def build_curve_snapshot_chart(
    curve_family: str,
    tenors: list[str],
    snapshot_offsets: list[dict[str, Any]],
    frame: pd.DataFrame,
    title: str | None = None,
    chart_id: str = "curve_snapshot",
    aspect: str = "PPT 16:9",
    display_family: str | None = None,
    tenor_mode: str | None = None,
    tenor_count: int = 12,
    structure_view: str = "rolling",
) -> ChartArtifact:
    if frame is None or frame.empty:
        return _placeholder_chart(chart_id, title or curve_family, "数据缺失/未找到序列", aspect)
    data = frame.copy()
    if not isinstance(data.index, pd.DatetimeIndex):
        data.index = pd.to_datetime(data.index, errors="coerce")
        data = data[data.index.notna()]
    data = data.sort_index()
    frame_latest_date = _latest_family_date(data, curve_family, tenors)
    if frame_latest_date is None or pd.isna(frame_latest_date):
        return _placeholder_chart(chart_id, title or curve_family, "数据缺失/未找到序列", aspect)

    family_label = display_family or curve_family
    plot_tenors = _resolve_tenor_order(tenors, tenor_mode=tenor_mode, tenor_count=tenor_count, reference_date=frame_latest_date)
    anchor = pd.Timestamp.today() if tenor_mode in {"calendar_month", "current_month"} else frame_latest_date
    axis = delivery_axis(plot_tenors, anchor, structure_view)
    plot_tenors = [row["month"] for row in axis]
    hover_months = [f"{row['relative_month']} · {row['month']}月" for row in axis]
    columns = [_column_for_tenor(curve_family, tenor, data.columns) for tenor in plot_tenors]
    if not any(columns):
        return _placeholder_chart(chart_id, title or f"{family_label}期限结构", "数据缺失/未找到序列", aspect)
    valid_columns = [col for col in columns if col is not None]
    valid_frame = data[valid_columns].dropna(how="all")
    latest_date = valid_frame.index.max() if not valid_frame.empty else None
    if latest_date is None or pd.isna(latest_date):
        return _placeholder_chart(chart_id, title or f"{family_label}期限结构", "数据缺失/未找到序列", aspect)

    fig = go.Figure()
    manifest_dates: list[str] = []
    snapshot_values: dict[str, list[float | None]] = {}
    for offset in snapshot_offsets:
        label = str(offset.get("label", ""))
        days = int(offset.get("days", 0))
        is_latest = days == 0 and not offset.get("months") and offset.get("observations") is None
        snap_date = _snapshot_date_for_offset(valid_frame.index, latest_date, offset)
        if snap_date is None:
            continue
        row = data.loc[snap_date]
        y_values = [float(row[col]) if col is not None and pd.notna(row.get(col, np.nan)) else None for col in columns]
        if all(value is None for value in y_values):
            continue
        lag = (latest_date - snap_date).days
        line = comparison_line(lag, is_latest)
        fig.add_trace(go.Scatter(
            x=list(range(len(axis))), y=y_values, mode="lines+markers", name=_snapshot_label(label, snap_date),
            customdata=hover_months, hovertemplate="%{customdata} · %{y:,.2f}<extra>%{fullData.name}</extra>",
            meta={"period": label, "date": snap_date.date().isoformat()},
            legendrank=0 if is_latest else lag + 1, line=line,
            marker=dict(size=7 if is_latest else 3, color=line["color"]), connectgaps=False,
        ))
        snapshot_values[label] = y_values
        manifest_dates.append(snap_date.date().isoformat())

    if not fig.data:
        return _placeholder_chart(chart_id, title or f"{family_label}期限结构", "数据缺失/未找到序列", aspect)

    fig.data = tuple(sorted(fig.data, key=lambda trace: trace.legendrank, reverse=True))
    chart_title = title or f"{family_label}期限结构"
    _apply_report_layout(fig, chart_title, aspect=aspect)
    apply_structure_axis(fig, axis, structure_view)
    fig.update_yaxes(title_text="value")
    fig.update_layout(margin=dict(b=114), hovermode="closest")
    latest_values = snapshot_values.get("最新", [])
    structure_meta = _structure_card_metrics(axis, latest_values, snapshot_values.get("一周前"))
    return ChartArtifact(
        chart_id=chart_id,
        title=chart_title,
        fig=fig,
        meta={
            "latest_date": pd.Timestamp(latest_date).date().isoformat(),
            "snapshot_dates": manifest_dates,
            "tenor_order": plot_tenors, "monthly_axis": axis, "structure_view": structure_view,
            "structure_anchor_date": pd.Timestamp(frame_latest_date).date().isoformat(),
            **structure_meta,
        },
        source_series=", ".join([str(col) for col in columns if col is not None]),
    )


def build_spread_structure_chart(
    spread_family: str,
    tenors: list[str],
    snapshot_offsets: list[dict[str, Any]],
    frame: pd.DataFrame,
    title: str | None = None,
    chart_id: str = "spread_structure",
    aspect: str = "PPT 16:9",
    display_family: str | None = None,
    tenor_mode: str | None = None,
    tenor_count: int = 12,
    structure_view: str = "rolling",
) -> ChartArtifact:
    if frame is None or frame.empty:
        return _placeholder_chart(chart_id, title or spread_family, "数据缺失/未找到序列", aspect)
    data = frame.copy()
    if not isinstance(data.index, pd.DatetimeIndex):
        data.index = pd.to_datetime(data.index, errors="coerce")
        data = data[data.index.notna()]
    data = data.sort_index()
    frame_latest_date = _latest_family_date(data, spread_family, tenors)
    if frame_latest_date is None or pd.isna(frame_latest_date):
        return _placeholder_chart(chart_id, title or spread_family, "数据缺失/未找到序列", aspect)

    family_label = display_family or spread_family.replace("_", "-")
    plot_tenors = _resolve_tenor_order(tenors, tenor_mode=tenor_mode, tenor_count=tenor_count, reference_date=frame_latest_date)
    anchor = pd.Timestamp.today() if tenor_mode in {"calendar_month", "current_month"} else frame_latest_date
    axis = delivery_axis(plot_tenors, anchor, structure_view)
    plot_tenors = [row["month"] for row in axis]
    hover_months = [f"{row['relative_month']} · {row['month']}月" for row in axis]
    columns = [_column_for_tenor(spread_family, tenor, data.columns) for tenor in plot_tenors]
    if not any(columns):
        return _placeholder_chart(chart_id, title or f"{family_label}价差结构", "数据缺失/未找到序列", aspect)
    valid_columns = [col for col in columns if col is not None]
    valid_frame = data[valid_columns].dropna(how="all")
    latest_date = valid_frame.index.max() if not valid_frame.empty else None
    if latest_date is None or pd.isna(latest_date):
        return _placeholder_chart(chart_id, title or f"{family_label}价差结构", "数据缺失/未找到序列", aspect)

    x_values = list(range(len(plot_tenors)))
    fig = go.Figure()
    manifest_dates: list[str] = []
    snapshot_rows: list[dict[str, Any]] = []

    for offset in snapshot_offsets:
        label = str(offset.get("label", ""))
        days = int(offset.get("days", 0))
        is_latest = days == 0 and not offset.get("months") and offset.get("observations") is None
        snap_date = _snapshot_date_for_offset(valid_frame.index, latest_date, offset)
        if snap_date is None:
            continue
        row = data.loc[snap_date]
        values = [float(row[col]) if col is not None and pd.notna(row.get(col, np.nan)) else None for col in columns]
        if all(value is None for value in values):
            continue
        snapshot_rows.append({"label": label, "days": days, "is_latest": is_latest, "date": snap_date, "values": values})
        manifest_dates.append(pd.Timestamp(snap_date).date().isoformat())

    if not snapshot_rows:
        return _placeholder_chart(chart_id, title or f"{family_label}价差结构", "数据缺失/未找到序列", aspect)

    latest_row = next((row for row in snapshot_rows if row["is_latest"]), None)
    for row in sorted(snapshot_rows, key=lambda item: (item["is_latest"], item["date"])):
        lag = (latest_date - row["date"]).days
        primary = row["is_latest"]
        line = comparison_line(lag, primary)
        fig.add_trace(go.Scatter(
            x=x_values, y=row["values"], mode="lines+markers", name=_snapshot_label(row["label"], row["date"]),
            customdata=hover_months, hovertemplate="%{customdata} · %{y:,.2f}<extra>%{fullData.name}</extra>",
            meta={"period": row["label"], "date": row["date"].date().isoformat()},
            legendrank=0 if primary else lag + 1, line=line, marker=dict(color=line["color"], size=8 if primary else 3),
            connectgaps=False,
        ))

    latest_values = pd.Series(latest_row["values"] if latest_row else [], dtype="float64")
    latest_values = latest_values.dropna()
    if len(latest_values) > 1 and latest_values.max() != latest_values.min():
        max_idx = int(latest_values.idxmax())
        min_idx = int(latest_values.idxmin())
        for idx, label, ay in [(max_idx, "最高", -32), (min_idx, "最低", 32)]:
            y_val = float(latest_row["values"][idx])
            fig.add_annotation(
                x=idx,
                y=y_val,
                text=f"{label} {_format_number(y_val, 1)}",
                showarrow=True,
                arrowhead=2,
                arrowsize=0.8,
                arrowwidth=1,
                arrowcolor="#7b8791",
                ax=0,
                ay=ay,
                bgcolor="rgba(255,255,255,0.88)",
                bordercolor="#d9dee4",
                borderwidth=1,
                font=dict(size=12, color="#2f3b46"),
            )

    chart_title = title or f"{family_label}价差结构"
    _apply_report_layout(fig, chart_title, aspect=aspect)
    fig.add_hline(y=0, line_width=1.6, line_dash="dash", line_color="#6f7780")
    apply_structure_axis(fig, axis, structure_view)
    fig.update_yaxes(title_text="价差", zeroline=False)
    fig.update_layout(
        margin=dict(l=70, r=42, t=88, b=112),
        legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5, traceorder="normal"),
        hovermode="x unified",
    )
    week_row = next((row for row in snapshot_rows if row.get("label") == "一周前"), None)
    structure_meta = _structure_card_metrics(
        axis,
        latest_row["values"],
        week_row["values"] if week_row is not None else None,
    ) if latest_row else {}
    return ChartArtifact(
        chart_id=chart_id,
        title=chart_title,
        fig=fig,
        meta={
            "latest_date": pd.Timestamp(latest_date).date().isoformat(),
            "snapshot_dates": manifest_dates,
            "tenor_order": plot_tenors, "monthly_axis": axis, "structure_view": structure_view,
            "structure_anchor_date": pd.Timestamp(frame_latest_date).date().isoformat(),
            **structure_meta,
        },
        source_series=", ".join([str(col) for col in columns if col is not None]),
    )


def build_state_matrix(metrics: Mapping[str, pd.Series], reference_date: pd.Timestamp | None = None) -> pd.DataFrame:
    rows = [_metric_snapshot(label, series, reference_date=reference_date) for label, series in metrics.items()]
    frame = pd.DataFrame(rows)
    return frame.drop(columns=["_raw"], errors="ignore")


def metric_raw_snapshots(metrics: Mapping[str, pd.Series], reference_date: pd.Timestamp | None = None) -> dict[str, dict[str, Any]]:
    return {label: _metric_snapshot(label, series, reference_date=reference_date)["_raw"] for label, series in metrics.items()}


def _move_group_columns(table: pd.DataFrame) -> pd.DataFrame:
    group = table[["单位", "数据日期"]].copy()
    unconfirmed = group["单位"].str.contains("待核|待确认|未知|未确认", regex=True)
    group["单列指标"] = table["指标"].where(unconfirmed, "")
    return group


def move_leaderboard_groups(table: pd.DataFrame):
    """Keep unconfirmed units in standalone panels until their units are verified."""
    if table.empty:
        return
    keys = _move_group_columns(table)
    for group, rows in table.groupby([keys[col] for col in keys], sort=False):
        yield group, rows.reset_index(drop=True)


def build_move_leaderboard(
    metrics: Mapping[str, pd.Series], window: int, *, units: Mapping[str, str] | None = None
) -> pd.DataFrame:
    if window <= 0:
        raise ValueError("报价期数必须大于零")
    rows = []
    for label, series in metrics.items():
        clean = _clean_series(series).replace([np.inf, -np.inf], np.nan).dropna()
        if not clean.empty:
            clean = clean.loc[~clean.index.normalize().duplicated(keep="last")]
        if len(clean) <= window:
            continue
        unit = str((units or {}).get(label) or series.attrs.get("unit") or "单位待核").strip()
        rows.append({
            "指标": label, "单位": unit or "单位待核",
            f"{window}D变化": float(clean.iloc[-1] - clean.iloc[-window - 1]),
            "最新值": float(clean.iloc[-1]), "起始日期": clean.index[-window - 1].date().isoformat(),
            "数据日期": clean.index[-1].date().isoformat(),
        })
    columns = ["组内排名", "指标", "单位", f"{window}D变化", "最新值", "起始日期", "数据日期"]
    if not rows:
        return pd.DataFrame(columns=columns)
    frame = pd.DataFrame(rows)
    keys = _move_group_columns(frame)
    frame["单列指标"] = keys["单列指标"]
    frame["绝对变化"] = frame[f"{window}D变化"].abs()
    frame = frame.sort_values(["数据日期", "单位", "单列指标", "绝对变化", "指标"],
                              ascending=[False, True, True, False, True])
    frame["组内排名"] = frame.groupby(["单位", "数据日期", "单列指标"]).cumcount() + 1
    return frame.loc[frame["组内排名"] <= 12, columns].reset_index(drop=True)


def build_move_leaderboard_chart(
    metrics: Mapping[str, pd.Series],
    window: int,
    chart_id: str,
    aspect: str = "PPT 16:9",
    *,
    units: Mapping[str, str] | None = None,
    table: pd.DataFrame | None = None,
) -> ChartArtifact:
    table = build_move_leaderboard(metrics, window, units=units) if table is None else table
    title = f"{window} 个有效报价期异动"
    if table.empty:
        return _placeholder_chart(chart_id, title, "数据缺失/样本不足", aspect)
    groups = list(move_leaderboard_groups(table))
    meta = {"window": window, "source_label": "报告状态指标", "frequency": "有效报价期",
            "formula": f"各指标末次报价减去此前第 {window} 次有效报价"}
    if len(groups) == 1:
        (unit, latest, single), _ = groups[0]
        title += f" · {unit} · {latest}"
        note = "单位待核，单项列示" if single else "按组内变动绝对值排序"
        subtitle = f"{note}　|　起点取各指标此前第 {window} 次有效报价"
        display = table.copy()
        for column in [f"{window}D变化", "最新值"]:
            display[column] = display[column].map(_format_number)
        display = display.rename(columns={f"{window}D变化": "变动", "数据日期": "截止日期"})
        meta.update(unit=unit, latest_date=latest)
    else:
        # Existing callers can request an unfiltered figure. Present group counts
        # without placing numerical moves with incompatible units on the same image.
        title += " · 可比组概览"
        subtitle = "按单位和实际报价截止日分组"
        display = pd.DataFrame([{"单位": key[0], "截止日期": key[1], "单列指标": key[2] or "—",
                                 "展示指标数": len(group)} for key, group in groups])
    measure = "指标" if "指标" in display.columns else "单位"
    widths = [2.7 if c == measure else 1.5 if "日期" in c else 1 for c in display.columns]
    fig = go.Figure(go.Table(
        columnwidth=widths,
        header=dict(values=["<b>" + c + "</b>" for c in display.columns], fill_color="#244759",
                    align="left", font=dict(size=15, color="white"), height=36),
        cells=dict(values=[display[c] for c in display.columns], align="left",
                   fill_color=[["#ffffff" if i % 2 == 0 else "#f1f5f7" for i in range(len(display))]],
                   line_color="#e1e8eb", height=35, font=dict(size=14, color="#243b4a")),
    ))
    _apply_report_layout(fig, title, aspect=aspect, showlegend=False)
    fig.update_layout(title=dict(text=f"{title}<br><sup>{subtitle}</sup>", x=0.035, xanchor="left"),
                      margin=dict(l=42, r=42, t=95, b=28))
    return ChartArtifact(chart_id=chart_id, title=title, fig=fig, meta=meta)


def _json_default(value: Any) -> Any:
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if pd.isna(value) if not isinstance(value, (dict, list, tuple, str)) else False:
        return None
    return str(value)


def export_report_charts(
    page_type: str,
    output_dir: str | Path,
    chart_ids: list[str] | None = None,
    chart_results: list[ChartArtifact] | None = None,
    tables: Mapping[str, pd.DataFrame] | None = None,
) -> dict[str, Any]:
    import tempfile
    import plotly.io as pio
    from PIL import Image

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    selected_ids = set(chart_ids or [])
    results = chart_results or []
    manifest: list[dict[str, Any]] = []
    exported: list[str] = []
    errors: list[str] = []
    skipped: list[dict[str, str]] = []
    jobs = []
    retried = []
    batch_warning = ""
    configure_static_export_browser()

    for result in results:
        if selected_ids and result.chart_id not in selected_ids:
            continue
        filename = f"{page_type}_{result.chart_id}.png"
        file_path = output_path / filename
        entry = {
            "chart_id": result.chart_id,
            "title": result.title,
            "source_series": result.source_series,
            "latest_date": result.meta.get("latest_date"),
            "output_path": None,
            "status": result.status,
            "message": result.message,
            "unit": result.meta.get("unit"),
            "formula": result.meta.get("formula"),
            "source_label": result.meta.get("source_label"),
            "frequency": result.meta.get("frequency"),
            "lag_tolerance_days": result.meta.get("lag_tolerance_days"),
            "source_notes": result.meta.get("source_notes", ""),
            "input_fields": result.meta.get("input_fields", ""),
            "quality_warning": result.meta.get("quality_warning", ""),
            "freshness_diagnostics": result.meta.get("freshness_diagnostics", []),
        }
        manifest.append(entry)
        if result.status != "ready" or not result.fig.data:
            reason = result.message or "没有可绘制的有效数据"
            skipped.append({"chart_id": result.chart_id, "title": result.title, "reason": reason})
            entry.update(status="missing", message=reason)
            continue
        jobs.append((result, file_path, entry))

    # An isolated directory makes partial batch output distinguishable from any
    # previous export and keeps an existing file intact if its replacement fails.
    with tempfile.TemporaryDirectory(prefix=".report-", dir=output_path) as staging:
        pending = []
        for i, (artifact, target, entry) in enumerate(jobs):
            staged = Path(staging) / str(i) / target.name
            staged.parent.mkdir()
            pending.append((artifact, target, entry, staged))
        batch = len(pending) >= 3 and callable(getattr(pio, "write_images", None))
        if batch:
            try:
                figures = [item[0].fig for item in pending]
                pio.write_images(figures, [item[3] for item in pending], format="png", scale=2,
                                 width=[fig.layout.width for fig in figures],
                                 height=[fig.layout.height for fig in figures])
            except Exception as exc:
                batch_warning = str(exc)
        for artifact, target, entry, staged in pending:
            complete = False
            if batch and staged.is_file():
                try:
                    with Image.open(staged) as image:
                        if image.format == "PNG":
                            image.verify()
                            complete = True
                except (OSError, SyntaxError, ValueError):
                    pass
            try:
                if not complete:
                    if batch:
                        retried.append(artifact.chart_id)
                    artifact.fig.write_image(str(staged), width=artifact.fig.layout.width,
                                             height=artifact.fig.layout.height, scale=2)
                staged.replace(target)
            except Exception as exc:
                errors.append(f"{artifact.chart_id}: {exc}")
                entry.update(status="export_error", message=str(exc))
                continue
            exported.append(str(target))
            entry["output_path"] = str(target)

    (output_path / "chart_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, default=_json_default), encoding="utf-8")
    summary = {
        "page_type": page_type,
        "output_dir": str(output_path),
        "requested_count": len(manifest),
        "exported": exported,
        "exported_count": len(exported),
        "skipped": skipped,
        "skipped_count": len(skipped),
        "errors": errors,
        "error_count": len(errors),
        "retried": retried,
        "batch_warning": batch_warning,
    }
    (output_path / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=_json_default), encoding="utf-8")

    for name, table in (tables or {}).items():
        csv_path = output_path / f"{name}.csv"
        table.to_csv(csv_path, index=False, encoding="utf-8-sig")
        if name == "freshness_report":
            try:
                table.to_excel(output_path / "freshness_report.xlsx", index=False)
            except Exception:
                pass
    return summary
