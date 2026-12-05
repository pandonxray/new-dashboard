"""Publication charts with dated endpoints shared by the workbench and weekly exports."""

from hashlib import sha256
from html import escape

import pandas as pd
import plotly.graph_objects as go

from .chart_factory import ChartArtifact, _apply_report_layout

COLORS = ("#155d82", "#ae5e42", "#418579", "#7268a0", "#ad882d", "#4e92ab", "#94557e", "#556b41")


def research_chart(title, lines, unit, source, cutoff, note, kind="history", current_date=None):
    """Lines contain (legend, x-indexed observations, actual dates aligned to that index)."""
    fig = go.Figure()
    endpoints = []
    first_dates = []
    for label, values, dates in lines:
        valid = values.dropna()
        if valid.empty:
            continue
        color = COLORS[len(endpoints) % len(COLORS)]
        actual = pd.to_datetime(dates)
        first_dates.append(actual[values.notna()].min())
        end_x = valid.index[-1]
        end_date = pd.Timestamp(actual.loc[end_x])
        end_value = float(valid.iloc[-1])
        fig.add_trace(go.Scatter(
            x=values.index.tolist(), y=values.tolist(), mode="lines+markers" if kind == "curve" else "lines",
            name=label, line=dict(color=color, width=3 if not endpoints else 2),
            marker=dict(size=5), connectgaps=False, customdata=actual.dt.strftime("%Y-%m-%d").tolist(),
            hovertemplate="%{customdata} · %{y:,.2f}<extra>%{fullData.name}</extra>",
        ))
        fig.add_trace(go.Scatter(x=[end_x], y=[end_value], mode="markers", marker=dict(size=8, color=color),
                                 showlegend=False, hoverinfo="skip"))
        endpoints.append((label, end_date, end_value, str(end_x), color))
    if not endpoints:
        return None

    cutoff_text = pd.Timestamp(cutoff).date().isoformat()
    latest = max([row[1] for row in endpoints] + ([current_date] if current_date is not None else [])).date().isoformat()
    first = min(first_dates).date().isoformat()
    _apply_report_layout(fig, escape(title), showlegend=False)
    height = max(470, 160 + len(endpoints) * 36)
    fig.update_layout(
        height=height, title=dict(text=escape(title), x=0.02, xanchor="left", font=dict(size=21)),
        margin=dict(l=68, r=18, t=80, b=86), hovermode="closest",
        meta=dict(source=source, as_of=cutoff_text, unit=unit),
    )
    fig.update_xaxes(domain=[0, .68])
    fig.update_yaxes(title_text=unit, gridcolor="#dce6ec", zeroline=True, zerolinecolor="#aec1cc")
    if kind == "season":
        fig.update_xaxes(tickformat="%m月", dtick="M2", range=["2000-01-01", "2000-12-31"])
    if kind == "curve":
        fig.update_xaxes(type="category", categoryorder="array", categoryarray=list(lines[0][1].index))
    fig.add_annotation(x=.72, y=1.04, xref="paper", yref="paper", xanchor="left",
                       text="各线末值 · 实际报价日", showarrow=False, font=dict(size=12, color="#536b79"))
    for i, (label, day, value, tenor, color) in enumerate(endpoints):
        tag = f" · {escape(tenor)}" if kind == "curve" else ""
        fig.add_annotation(x=.72, y=.95-i/max(6, len(endpoints))*.95, xref="paper", yref="paper",
                           xanchor="left", yanchor="top", align="left", showarrow=False,
                           text=f"{escape(label)} · {day:%Y-%m-%d}{tag}<br><b>{value:,.2f} {escape(unit)}</b>",
                           font=dict(size=12, color=color))
    footer = f"{escape(source)}　｜　观察 {first} 至 {latest}　｜　研究截止 {cutoff_text}"
    fig.add_annotation(x=0, y=-.15, xref="paper", yref="paper", xanchor="left", showarrow=False,
                       text=footer, font=dict(size=11, color="#506d7d"))
    fig.add_annotation(x=0, y=1.07, xref="paper", yref="paper", xanchor="left", showarrow=False,
                       text=escape(note), font=dict(size=12, color="#506d7d"))
    ident = sha256(fig.to_json().encode()).hexdigest()[:16]
    return ChartArtifact(f"research_{ident}", title, fig, source_series=note,
                         meta={"latest_date": latest, "as_of_date": cutoff_text, "unit": unit,
                               "source": source, "formula": note, "window_start": first})


def history_chart(series, title, unit, source, cutoff, note):
    dates = pd.Series(series.index, index=series.index)
    return research_chart(f"{title} · 历史走势", [(title, series, dates)], unit, source, cutoff, note)


def season_chart(series, years, title, unit, source, cutoff, note):
    lines = []
    for year in sorted(years, reverse=True):
        part = series.loc[series.index.year == year].dropna().copy()
        if part.empty:
            continue
        original = part.index
        part.index = pd.DatetimeIndex([day.replace(year=2000) for day in original])
        lines.append((str(year), part, pd.Series(original, index=part.index)))
    return research_chart(f"{title} · 季节性", lines, unit, source, cutoff, note, "season")


def structure_chart(snapshots, labels, changes, title, unit, source, cutoff):
    if not snapshots:
        return None
    current_date, current = snapshots["最新"]
    lines = []
    for label in labels:
        if label not in snapshots or changes and label == "最新":
            continue
        day, values = snapshots[label]
        values = current - values if changes else values
        lines.append((label, values, pd.Series(day, index=values.index)))
    note = f"{current_date:%Y-%m-%d} 同月报价减各比较日" if changes else "同一条曲线取同一天各月报价"
    label = "结构变化" if changes else "逐月结构"
    return research_chart(f"{title} · {label}", lines, unit, source, cutoff, note, "curve",
                          current_date=current_date if changes else None)
