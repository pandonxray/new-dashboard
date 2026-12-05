"""Publication charts with dated endpoints shared by the workbench and weekly exports."""

from hashlib import sha256
from html import escape
from textwrap import wrap

import pandas as pd
import plotly.graph_objects as go

from .chart_factory import ChartArtifact, CurveEnd, _apply_report_layout, comparison_line, label_curve_ends

COLORS = ("#075c94", "#b35d36", "#247b6c", "#7064a0", "#987823", "#397e95", "#904c74", "#637641")


def research_chart(title, lines, unit, source, cutoff, note, kind="history", current_date=None):
    """Lines contain (legend, x-indexed observations, actual dates aligned to that index)."""
    fig = go.Figure()
    endpoints = []
    first_dates = []
    lows, highs = [], []
    structure = kind in ("curve", "change")
    seasonal = kind == "season"
    for label, values, dates in lines:
        valid = values.dropna()
        if valid.empty:
            continue
        actual = pd.to_datetime(dates)
        first_dates.append(actual[values.notna()].min())
        end_x = valid.index[-1]
        end_date = pd.Timestamp(actual.loc[end_x])
        end_value = float(valid.iloc[-1])
        group = label if seasonal else None
        primary = False
        rank = 1000
        if structure or seasonal:
            lag = current_date.year - int(label) if seasonal else (current_date - end_date).days
            primary = lag == 0 if seasonal else label == "最新" and kind == "curve"
            style = comparison_line(lag, primary, seasonal)
            rank = 0 if primary else lag + 1
        else:
            style = dict(color=COLORS[len(endpoints) % len(COLORS)], width=3.1 if not endpoints else 1.8)
        color = style["color"]
        axis = values.index.to_pydatetime().tolist() if isinstance(values.index, pd.DatetimeIndex) else values.index.tolist()
        fig.add_trace(go.Scatter(
            x=axis, y=values.tolist(), mode="lines+markers" if structure else "lines",
            name=label, line=style, legendgroup=group, legendrank=rank,
            marker=dict(size=7 if primary else 3), connectgaps=False, customdata=actual.dt.strftime("%Y-%m-%d").tolist(),
            hovertemplate="%{customdata} · %{y:,.2f}<extra>%{fullData.name}</extra>",
        ))
        fig.add_trace(go.Scatter(x=[end_x.isoformat() if isinstance(end_x, pd.Timestamp) else end_x],
                                 y=[end_value], mode="markers", legendgroup=group,
                                 marker=dict(size=11 if primary else 6, color=color, line=dict(width=1, color="white")),
                                 showlegend=False, hoverinfo="skip"))
        tag_x = lines[0][1].index.get_loc(end_x) if structure else end_x
        endpoints.append(CurveEnd(tag_x, end_date, end_value, color, primary, group))
        lows.append(valid.min())
        highs.append(valid.max())
    if not endpoints:
        return None

    cutoff_text = pd.Timestamp(cutoff).date().isoformat()
    latest = max([end.date for end in endpoints] + ([current_date] if kind == "change" else [])).date().isoformat()
    first = min(first_dates).date().isoformat()
    _apply_report_layout(fig, escape(title), showlegend=seasonal or len(endpoints) > 1)
    height = max(480, 205 + len(endpoints) * 42)
    caption = "<br>".join(escape(part) for part in wrap(note, width=55))
    fig.update_layout(
        height=height, title=dict(text=f"{escape(title)}<br><sup>{caption}</sup>", x=.025,
                                 xanchor="left", y=.95, yanchor="top", font=dict(size=18, color="#152f45")),
        margin=dict(l=54, r=100, t=103 + 14 * caption.count("<br>"), b=85), hovermode="closest",
        legend=dict(orientation="h", x=0, xanchor="left", y=1.01, yanchor="bottom",
                    font=dict(size=11), itemclick="toggle" if seasonal else False, itemdoubleclick=False, bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor="white", font=dict(color="#142e44"), namelength=-1),
        meta=dict(source=source, as_of=cutoff_text, unit=unit),
    )
    fig.update_xaxes(showline=True, linecolor="#cfdae3", tickfont=dict(size=11, color="#536b79"))
    fig.update_yaxes(title_text=unit, tickformat=",~g",
                     gridcolor="#e1eaf0", zeroline=True, zerolinecolor="#9cafbc", tickfont=dict(size=11))
    if seasonal:
        fig.update_layout(meta=dict(source=source, as_of=cutoff_text, unit=unit, season_current=current_date.year))
        fig.update_xaxes(tickformat="%m月", dtick="M2", range=["2000-01-01", "2000-12-31"])
    if structure:
        months = list(lines[0][1].index)
        fig.update_xaxes(type="category", categoryorder="array", categoryarray=months,
                         tickmode="array", tickvals=months, ticktext=months)
    label_curve_ends(fig, endpoints, min(lows), max(highs))
    fig.add_annotation(x=0, y=0, yshift=-43, xref="paper", yref="paper", xanchor="left", yanchor="top",
                       align="left", showarrow=False, font=dict(size=10, color="#526c7e"),
                       text=f"观察区间　{first} — {latest}<br>{escape(source)}　·　研究截止 {cutoff_text}")
    ident = sha256(fig.to_json().encode()).hexdigest()[:16]
    return ChartArtifact(f"research_{ident}", title, fig, source_series=note,
                         meta={"latest_date": latest, "as_of_date": cutoff_text, "unit": unit,
                               "source": source, "formula": note, "window_start": first})


def history_chart(series, title, unit, source, cutoff, note):
    dates = pd.Series(series.index, index=series.index)
    return research_chart(f"{title} · 历史走势", [(title, series, dates)], unit, source, cutoff, note)


def season_chart(series, years, title, unit, source, cutoff, note):
    lines = []
    series = series.sort_index().loc[:pd.Timestamp(cutoff)].dropna()
    if series.empty:
        return None
    for year in sorted(years):
        part = series.loc[series.index.year == year].dropna().copy()
        if part.empty:
            continue
        original = part.index
        part.index = pd.DatetimeIndex([day.replace(year=2000) for day in original])
        lines.append((str(year), part, pd.Series(original, index=part.index)))
    return research_chart(f"{title} · 季节性", lines, unit, source, cutoff, note, "season", current_date=series.index[-1])


def structure_chart(snapshots, labels, changes, title, unit, source, cutoff):
    if not snapshots:
        return None
    current_date, current = snapshots["最新"]
    lines = []
    for label in sorted(set(labels).intersection(snapshots), key=lambda key: (key == "最新", snapshots[key][0], key)):
        if changes and label == "最新":
            continue
        day, values = snapshots[label]
        values = current - values if changes else values
        lines.append((label, values, pd.Series(day, index=values.index)))
    note = f"{current_date:%Y-%m-%d} 同月报价减各比较日" if changes else "同一条曲线取同一天各月报价"
    label = "结构变化" if changes else "逐月结构"
    return research_chart(f"{title} · {label}", lines, unit, source, cutoff, note, "change" if changes else "curve",
                          current_date=current_date)
