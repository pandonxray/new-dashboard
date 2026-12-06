"""Publication charts with dated endpoints shared by the workbench and weekly exports."""

from hashlib import sha256
from html import escape
from textwrap import wrap

import pandas as pd
import plotly.graph_objects as go

from .chart_factory import ChartArtifact, CurveEnd, _apply_report_layout, apply_structure_axis, comparison_line, label_curve_ends
from .seasonal_engine import season_axis_range
from .monthly_research import delivery_axis, STRUCTURE_VIEWS

COLORS = ("#075c94", "#b35d36", "#247b6c", "#7064a0", "#987823", "#397e95", "#904c74", "#637641")


def update_season_reference(fig, *, hidden=False):
    """Compare like parts of the month, giving each visible historical year one vote."""
    reference_group = "season_thirds"
    fig.data = tuple(trace for trace in fig.data if trace.legendgroup != reference_group)
    fig.layout.annotations = [tag for tag in fig.layout.annotations if tag.name != reference_group]
    current_year = str(fig.layout.meta["season_current"])
    title = fig.layout.meta["season_title"]
    unit = escape(fig.layout.meta["unit"])
    by_year = {}
    current = None
    for trace in fig.data:
        year = str(trace.legendgroup)
        if not year.isdigit() or trace.showlegend is False or trace.visible in (False, "legendonly"):
            continue
        values = pd.Series(trace.y, index=pd.to_datetime(trace.x), dtype=float).dropna()
        if values.empty:
            continue
        if year == current_year:
            current = values
            continue
        periods = (values.index.month - 1) * 3 + ((values.index.day - 1) // 10).to_numpy().clip(max=2)
        by_year[year] = values.groupby(periods).median()
    if current is not None:
        day = current.index[-1]
        subtitle = f"{current_year}年{day.month}月{day.day}日　·　最近报价 {current.iloc[-1]:,.2f} {unit}"
    elif by_year:
        subtitle = f"历史同期对照　·　{len(by_year)} 个可见年份"
    else:
        subtitle = "点击年份以显示曲线"
    fig.update_layout(title_text=f"{title}<br><sup>{subtitle}</sup>")
    if not fig.layout.meta.get("show_season_reference") or len(by_year) < 3:
        return
    samples = pd.DataFrame(by_year).reindex(range(36))
    sufficient = samples.count(axis=1) >= 3
    if not sufficient.any():
        return
    centers = [pd.Timestamp(2000, i // 3 + 1, 5 + 10 * (i % 3)).date().isoformat() for i in range(36)]
    base = dict(x=centers, legendgroup=reference_group, mode="lines", legendrank=900, connectgaps=False)
    fig.add_trace(go.Scatter(**base, y=samples.quantile(.25, axis=1).where(sufficient), line=dict(width=0),
                             showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(**base, y=samples.quantile(.75, axis=1).where(sufficient), line=dict(width=0),
                             fill="tonexty", fillcolor="rgba(96,114,132,0.12)", showlegend=False, hoverinfo="skip"))
    median = samples.median(axis=1).where(sufficient)
    fig.add_trace(go.Scatter(**base, y=median, name="往年同旬中位数 · 阴影 P25–P75",
                             line=dict(color="#647386", width=1.6, dash="dot"), hoverinfo="skip"))
    fig.data = fig.data[-3:] + fig.data[:-3]
    if hidden:
        for trace in fig.data:
            if trace.legendgroup == reference_group:
                trace.visible = "legendonly"
        return
    if current is not None:
        third = min((day.day - 1) // 10, 2)
        period = (day.month - 1) * 3 + third
        if sufficient.loc[period]:
            diff = current.iloc[-1] - median.loc[period]
            direction = "高于" if diff > 0 else "低于" if diff < 0 else "持平于"
            difference = f" {abs(diff):,.2f} {unit}" if diff else ""
            label = f"{day.month}月{('上旬', '中旬', '下旬')[third]}"
            subtitle = (f"{day.month}月{day.day}日　·　{direction}往年{label}中位数{difference}"
                        f"　·　{samples.loc[period].count()} 个对照年")
            fig.update_layout(title_text=f"{title}<br><sup>{subtitle}</sup>")
            fig.add_annotation(name=reference_group, x=0, y=0, xref="paper", yref="paper", xanchor="left",
                yanchor="top", yshift=-31, showarrow=False, font=dict(size=11, color="#384f60"),
                text=f"往年{label}中位数 {median.loc[period]:,.2f} {unit}　·　阴影为各年旬中位数的中间 50%")


def research_chart(title, lines, unit, source, cutoff, note, kind="history", current_date=None, show_reference=False, structure_view="rolling", season_months=(1, 12), axis_anchor=None):
    """Lines contain (legend, x-indexed observations, actual dates aligned to that index)."""
    fig = go.Figure()
    endpoints = []
    first_dates = []
    lows, highs = [], []
    structure = kind in ("curve", "change")
    seasonal = kind == "season"
    month_axis = delivery_axis(lines[0][1].index, axis_anchor if axis_anchor is not None else current_date, structure_view) if structure and lines else []
    months = [row["month"] for row in month_axis]
    for label, values, dates in lines:
        if structure:
            values, dates = values.reindex(months), dates.reindex(months)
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
        legend_label = f"{label} · {end_date:%Y-%m-%d}" if structure else label
        hover = "%{customdata} · %{y:,.2f}<extra>%{fullData.name}</extra>"
        extra = actual.dt.strftime("%Y-%m-%d").tolist()
        if structure:
            axis = list(range(len(month_axis)))
            extra = [f"{row['relative_month']} · {row['month']}月" for row in month_axis]
        fig.add_trace(go.Scatter(
            x=axis, y=values.tolist(), mode="lines+markers" if structure else "lines",
            name=legend_label, line=style, legendgroup=group, legendrank=rank,
            marker=dict(size=7 if primary else 3), connectgaps=False, customdata=extra,
            meta={"period": label, "date": end_date.date().isoformat()} if structure else None, hovertemplate=hover,
        ))
        if not structure and (not seasonal or primary or len(valid) == 1):
            fig.add_trace(go.Scatter(x=[end_x.isoformat() if isinstance(end_x, pd.Timestamp) else end_x],
                                     y=[end_value], mode="markers", legendgroup=group,
                                     marker=dict(size=11 if primary else 6, color=color, line=dict(width=1, color="white")),
                                     showlegend=False, hoverinfo="skip"))
        tag_x = end_x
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
        fig.update_layout(meta=dict(source=source, as_of=cutoff_text, unit=unit, season_current=current_date.year,
                                    season_title=escape(title), show_season_reference=show_reference),
                          margin=dict(l=73, t=95, b=108))
        fig.update_xaxes(tickformat="%m月", dtick="M1" if season_months[1] - season_months[0] < 6 else "M2",
                         range=season_axis_range(2000, season_months))
    if structure:
        apply_structure_axis(fig, month_axis, structure_view)
        fig.update_layout(height=540, showlegend=True, margin=dict(r=32, l=65, b=145, t=100),
                          legend=dict(x=0, y=-.15, xanchor="left", yanchor="top", itemclick="toggle"))
    else:
        label_curve_ends(fig, endpoints, min(lows), max(highs))
    fig.add_annotation(x=0, y=0, yshift=-112 if structure else (-57 if seasonal else -43), xref="paper", yref="paper", xanchor="left", yanchor="top",
                       align="left", showarrow=False, font=dict(size=10, color="#526c7e"),
                       text=f"观察区间　{first} — {latest}<br>{escape(source)}　·　研究截止 {cutoff_text}")
    if seasonal:
        update_season_reference(fig)
    ident = sha256(fig.to_json().encode()).hexdigest()[:16]
    return ChartArtifact(f"research_{ident}", title, fig, source_series=note,
                         meta={"latest_date": latest, "as_of_date": cutoff_text, "unit": unit,
                               "source": source, "formula": note, "window_start": first,
                               **({"monthly_axis": month_axis, "structure_view": structure_view} if structure else {})})


def history_chart(series, title, unit, source, cutoff, note):
    dates = pd.Series(series.index, index=series.index)
    return research_chart(f"{title} · 历史走势", [(title, series, dates)], unit, source, cutoff, note)


def season_chart(series, years, title, unit, source, cutoff, note, show_reference=True, months=(1, 12)):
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
    return research_chart(f"{title} · 季节性", lines, unit, source, cutoff, note, "season",
                          current_date=series.index.max(), show_reference=show_reference, season_months=months)


def structure_chart(snapshots, labels, changes, title, unit, source, cutoff, structure_view="rolling", *, axis_anchor=None):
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
    return research_chart(f"{title} · {label}（{STRUCTURE_VIEWS[structure_view]}）", lines, unit, source, cutoff, note,
                          "change" if changes else "curve", current_date=current_date, structure_view=structure_view, axis_anchor=axis_anchor)
