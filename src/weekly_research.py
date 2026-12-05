"""Weekly report figures based on the same dated observations and strategies as the workbench."""

from __future__ import annotations

from html import escape
from math import isclose

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .chart_factory import ChartArtifact, CurveEnd, _apply_report_layout, _placeholder_chart, label_curve_ends
from .data_freshness import latest_reference_date
from .driver_engine import build_driver_package, decompose_change_between_dates
from .industry_engine import NETBACK_WEIGHTS, PROFIT_WEIGHTS, RAW_ALIAS_MAP
from .monthly_research import month_spread
from .portfolio_engine import build_portfolios, polymer_mopj_label, polymer_mopj_strategies

UNIT = "元/吨"
TENORS = ("01", "05", "09")
BLUE = "#145B83"
GREEN = "#187C70"
RED = "#B84352"
INK = "#19394D"
MUTED = "#587080"
PALETTE = (BLUE, "#99632A", GREEN, "#78639B", "#AC5364")
TITLES = {
    "position_monitor": "固定头寸 · 主要交割月",
    "matched_calendar_spreads": "PP、L、PL · 同交割月月差",
    "profit_contributions": "下游综合利润 · 一周贡献",
    "basket_contributions": "L+PP-MOPJ · 01月周变动贡献",
    "regional_basis": "区域基差 · 国内与进口现货",
    "netback_spot": "山东丙烯 · 综合净回值与现货",
}


class InsufficientQuotes(ValueError):
    """A report cannot be produced from its required observations."""


def _frame(frames, key):
    return frames.get(key, pd.DataFrame(index=pd.DatetimeIndex([])))


def _dates(series):
    dates = series.dropna().sort_index().index
    if dates.empty:
        raise InsufficientQuotes("没有同日有效报价，无法计算。")
    latest = dates[-1]
    earlier = dates[dates <= latest - pd.Timedelta(days=7)]
    return latest, earlier[-1] if len(earlier) else None


def _day(date):
    return pd.Timestamp(date).date().isoformat()


def _format(value, signed=False):
    if pd.isna(value):
        return "—"
    return f"{value:+,.2f}" if signed else f"{value:,.2f}"


def _required(frame, columns):
    missing = [name for name in columns if name not in frame or not frame[name].notna().any()]
    if missing:
        raise InsufficientQuotes("缺少有效报价：" + "、".join(missing))


def _artifact(kind, fig, aspect, source, note, latest, *, start, reference=None, subtitle="", meta=None):
    title = TITLES[kind]
    if reference is not None and (latest-reference).days > 7:
        subtitle += f"　｜　实际相隔 {(latest-reference).days} 天"
    _apply_report_layout(fig, title, aspect, bool(fig.layout.showlegend))
    fig.update_layout(
        title=dict(
            text=f"<b>{title}</b><br><sup>{escape(subtitle)}</sup>",
            x=0.035,
            xanchor="left",
            y=0.937,
            yanchor="top",
            font=dict(size=27, color=INK),
        ),
        font=dict(family="Microsoft YaHei, Arial, sans-serif", size=15, color=INK),
        margin=dict(l=100, r=70, t=100, b=94),
        legend=dict(orientation="h", x=0, xanchor="left", y=1.03, yanchor="bottom"),
    )
    fig.add_annotation(
        x=0,
        y=0,
        xref="paper",
        yref="paper",
        xanchor="left",
        yanchor="top",
        yshift=-63,
        text=f"{escape(source)}　·　{escape(note)}",
        showarrow=False,
        font=dict(size=12, color=MUTED),
        align="left",
    )
    metadata = dict(
        unit=UNIT,
        frequency="日度",
        latest_date=_day(latest),
        first_date=_day(start),
        reference_date=_day(reference) if reference is not None else None,
        source_label=source,
        formula=note,
        lag_tolerance_days=3,
    )
    metadata.update(meta or {})
    return ChartArtifact(kind, title, fig, metadata, source_series=metadata.get("input_fields", source))


def _contribution_figure(kind, aspect, source, note, dated, values, levels, **metadata):
    end, start = dated
    delta = levels[1] - levels[0]
    if not isclose(sum(values.values()), delta, abs_tol=1e-7, rel_tol=1e-10):
        raise InsufficientQuotes("成分贡献与已发布的周变动不一致，请核对成分和权重。")
    labels = list(values) + ["合计"]
    bars = list(values.values()) + [delta]
    colors = [GREEN if value >= 0 else RED for value in values.values()] + [BLUE]
    fig = go.Figure(
        go.Bar(
            x=bars,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=[_format(n, signed=True) for n in bars],
            textposition="outside",
            textfont=dict(size=16, color=INK),
            cliponaxis=False,
            hovertemplate="%{y}　%{x:+,.2f} 元/吨<extra></extra>",
        )
    )
    subtitle = f"{_day(start)} → {_day(end)}　｜　{_format(levels[0])} → {_format(levels[1])} 元/吨"
    if metadata.get("position_label"):
        subtitle += "　｜　" + metadata["position_label"]
    artifact = _artifact(
        kind,
        fig,
        aspect,
        source,
        note,
        end,
        start=start,
        reference=start,
        subtitle=subtitle,
        meta=dict(contributions=values, start_value=levels[0], end_value=levels[1], total_change=delta, **metadata),
    )
    extent = max(max(map(abs, bars)), 1)
    fig.update_layout(bargap=0.45, margin_l=155, margin_r=75)
    fig.update_xaxes(
        title=dict(text=UNIT, standoff=5),
        range=[min(min(bars), 0) - 0.2 * extent, max(max(bars), 0) + 0.2 * extent],
        zeroline=True,
        zerolinecolor="#94AAB7",
        gridcolor="#E8EDF0",
        showgrid=True,
    )
    fig.update_yaxes(categoryorder="array", categoryarray=labels[::-1], showgrid=False)
    return artifact


def _profit(frames, aspect):
    data = _frame(frames, "downstream")
    total = "下游综合利润"
    optional = "环氧氯丙烷"
    core = [key for key in PROFIT_WEIGHTS if key != optional]
    _required(data, [total, *core])
    end, start = _dates(data[total])
    if start is None:
        raise InsufficientQuotes("尚无一周前的已发布综合利润。")
    parts = data.loc[[start, end], core].copy()
    if parts.isna().any().any():
        raise InsufficientQuotes("已发布综合利润缺少同日报价的主要成分。")
    if optional in PROFIT_WEIGHTS:
        spot = _frame(frames, "spot")
        candidates = [
            column for column in RAW_ALIAS_MAP.get("ech_shandong", []) if column in spot and spot[column].notna().any()
        ]
        if candidates:
            parts[optional] = spot[candidates[0]].reindex(parts.index)
    weights = pd.Series(PROFIT_WEIGHTS).reindex(parts.columns)
    effective = parts.notna().astype(float).mul(weights)
    daily_weights = effective.div(effective.sum(axis=1), axis="index")
    weighted = parts.fillna(0) * daily_weights
    published = data.loc[[start, end], total].astype(float)
    if not np.allclose(weighted.sum(axis=1), published, rtol=1e-10, atol=1e-7):
        raise InsufficientQuotes("两端成分无法复核已发布综合利润，请核对产业引擎口径。")
    changes = (weighted.iloc[1] - weighted.iloc[0]).loc[parts.notna().any()].sort_values()
    entered = parts.columns[parts.iloc[0].isna() & parts.iloc[1].notna()].tolist()
    exited = parts.columns[parts.iloc[0].notna() & parts.iloc[1].isna()].tolist()
    note = "贡献＝期末有效权重×期末值 − 期初有效权重×期初值，两端分别归一。"
    if optional in changes.index:
        note += "　环氧氯丙烷取工作簿原始报价。"
    if entered or exited:
        note += f"　成分变化：新增{'、'.join(entered) or '无'}；退出{'、'.join(exited) or '无'}。"
    return _contribution_figure(
        "profit_contributions",
        aspect,
        "下游产业日度报价",
        note,
        (end, start),
        changes.to_dict(),
        published.tolist(),
        entered=entered,
        exited=exited,
        weights_start=daily_weights.iloc[0].to_dict(),
        weights_end=daily_weights.iloc[1].to_dict(),
        input_fields="、".join([total, *changes.index]),
    )


def _basket(frames, aspect, weight):
    data = _frame(frames, "merged")
    rule = polymer_mopj_strategies(weight).iloc[0]
    _required(data, [item["expr"] for item in rule.decomposition["components"]])
    package = build_driver_package(data, rule)
    end, start = _dates(package.target_series)
    if start is None:
        raise InsufficientQuotes("组合尚无一周前各腿同时有价的观察日。")
    attribution = decompose_change_between_dates(package, start, end)
    names = {"NAP01": "MOPJ 01月", "USDCHY": "美元兑人民币"}
    values = {names.get(row.component, row.component): float(row.contribution) for row in attribution.itertuples()}
    levels = [attribution.attrs["start_value"], attribution.attrs["end_value"]]
    return _contribution_figure(
        "basket_contributions",
        aspect,
        "Wind 逐月合约与手工 MOPJ",
        "MOPJ 与汇率交互项各分一半，零权重腿不参与。",
        (end, start),
        values,
        levels,
        l_percent=weight,
        position_label=polymer_mopj_label(weight),
        input_fields=rule.Formula,
    )


def _monitor(frames, aspect, weight):
    wind, folios, data = (_frame(frames, key) for key in ("wind", "portfolios", "merged"))
    rules = polymer_mopj_strategies(weight)
    rules = rules.loc[rules.StrategyName.isin([f"L_PP_MOPJ_{m}" for m in TENORS])]
    basket = build_portfolios(data, rules) if not data.empty else pd.DataFrame()
    positions = {}
    for name, frame in (("内盘 PDH", folios), ("L−PP", wind), (polymer_mopj_label(weight), basket)):
        for month in TENORS:
            if name == "L−PP":
                keys = [f"L{month}", f"PP{month}"]
                value = month_spread(wind, *keys) if all(col in wind for col in keys) else pd.Series(dtype=float)
            else:
                col = f"Domestic_PDH_{month}" if name == "内盘 PDH" else f"L_PP_MOPJ_{month}"
                value = frame.get(col, pd.Series(dtype=float))
            positions[name, month] = value
    series = pd.DataFrame(positions).sort_index()
    end, start = _dates(series.max(axis=1))
    rows = []
    for (name, month), values in series.items():
        current = values.at[end]
        prior = values.at[start] if start is not None else np.nan
        rows.append(dict(position=name, month=month, current=current, prior=prior, weekly_change=current - prior))
    header = ["头寸", "交割月", f"报价　{_day(end)}", f"参照　{_day(start) if start is not None else '无'}", "周变动"]
    cells = [
        [r["position"] if idx % 3 == 0 else "" for idx, r in enumerate(rows)],
        [r["month"] + "月" for r in rows],
        *[
            [_format(r[key], signed=key == "weekly_change") for r in rows]
            for key in ("current", "prior", "weekly_change")
        ],
    ]
    stripes = ["#F0F5F7" if i // 3 % 2 == 0 else "#FFFFFF" for i in range(9)]
    deltas = [MUTED if pd.isna(r["weekly_change"]) else GREEN if r["weekly_change"] >= 0 else RED for r in rows]
    fig = go.Figure(
        go.Table(
            columnwidth=[1.95, 0.75, 1.4, 1.4, 0.92],
            header=dict(
                values=[f"<b>{t}</b>" for t in header],
                align=["left", "center", "right", "right", "right"],
                height=44,
                fill_color="#24516A",
                line_color="#24516A",
                font=dict(color="white", size=16),
            ),
            cells=dict(
                values=cells,
                align=["left", "center", "right", "right", "right"],
                height=47,
                fill_color=[stripes] * 5,
                line_color="white",
                font=dict(color=[INK, MUTED, INK, MUTED, deltas], size=17),
            ),
        )
    )
    unavailable = [f"{r['position']} {r['month']}月" for r in rows if pd.isna(r["weekly_change"])]
    subtitle = f"元/吨　｜　{polymer_mopj_label(weight)}　｜　周变动按同一对报价日计算"
    note = "内盘 PDH＝PP − 1.18 × LPG；组合中 MOPJ 按同日汇率折人民币。横线表示当日缺价。"
    artifact = _artifact(
        "position_monitor",
        fig,
        aspect,
        "Wind、手工 MOPJ 与头寸引擎",
        note,
        end,
        start=start if start is not None else end,
        reference=start,
        subtitle=subtitle,
        meta=dict(rows=rows, l_percent=weight, input_fields="PP、L、LPG、MOPJ、USDCHY", missing_rows=unavailable),
    )
    fig.update_layout(margin_l=44, margin_r=42)
    available_height = fig.layout.height - fig.layout.margin.t - fig.layout.margin.b
    fig.data[0].cells.height = (available_height - fig.data[0].header.height) // len(rows)
    if unavailable:
        artifact.meta["quality_warning"] = "以下头寸缺少本期或参照日报价：" + "、".join(unavailable)
    return artifact


def _spreads(frames, aspect):
    wind = _frame(frames, "wind")
    columns = {}
    for near, far in (("01", "05"), ("05", "09"), ("01", "09")):
        for product in ("PP", "L", "PL"):
            left, right = f"{product}{near}", f"{product}{far}"
            label = f"{near}−{far}　{product}"
            columns[label] = (
                month_spread(wind, left, right) if left in wind and right in wind else pd.Series(dtype=float)
            )
    panel = pd.DataFrame(columns).sort_index()
    end, _ = _dates(panel.max(axis=1))
    history = panel.loc[end - pd.DateOffset(years=1) : end]
    first = history.dropna(how="all").index[0]
    fig = go.Figure()
    rows, missing = [], []
    for i, (label, series) in enumerate(history.items()):
        sample = series.loc[series.index < end].dropna()
        current = series.at[end]
        q10, q90 = sample.quantile([0.1, 0.9]) if len(sample) >= 20 else (np.nan, np.nan)
        rows.append(dict(label=label, current=current, q10=q10, q90=q90, observations=len(sample)))
        if pd.notna(q10):
            fig.add_trace(
                go.Scatter(
                    x=[q10, q90],
                    y=[i, i],
                    mode="lines",
                    line=dict(color="#BFCDD4", width=7),
                    hovertemplate=f"{label}　区间端点 %{{x:,.2f}}<extra></extra>",
                    showlegend=False,
                )
            )
        if pd.notna(current):
            fig.add_trace(
                go.Scatter(
                    x=[current],
                    y=[i],
                    mode="markers+text",
                    marker=dict(color=PALETTE[i % 3], size=13),
                    text=[_format(current)],
                    textposition="top center",
                    textfont=dict(size=14, color=INK),
                    cliponaxis=False,
                    hovertemplate=f"{label}　{_day(end)}　%{{x:,.2f}} 元/吨<extra></extra>",
                    showlegend=False,
                )
            )
        else:
            missing.append(label)
    subtitle = f"{_day(end)} 实际报价　｜　圆点为当日月差，灰线为近一年 P10–P90"
    note = f"样本 {_day(first)} 至 {_day(end)}；左月减右月。区间使用本期以前至少 20 个有效日。"
    if missing:
        note += "　无圆点表示本期缺价。"
    artifact = _artifact(
        "matched_calendar_spreads",
        fig,
        aspect,
        "Wind 逐月合约",
        note,
        end,
        start=first,
        subtitle=subtitle,
        meta=dict(rows=rows, input_fields="PP、L、PL 的 01、05、09 月报价", missing_rows=missing),
    )
    fig.update_yaxes(
        range=[8.7, -0.7], tickmode="array", tickvals=list(range(9)), ticktext=list(history.columns), showgrid=False
    )
    fig.update_xaxes(
        title=dict(text=UNIT, standoff=5), showgrid=True, gridcolor="#EEF1F3", zeroline=True, zerolinecolor="#9DAFB9"
    )
    for y in (2.5, 5.5):
        fig.add_hline(y=y, line_width=1, line_color="#DDE6EB", layer="below")
    if missing:
        artifact.meta["quality_warning"] = "同日报价缺失：" + "、".join(missing)
    return artifact


def _basis(frames, aspect):
    fields = {
        "PL_basis_shandong": "PL 山东",
        "PL_basis_nea": "PL 东北亚完税",
        "PL_basis_sea": "PL 东南亚完税",
        "PP_basis_north_china": "PP 华北",
        "PP_basis_east_china": "PP 华东最低",
    }
    source = _frame(frames, "basis")
    _required(source, fields)
    all_values = source[list(fields)].rename(columns=fields).sort_index().dropna(how="all")
    aligned = all_values.dropna()
    if aligned.empty:
        raise InsufficientQuotes("五组区域基差没有同日有效报价。")
    end = aligned.index[-1]
    window = all_values.loc[end - pd.DateOffset(months=6) : end]
    # Draw all five on comparable observation dates. Keep other market dates as gaps.
    window = window.where(window.notna().all(axis=1), axis=0)
    start = window.dropna().index[0]
    fig = go.Figure()
    ends = []
    for i, name in enumerate(window):
        values = window[name]
        fig.add_trace(
            go.Scatter(
                x=values.index,
                y=values,
                name=name,
                mode="lines",
                connectgaps=False,
                line=dict(color=PALETTE[i], width=2.2),
                hovertemplate="%{x|%Y-%m-%d}　%{y:,.2f} 元/吨<extra>%{fullData.name}</extra>",
            )
        )
        ends.append(CurveEnd(end, end, float(values.iloc[-1]), PALETTE[i]))
    fig.update_layout(showlegend=True)
    artifact = _artifact(
        "regional_basis",
        fig,
        aspect,
        "Wind 活跃/连续合约与 ICIS、国内现货",
        "基差＝现货 − 期货；PL 三地共用 PL_c，PP 两地共用 PP_c；华东取六个报价最低值。",
        end,
        start=start,
        subtitle=f"{_day(start)} 至 {_day(end)}　｜　仅比较五组基差同日报价",
        meta=dict(latest_values=window.iloc[-1].to_dict(), input_fields="、".join(fields)),
    )
    fig.update_layout(margin_t=138, margin_r=155, margin_l=84)
    fig.update_xaxes(tickformat="%Y-%m")
    fig.update_yaxes(title=UNIT, zeroline=True, zerolinecolor="#ABBCC7")
    label_curve_ends(fig, ends, float(window.min().min()), float(window.max().max()))
    return artifact


def _netback(frames, aspect):
    downstream = _frame(frames, "downstream")
    spot = _frame(frames, "spot")
    _required(downstream, ["综合净回值"])
    spot_name = next(
        (name for name in RAW_ALIAS_MAP["propylene_shandong"] if name in spot and spot[name].notna().any()), None
    )
    if spot_name is None:
        raise InsufficientQuotes("缺少同口径山东丙烯现货报价。")
    net, cash, gap = "综合净回值", "山东丙烯现货", "净回值减现货"
    data = pd.concat([downstream[net], spot[spot_name].rename(cash)], axis=1).sort_index().dropna(how="all")
    data[gap] = data[net] - data[cash]
    end, _ = _dates(data[gap])
    window = data.loc[end - pd.DateOffset(months=6) : end]
    window = window.where(window[gap].notna(), axis=0)
    start = window.dropna().index[0]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.64, 0.36], vertical_spacing=0.13)
    for label, color in ((net, BLUE), (cash, "#99632A"), (gap, GREEN)):
        row = 2 if label == gap else 1
        fig.add_trace(
            go.Scatter(
                x=window.index,
                y=window[label],
                name=label,
                mode="lines",
                connectgaps=False,
                line=dict(color=color, width=2.7),
                showlegend=False,
                hovertemplate="%{x|%Y-%m-%d}　%{y:,.2f} 元/吨<extra>%{fullData.name}</extra>",
            ),
            row=row,
            col=1,
        )
    note = f"综合净回值沿用原权重，七项合计 {sum(NETBACK_WEIGHTS.values()):.5%}。下图＝综合净回值 − 山东现货。"
    artifact = _artifact(
        "netback_spot",
        fig,
        aspect,
        "下游产业日度报价",
        note,
        end,
        start=start,
        subtitle=f"{_day(start)} 至 {_day(end)}　｜　七项净回值与山东丙烯同日报价",
        meta=dict(latest_values=window.iloc[-1].to_dict(), input_fields=f"{net}、{spot_name}"),
    )
    fig.update_layout(margin_r=210, margin_l=88)
    fig.update_xaxes(tickformat="%Y-%m")
    for row, names in ((1, (net, cash)), (2, (gap,))):
        valid = window[list(names)]
        low, high = valid.min().min(), valid.max().max()
        pad = max((high - low) * 0.13, abs(high) * 0.001, 1)
        final = valid.iloc[-1]
        # Keep nearby price tags apart in paper coordinates within this subplot.
        axis = fig.layout.yaxis if row == 1 else fig.layout.yaxis2
        positions = {
            name: float(
                axis.domain[0]
                + (axis.domain[1] - axis.domain[0]) * ((final[name] - low + pad) / (high - low + 2 * pad))
            )
            for name in names
        }
        if len(names) == 2 and abs(positions[net] - positions[cash]) < 0.105:
            lower, upper = sorted(names, key=positions.get)
            center = np.clip(
                (positions[lower] + positions[upper]) / 2, axis.domain[0] + 0.0525, axis.domain[1] - 0.0525
            )
            positions[lower], positions[upper] = center - 0.0525, center + 0.0525
        fig.update_yaxes(
            title_text=UNIT,
            range=[low - pad, high + pad],
            row=row,
            col=1,
            zeroline=True,
            zerolinecolor="#A8B9C3",
            gridcolor="#E6ECEF",
        )
        for name in names:
            color = {net: BLUE, cash: "#99632A", gap: GREEN}[name]
            fig.add_trace(
                go.Scatter(
                    x=[end.isoformat()],
                    y=[final[name]],
                    mode="markers",
                    marker=dict(color=color, size=8),
                    showlegend=False,
                    hoverinfo="skip",
                ),
                row=row,
                col=1,
            )
            fig.add_annotation(
                x=1.01,
                y=positions[name],
                xref="paper",
                yref="paper",
                xanchor="left",
                text=f"{name}　{end:%m-%d}<br><b>{_format(final[name])} 元/吨</b>",
                align="left",
                showarrow=False,
                font=dict(size=13, color=color),
                bgcolor="white",
                bordercolor="#DBE5E9",
                borderwidth=1,
                borderpad=3,
            )
    return artifact


def weekly_research_chart(kind, frames, aspect, l_percent=50) -> ChartArtifact:
    """Build one dated weekly figure from report frames; unavailable inputs yield a missing artifact."""
    if kind not in TITLES:
        raise ValueError(f"未知周报研究图：{kind}")
    try:
        if kind == "position_monitor":
            artifact = _monitor(frames, aspect, l_percent)
        elif kind == "basket_contributions":
            artifact = _basket(frames, aspect, l_percent)
        else:
            build = {
                "profit_contributions": _profit,
                "matched_calendar_spreads": _spreads,
                "regional_basis": _basis,
                "netback_spot": _netback,
            }[kind]
            artifact = build(frames, aspect)
    except InsufficientQuotes as error:
        return _placeholder_chart(kind, TITLES[kind], str(error), aspect)
    available = latest_reference_date(frames)
    if available is not None:
        artifact.meta["freshness_reference_date"] = _day(available)
        if (available - pd.Timestamp(artifact.meta["latest_date"])).days > artifact.meta["lag_tolerance_days"]:
            artifact.meta.update(
                freshness_status="warning",
                freshness_message=(f"本图同日报价截至 {artifact.meta['latest_date']}，工作簿其他序列已到 {_day(available)}。"),
            )
        else:
            artifact.meta["freshness_status"] = "normal"
    return artifact
