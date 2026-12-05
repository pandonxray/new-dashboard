from pathlib import Path

import pandas as pd
import streamlit as st

from .dashboard_data import SOURCE_LABELS, series_groups
from .metric_metadata import resolve_metric_metadata
from .monthly_research import (
    L_MINUS_PP, SNAPSHOTS, adjacent_spreads, curve_snapshots, market_families,
    market_months, month_spread, position_months,
)
from .portfolio_engine import POLYMER_MOPJ_CATEGORY
from .research_charts import history_chart, research_chart, season_chart, structure_chart

FIXED_LABELS = {"Domestic_PDH": "内盘 PDH", "FEI_PDH": "外盘 PDH（FEI）"}


def weekly_pins(workbook):
    return st.session_state.setdefault("research_weekly_pins", {}).setdefault(str(Path(workbook).resolve()), {})


def show_research_chart(artifact, workbook, key):
    if artifact is None:
        st.info("当前选择没有可绘制的有效报价。")
        return
    st.plotly_chart(artifact.fig, use_container_width=True, key=f"wb_plot_{key}", config={
        "displaylogo": False,
        "toImageButtonOptions": {"filename": artifact.title, "format": "png", "width": 1280,
                                 "height": int(artifact.fig.layout.height), "scale": 2},
    })
    pins = weekly_pins(workbook)
    added = artifact.chart_id in pins
    if st.button("已加入本周选图" if added else "加入本周选图", key=f"wb_pin_{key}", disabled=added):
        pins[artifact.chart_id] = artifact
        st.rerun()


def _select_month(label, options, key, default, container=st):
    # Widget identities change with the available contracts. Retain the user's month when possible.
    current = st.session_state.get(f"workbench_saved_{key}", default)
    index = options.index(current) if current in options else 0
    chosen = container.selectbox(label, options, index=index, key=f"wb_{key}_{'-'.join(options)}")
    st.session_state[f"workbench_saved_{key}"] = chosen
    return chosen


def _series_views(series, title, unit, workbook, cutoff, formula):
    source = Path(workbook).name
    clean = series.loc[:pd.Timestamp(cutoff)].dropna()
    if clean.empty:
        st.info("截至所选日期没有共同有效报价。")
        return
    cols = st.columns(3)
    cols[0].metric("最近报价", f"{clean.iloc[-1]:,.2f} {unit}")
    cols[1].metric("实际报价日", clean.index[-1].strftime("%Y-%m-%d"))
    cols[2].metric("较上一有价日", f"{clean.diff().iloc[-1]:+,.2f}" if len(clean) > 1 else "—")
    st.caption(formula)
    count = st.selectbox("历史窗口", [60, 120, 250, 0], index=1, key="wb_duration",
                         format_func=lambda n: f"最近 {n} 个有价日" if n else "全部历史")
    window = clean.tail(count) if count else clean
    show_research_chart(history_chart(window, title, unit, source, cutoff, formula), workbook, "history")
    years = sorted(set(clean.index.year), reverse=True)
    prior = st.session_state.get("wb_preferred_years", years[:5])
    selected = st.multiselect("季节性对比年份", years, default=[y for y in prior if y in years],
                              key="wb_years_" + "_".join(map(str, years)))
    st.session_state["wb_preferred_years"] = selected
    show_research_chart(season_chart(clean, selected, title, unit, source, cutoff, formula), workbook, "season")
    with st.expander("历史报价明细"):
        st.dataframe(clean.rename(title).sort_index(ascending=False), use_container_width=True)


def _market_comparison(sources, families, first, second, product, unit, workbook, cutoff):
    options = [(src, name) for (src, name), columns in families.items()
               if first in columns and second in columns
               and resolve_metric_metadata(src, name + first)["unit"] == unit]
    with st.expander(f"跨品种对照 · {first}−{second}"):
        selected = st.multiselect("对照品种", options,
            default=[k for k in options if k[1] in {product, "PP", "L", "PL"}],
            format_func=lambda k: k[1], key=f"wb_compare_{unit}_{first}_{second}")
        lines = []
        for source, name in selected:
            values = month_spread(market_months(sources, source, name), first, second).loc[:pd.Timestamp(cutoff)].dropna().tail(120)
            lines.append((name, values, pd.Series(values.index, index=values.index)))
        chart = research_chart(f"{first}−{second} 月差 · 跨品种对照", lines, unit, Path(workbook).name,
                               cutoff, "同日报价相减 · 各品种最近 120 个有价日")
        show_research_chart(chart, workbook, "compare")


def render_workbench(page, workbook, sources, portfolios, strategies, downstream_meta, config):
    last_dates = [f.dropna(how="all").index.max() for f in sources.values() if not f.empty]
    valid_dates = [d for d in last_dates if pd.notna(d)]
    if not valid_dates:
        st.warning("工作簿内没有有效报价。")
        return
    cutoff = st.sidebar.date_input("研究截止日", value=max(valid_dates).date(), key="wb_cutoff")
    if page == "现货与基差":
        source = st.selectbox("数据类型", ["spot", "basis", "downstream", "manual", "wind_continue", "wind"],
                              format_func=SOURCE_LABELS.get, key="wb_source")
        frame = sources[source]
        groups = series_groups(source, list(frame), downstream_meta)
        if frame.empty or not groups:
            st.info("该数据来源没有有效指标。")
            return
        group = st.selectbox("指标分类", list(groups), key=f"wb_group_{source}")
        metric = st.selectbox("品种、地区或牌号", groups[group], key=f"wb_metric_{source}_{group}")
        metadata = resolve_metric_metadata(source, metric)
        unit = frame.attrs.get("column_units", {}).get(metric) or metadata["unit"]
        _series_views(frame[metric], metric, unit, workbook, cutoff, f"{SOURCE_LABELS[source]} · {metric}")
        return

    if page == "品种行情":
        families = market_families(sources)
        if not families:
            st.info("工作簿没有按月合约列。")
            return
        preferred = ["PP", "L", "PL", "LPG", "MA"]
        products = sorted(families, key=lambda k: (preferred.index(k[1]) if k[1] in preferred else 99, k))
        controls = st.columns([1.3, 2, 1, 1])
        source, product = controls[0].selectbox("品种", products, format_func=lambda k: f"{k[1]} · {SOURCE_LABELS[k[0]]}", key="wb_product")
        frame = market_months(sources, source, product)
        unit = resolve_metric_metadata(source, product + frame.columns[0])["unit"]
        adjacent = adjacent_spreads(frame)
        views = ["自定义两月价差", "逐月价格"] if len(frame.columns) > 1 else ["逐月价格"]
        if not adjacent.empty:
            views.append("逐月相邻月差")
        mode = controls[1].radio("行情视图", views, horizontal=True, key="wb_mode")
        options = frame.columns.tolist()
        if mode == "逐月相邻月差":
            frame = adjacent
            pair = _select_month("月差（第一腿减第二腿）", list(frame), "adj", list(frame)[0], controls[2])
            series, title, curve_title = frame[pair], f"{product} {pair}", f"{product} 相邻月差"
        else:
            first = _select_month("第一腿月份" if mode == "自定义两月价差" else "交割月", options, "first", "01", controls[2])
            curve_title = f"{product} 合约价格"
            if mode == "自定义两月价差":
                second = _select_month("减去第二腿月份", [m for m in options if m != first], "second", "05", controls[3])
                series, title = month_spread(frame, first, second), f"{product}{first} − {product}{second}"
            else:
                series, title = frame[first], f"{product}{first}"
        formula = f"{title} · 底表固定月号连续序列，跨年归属按底表合约滚动"
    else:
        categories = strategies.loc[strategies["Enabled"], "Category"].dropna().unique().tolist()
        categories = list(dict.fromkeys([POLYMER_MOPJ_CATEGORY, L_MINUS_PP, *categories]))
        controls = st.columns([2, 1.5, 1])
        product = controls[0].selectbox("固定头寸", categories, format_func=lambda k: FIXED_LABELS.get(k, k), key="wb_position")
        weight = 50
        if product == POLYMER_MOPJ_CATEGORY:
            weight = controls[1].slider("L 占比（%）", 0, 100, 50, key="wb_weight")
            controls[1].caption(f"L {weight}%　／　PP {100-weight}%　·　同月 MOPJ 按当日汇率折人民币")
        frame, unit, formulas = position_months(sources, portfolios, strategies, product, weight,
                                                config["excel"].get("fx_column", "USDCHY"))
        if frame.empty:
            st.info("这个预设没有独立的逐月合约。完整配方可在「组合与风险分析」查看。")
            return
        m = _select_month("交割月", list(frame), "fixed_month", "01", controls[2])
        curve_title = FIXED_LABELS.get(product, product)
        if product == POLYMER_MOPJ_CATEGORY:
            curve_title += f"（L {weight}% / PP {100-weight}%）"
        series, title, formula = frame[m], f"{curve_title} {m}月", formulas[m]

    st.subheader(title)
    snapshots = curve_snapshots(frame, cutoff)
    view = st.radio("结构展示", ["各日曲线", "逐月变化"], horizontal=True, key="wb_curve_view")
    periods = st.multiselect("曲线比较日", SNAPSHOTS, default=list(SNAPSHOTS), key="wb_offsets")
    st.caption("1、3 日按有报价的观察日计。周、月从最新报价日回溯，节假日取目标日及之前最近报价。")
    change = view == "逐月变化"
    show_research_chart(structure_chart(snapshots, periods, change, curve_title, unit, Path(workbook).name, cutoff),
                        workbook, "curve")
    if snapshots:
        current = snapshots["最新"][1]
        rows = {f"{label} · {day:%Y-%m-%d}": current - row if change else row
                for label, (day, row) in snapshots.items() if label in periods and not (change and label == "最新")}
        with st.expander("逐月结构数值", expanded=True):
            st.dataframe(pd.DataFrame(rows).T, use_container_width=True)
    if page == "品种行情" and mode == "自定义两月价差":
        _market_comparison(sources, families, first, second, product, unit, workbook, cutoff)
    _series_views(series, title, unit, workbook, cutoff, formula)
