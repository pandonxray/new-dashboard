from hashlib import sha256
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st

from .dashboard_data import SOURCE_LABELS, series_groups
from .metric_metadata import resolve_metric_metadata
from .monthly_research import (
    L_MINUS_PP, SNAPSHOTS, STRUCTURE_VIEWS, delivery_axis, adjacent_spreads, curve_snapshots, market_families,
    market_months, month_spread, position_months,
)
from .portfolio_engine import POLYMER_MOPJ_CATEGORY, polymer_mopj_label
from .season_controls import season_controls
from .seasonal_engine import seasonal_sample
from .season_legend import freeze_season, show_chart
from .research_charts import history_chart, research_chart, season_chart, structure_chart

FIXED_LABELS = {"Domestic_PDH": "内盘 PDH", "FEI_PDH": "外盘 PDH（FEI）"}


def weekly_pins(workbook):
    return st.session_state.setdefault("research_weekly_pins", {}).setdefault(str(Path(workbook).resolve()), {})


def select_polymer_weight(container, key):
    if key not in st.session_state:
        st.session_state[key] = st.session_state.get("research_l_percent", 50)

    def remember_weight():
        st.session_state["research_l_percent"] = st.session_state[key]

    weight = container.slider("L 占比", 0, 100, format="%d%%", key=key, on_change=remember_weight)
    container.caption(f"PP 占比 {100 - weight}% · 按吨加权")
    return weight


def show_research_chart(artifact, workbook, key):
    if artifact is None:
        st.info("当前选择没有可绘制的有效报价。")
        return
    view = show_chart(artifact.fig, key=f"wb_plot_{key}", config={
        "displaylogo": False, "modeBarButtonsToRemove": ["select2d", "lasso2d"],
        "toImageButtonOptions": {"filename": artifact.title, "format": "png", "width": 1280,
                                 "height": int(artifact.fig.layout.height), "scale": 2},
    })
    artifact = freeze_season(artifact, view)
    pins = weekly_pins(workbook)
    added = artifact.chart_id in pins
    if st.button("已加入本周选图" if added else "加入本周选图", key=f"wb_pin_{key}", disabled=added or not artifact.fig.data):
        pins[artifact.chart_id] = artifact
        st.rerun()


def _select_month(label, options, key, default, container=st):
    # Widget identities change with the available contracts. Retain the user's month when possible.
    current = st.session_state.get(f"workbench_saved_{key}", default)
    index = options.index(current) if current in options else 0
    chosen = container.selectbox(label, options, index=index, key=f"wb_{key}_{'-'.join(options)}")
    st.session_state[f"workbench_saved_{key}"] = chosen
    return chosen


def render_series_view(clean, title, unit, workbook, cutoff, formula, view, scope="wb", history_default=120):
    source = Path(workbook).name
    if clean.empty:
        st.info("截至所选日期没有共同有效报价。")
        return
    if view == "历史走势":
        windows = [60, 120, 250, 0]
        count = st.selectbox("历史窗口", windows, index=windows.index(history_default), key=f"{scope}_duration",
                             format_func=lambda n: f"最近 {n} 个有价日" if n else "全部历史")
        window = clean.tail(count) if count else clean
        show_research_chart(history_chart(window, title, unit, source, cutoff, formula), workbook, f"{scope}_history")
    else:
        identity = sha256(f"{workbook}|{title}|{formula}".encode()).hexdigest()[:16]
        key = f"{scope}_season_{identity}"
        window = season_controls(key, clean.index.min(), clean.index.max())
        if window is None:
            return
        clean = seasonal_sample(clean, **window)
        if clean.empty:
            st.info("所选日期和月份内没有有效报价。")
            return
        years = sorted(set(clean.index.year), reverse=True)
        with st.expander("选择对照年份与参考带"):
            selected = st.multiselect("季节性对比年份", years, default=years,
                                      key=f"{key}_years_" + "_".join(map(str, years)))
            reference = st.checkbox("显示往年同旬参考", value=True, key=f"{scope}_season_reference",
                help="每月按上、中、下旬分组。先取各年当旬有效观察值的中位数，再对往年等权取中位数和25%–75%区间。每旬至少需要三个可见对照年。")
        if selected:
            st.caption(f"显示 {len(selected)} 个有价年份 · " + "、".join(map(str, sorted(selected))))
            show_research_chart(season_chart(clean, selected, title, unit, source, cutoff, formula, reference, window["months"]),
                                workbook, f"{scope}_season")
            clean = clean.loc[clean.index.year.isin(selected)]
        else:
            st.info("请选择至少一个年份以显示季节图。")
            return
    with st.expander("历史报价明细"):
        st.dataframe(clean.rename(title).sort_index(ascending=False), use_container_width=True)


def quote_summary(clean, title, unit, formula):
    if clean.empty:
        st.subheader(title)
        st.caption(formula)
        return
    change = f"{clean.iloc[-1] - clean.iloc[-2]:+,.2f}" if len(clean) > 1 else "—"
    st.html(f"""
        <section class="quote-strip">
            <div class="quote-name"><h2>{escape(title)}</h2>
                <details><summary>计算口径</summary><p>{escape(formula)}</p></details></div>
            <div><span>最近报价 · {escape(unit)}</span><strong>{clean.iloc[-1]:,.2f}</strong></div>
            <div><span>较上一有价日</span><b>{change}</b></div>
            <div><span>实际报价日</span><time>{clean.index[-1]:%Y-%m-%d}</time></div>
        </section>""")


def _market_comparison(sources, families, first, second, product, unit, workbook, cutoff):
    options = [(src, name) for (src, name), columns in families.items()
               if first in columns and second in columns
               and resolve_metric_metadata(src, name + first)["unit"] == unit]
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
        controls = st.columns([1, 1, 2])
        source = controls[0].selectbox("数据类型", ["spot", "basis", "downstream", "manual", "wind_continue", "wind"],
                              format_func=SOURCE_LABELS.get, key="wb_source")
        frame = sources[source]
        groups = series_groups(source, list(frame), downstream_meta)
        if frame.empty or not groups:
            st.info("该数据来源没有有效指标。")
            return
        group = controls[1].selectbox("指标分类", ["全部", *groups], key=f"wb_group_{source}")
        options = list(dict.fromkeys(name for names in groups.values() for name in names)) if group == "全部" else groups[group]
        preferred = next((name for name in options if str(name).startswith("丙烯：") and "山东" in str(name)), options[0])
        metric = controls[2].selectbox("搜索品种、地区或牌号", options, index=options.index(preferred),
                                      key=f"wb_metric_{source}_{group}")
        metadata = resolve_metric_metadata(source, metric)
        unit = frame.attrs.get("column_units", {}).get(metric) or metadata["unit"]
        clean = frame[metric].loc[:pd.Timestamp(cutoff)].dropna()
        formula = f"{SOURCE_LABELS[source]} · {metric}"
        quote_summary(clean, metric, unit, formula)
        view = st.radio("分析视图", ["历史走势", "季节性"], horizontal=True, key="wb_spot_view")
        render_series_view(clean, metric, unit, workbook, cutoff, formula, view)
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
        mix_label = polymer_mopj_label(st.session_state.get("research_l_percent", 50))

        def position_label(category):
            if category == POLYMER_MOPJ_CATEGORY:
                return mix_label
            return FIXED_LABELS.get(category, category)

        product = controls[0].selectbox("固定头寸", categories, format_func=position_label, key="wb_position")
        weight = 50
        if product == POLYMER_MOPJ_CATEGORY:
            weight = select_polymer_weight(controls[1], "wb_weight")
        frame, unit, formulas = position_months(sources, portfolios, strategies, product, weight,
                                                config["excel"].get("fx_column", "USDCHY"))
        if frame.empty:
            st.info("这个预设没有独立的逐月合约。完整配方可在「组合与风险分析」查看。")
            return
        m = _select_month("交割月", list(frame), "fixed_month", "01", controls[2])
        curve_title = FIXED_LABELS.get(product, product)
        if product == POLYMER_MOPJ_CATEGORY:
            curve_title = polymer_mopj_label(weight)
        series, title, formula = frame[m], f"{curve_title} {m}月", formulas[m]

    clean = series.loc[:pd.Timestamp(cutoff)].dropna()
    quote_summary(clean, title, unit, formula)
    views = ["逐月结构", "结构变化", "历史走势", "季节性"]
    view_key = f"wb_view_{page}"
    if page == "品种行情" and mode == "自定义两月价差":
        views = ["历史走势", "季节性", "跨品种对照", "品种全合约结构", "品种全合约结构变化"]
        view_key = "wb_view_market_spread"
    view = st.radio("分析视图", views, horizontal=True, key=view_key, label_visibility="collapsed")
    if view in ("历史走势", "季节性"):
        render_series_view(clean, title, unit, workbook, cutoff, formula, view)
        return
    if view == "跨品种对照":
        _market_comparison(sources, families, first, second, product, unit, workbook, cutoff)
        return
    snapshots = curve_snapshots(frame, cutoff)
    with st.expander("选择曲线比较日"):
        periods = st.multiselect("曲线比较日", SNAPSHOTS, default=list(SNAPSHOTS), key="wb_offsets")
        st.caption("1、3 日按有报价的观察日计。周、月从最新报价日回溯，节假日取目标日及之前最近报价。")
    change = view in ("结构变化", "品种全合约结构变化")
    view_choice = st.radio("结构横轴", ["rolling", "fixed", "both"], horizontal=True,
                           format_func=lambda k: STRUCTURE_VIEWS.get(k, "两图对照"), key=f"wb_structure_axis_{page}")
    for axis_view in (("rolling", "fixed") if view_choice == "both" else (view_choice,)):
        chart = structure_chart(snapshots, periods, change, curve_title, unit, Path(workbook).name, cutoff, axis_view)
        show_research_chart(chart, workbook, f"curve_{axis_view}")
    if snapshots:
        current = snapshots["最新"][1]
        rows = {f"{label} · {day:%Y-%m-%d}": current - row if change else row
                for label, (day, row) in snapshots.items() if label in periods and not (change and label == "最新")}
        with st.expander("逐月结构数值"):
            day = snapshots["最新"][0]
            axis = delivery_axis(current.index, day, "rolling" if view_choice == "both" else view_choice)
            detail = pd.DataFrame(rows).T.reindex(columns=[r["month"] for r in axis])
            if view_choice != "fixed":
                detail.columns = [f"{r['relative_month']} · {r['month']}月" for r in axis]
            st.dataframe(detail, use_container_width=True)
