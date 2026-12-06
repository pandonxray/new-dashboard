"""Product-linked futures curves, positions and delivery-month seasonality."""

from hashlib import sha256
from html import escape
from io import BytesIO
from pathlib import Path
import re

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from .dashboard_data import SOURCE_LABELS
from .metric_metadata import resolve_metric_metadata
from .monthly_research import (L_MINUS_PP, SNAPSHOTS, STRUCTURE_VIEWS, delivery_axis, market_families,
                              market_months, month_spread, position_months, curve_snapshots)
from .portfolio_engine import POLYMER_MOPJ_CATEGORY, polymer_mopj_label
from .report_pages import _build_section_contact_sheet
from .research_charts import season_chart, structure_chart
from .research_workbench import select_polymer_weight, weekly_pins
from .season_controls import season_controls
from .season_legend import freeze_season, show_chart, visible_season
from .seasonal_engine import seasonal_sample


PRODUCTS = {"PL": "丙烯", "LPG": "液化石油气", "PP": "聚丙烯", "L": "线性聚乙烯",
            "MA": "甲醇", "FEI": "远东丙烷", "CP": "沙特丙烷 CP", "MB": "美湾丙烷", "NAP": "石脑油 MOPJ"}
PL_LPG = "PL − 1.18 × LPG"
CALENDAR = "本品种跨期价差"
LABELS = {"Domestic_PDH": "内盘 PDH（PP 口径）", "FEI_PDH": "外盘 PDH（PP / FEI）",
          "PP-PL": "PP − PL", "PP-L": "PP − L", "LPG内外价差": "LPG 内外价差", PL_LPG: PL_LPG}
PREFERRED = {"PL": "PP-PL", "LPG": "Domestic_PDH", "PP": POLYMER_MOPJ_CATEGORY, "L": L_MINUS_PP,
             "MA": "MTO", "FEI": "FEI_PDH", "CP": "FEI-CP", "MB": "FEI-MB", "NAP": "FEI-MOPJ"}
CHAIN = {"PL": ("Domestic_PDH", "FEI_PDH"), "LPG": ("FEI_PDH", "FEI-CP", "FEI-MB")}
DEFAULT_PERIODS = ("3 有价日前", "1 周前", "1 个月前", "3 个月前")


def related_positions(product, strategies, families):
    """Determine direct exposures from monthly formula legs. Indirect references are explicitly named."""
    pattern = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(product)}(?:0[1-9]|1[0-2])(?![A-Za-z0-9_])")
    enabled = strategies.loc[strategies["Enabled"]]
    related = dict.fromkeys(enabled.loc[enabled["Formula"].str.contains(pattern, na=False), "Category"], "直接头寸")
    for category, legs in ((L_MINUS_PP, ("L", "PP")), (PL_LPG, ("PL", "LPG"))):
        if product in legs and all(("wind", leg) in families for leg in legs):
            related[category] = "直接头寸"
    for category in CHAIN.get(product, ()):
        if category in set(enabled["Category"]):
            related.setdefault(category, "产业链参照")
    related[CALENDAR] = "跨期"
    return dict(sorted(related.items(), key=lambda kv: (kv[0] != PREFERRED.get(product), kv[1] == "产业链参照",
                                                          kv[0] == CALENDAR, kv[0])))


def calendar_pairs(columns, gap):
    pairs = {}
    for month in columns:
        other = f"{(int(month) - 1 + gap) % 12 + 1:02d}"
        if other in columns:
            pairs[month] = other
    return pairs


def position_data(category, market, product, sources, portfolios, strategies, weight, fx, gap, unit):
    if category == CALENDAR:
        pairs = calendar_pairs(market.columns, gap)
        series = {a: month_spread(market, a, b) for a, b in pairs.items()}
        return pd.DataFrame(series, index=market.index), unit, {a: f"{product}{a} − {product}{b}" for a,b in pairs.items()}
    if category == PL_LPG:
        pl = market_months(sources, "wind", "PL")
        pg = market_months(sources, "wind", "LPG")
        columns = pl.columns.intersection(pg.columns)
        return pl[columns] - 1.18 * pg[columns], "元/吨", {m: f"PL{m} − 1.18 × LPG{m}" for m in columns}
    return position_months(sources, portfolios, strategies, category, weight, fx)


def _position_label(category, weight):
    return polymer_mopj_label(weight) if category == POLYMER_MOPJ_CATEGORY else LABELS.get(category, category)


def _curves(frame, dates, title, unit, source, cutoff, axis_mode, anchor, changes):
    snapshots = curve_snapshots(frame, cutoff)
    chart = structure_chart(snapshots, ["最新", *dates], changes, title, unit, source, cutoff, axis_mode, axis_anchor=anchor)
    if chart:
        chart.meta.update(source_label=source, freshness_reference_date=str(cutoff), futures_board=True)
    return chart


def _card(artifact, key, height):
    if artifact is None:
        st.info("当前选择没有可绘制的报价。")
        return None
    fig = go.Figure(artifact.fig)
    # The card header and export both carry the observation date and units.
    fig.layout.annotations = [tag for tag in fig.layout.annotations
                              if not (tag.xref == "paper" and tag.yref == "paper" and (tag.yshift or 0) < 0)]
    seasonal = "season_current" in fig.layout.meta
    fig.update_layout(height=height, margin=dict(l=60, r=90 if seasonal else 18, t=20, b=64),
                      title_text="", legend=dict(orientation="h", x=0, y=-.18 if height < 400 else -.09,
                                                 xanchor="left", yanchor="top", font_size=10))
    if seasonal:
        # The card supplies the title. Refit the visible years without repeating the header.
        fig.update_layout(meta={**fig.layout.meta, "season_card_header": True})
    if not seasonal:
        fig.update_layout(margin=dict(t=25, b=88 if len(fig.data) <= 5 else 102),
                          legend=dict(xref="container", yref="container", x=.04, y=.01, yanchor="bottom"))
        for trace in fig.data:
            day = pd.Timestamp(trace.meta["date"])
            trace.name = f"{trace.meta['period'].replace(' ', '')} · {day:%m/%d}"
    with st.container(border=True):
        st.markdown(f"**{artifact.title}**")
        st.caption(f"{artifact.meta['source_label']}　·　{artifact.meta['unit']}　·　报价截至 {artifact.meta['latest_date']}")
        view = show_chart(fig, key=key, config={"displaylogo": False})
    hidden = {t.legendgroup for t in view.data if t.visible == "legendonly"}
    return freeze_season(artifact, visible_season(artifact.fig, hidden)) if seasonal and hidden else artifact


def _quote_strip(market, anchor, unit, position, series, pos_unit):
    row = market.iloc[-1].dropna()
    axis = delivery_axis(row.index, anchor)
    near = axis[0]["month"]
    near_name = f"{axis[0]['relative_month']}（{near}月）"
    def tile(label, value, note):
        return f"<div><span>{escape(label)}</span><strong>{value:,.2f}</strong><small>{escape(note)}</small></div>"
    tiles = [tile(f"近端合约 · {near_name}", row[near], f"{anchor:%Y-%m-%d} · {unit}")]
    if len(axis) > 1:
        second = axis[1]["month"]
        spread = row[near] - row[second]
        direction = "近月升水" if spread > 0 else "近月贴水" if spread < 0 else "近远月持平"
        tiles.append(tile(f"近端月差 · {near}−{second}", spread, f"{direction} · {unit}"))
    if not series.empty:
        tiles.append(tile(position, series.iloc[-1], f"{series.index[-1]:%Y-%m-%d} · {pos_unit}"))
        if len(series) > 5:
            tiles.append(tile("头寸较 5 个有价日前", series.iloc[-1] - series.iloc[-6],
                              f"{series.index[-6]:%m/%d} → {series.index[-1]:%m/%d} · {pos_unit}"))
    st.html('<section class="futures-quote-strip">' + "".join(tiles) + "</section>")


def render_futures_section(workbook, sources, portfolios, strategies, config):
    families = market_families(sources)
    if not families:
        st.info("工作簿中没有可用的分月合约。")
        return
    ordered = sorted(families, key=lambda k: (list(PRODUCTS).index(k[1]) if k[1] in PRODUCTS else 99, k))
    last_dates = [f.dropna(how="all").index.max() for f in sources.values() if not f.empty]
    latest = max((d for d in last_dates if pd.notna(d)), default=None)
    if latest is None:
        st.info("工作簿中没有有效报价。")
        return
    cutoff = st.sidebar.date_input("研究截止日", value=latest.date(), key="fut_cutoff")
    top = st.columns([1.15, 1.6, 1.1])
    src, product = top[0].selectbox("期货品种", ordered, format_func=lambda k: f"{PRODUCTS.get(k[1], k[1])} · {k[1]}",
                                     key="fut_product")
    market = market_months(sources, src, product).loc[:pd.Timestamp(cutoff)].dropna(how="all")
    if market.empty:
        st.info(f"{product} 在所选研究截止日之前没有分月报价。")
        return
    anchor = market.index[-1]
    unit = resolve_metric_metadata(src, product + market.columns[0])["unit"]
    links = related_positions(product, strategies, families)
    weight = st.session_state.get("research_l_percent", 50)
    category = top[1].selectbox("相关头寸", list(links), key=f"fut_position_{product}",
                                format_func=lambda c: f"{_position_label(c, weight)} · {links[c]}")
    gaps = [n for n in range(1, 12) if calendar_pairs(market.columns, n)]
    gap = gaps[0] if gaps else 1
    if category == CALENDAR and gaps:
        gap = st.selectbox("远腿距近腿的月数", gaps, key=f"fut_gap_{product}",
                           format_func=lambda n: f"{n} 个月")
    if category == POLYMER_MOPJ_CATEGORY:
        weight = select_polymer_weight(st, "fut_weight")
    fx = config["excel"].get("fx_column", "USDCHY")
    frame, pos_unit, formulas = position_data(category, market, product, sources, portfolios, strategies, weight, fx, gap, unit)
    frame = frame.loc[:pd.Timestamp(cutoff)].dropna(how="all") if not frame.empty else frame
    available = frame.dropna(axis=1, how="all").columns if not frame.empty else []
    axis = delivery_axis(available, anchor)
    relative = {r["month"]: r["relative_month"] for r in axis}
    options = list(relative)
    pairs = calendar_pairs(market.columns, gap) if category == CALENDAR else {}
    def month_label(m):
        return f"{relative[m]}（{m}−{pairs[m]}月）" if pairs else f"{relative[m]}（{m}月）"
    focus = top[2].selectbox("季节图合约", options, index=next((i for i,r in enumerate(axis) if r["offset"] >= 2),0),
                             format_func=month_label, key=f"fut_month_{product}_{category}_{gap}") if options else None
    name = _position_label(category, weight)
    pos_title = f"{product} 跨 {gap} 月价差" if category == CALENDAR else name
    market_title = f"{PRODUCTS.get(product,product)}（{product}）"
    series = frame[focus].dropna() if focus else pd.Series(dtype=float)
    formula = formulas.get(focus, "")
    st.subheader(f"{PRODUCTS.get(product,product)}期货结构")
    st.caption(f"M = {anchor:%Y年%m月}。两张结构图以品种最新报价月为共同横轴，各条曲线使用同一天的实际报价。")
    _quote_strip(market, anchor, unit, f"{pos_title} · {focus}月", series, pos_unit)
    with st.expander("图表设置与计算口径"):
        settings = st.columns([1, 1])
        axis_mode = settings[0].radio("结构横轴", list(STRUCTURE_VIEWS), horizontal=True, format_func=STRUCTURE_VIEWS.get, key="fut_axis")
        changes = settings[1].radio("结构口径", ["价格或价差", "较比较日变化"], horizontal=True, key="fut_changes") == "较比较日变化"
        dates = st.multiselect("结构比较日", SNAPSHOTS[1:], default=DEFAULT_PERIODS, key="fut_dates")
        st.caption("1、3 有价日按报价记录倒推；周、月取目标日及之前最近的报价。缺失交割月留空。")
        if formula:
            st.text(formula)
        if category in (PL_LPG,"PP-PL","Domestic_PDH","FEI_PDH"):
            st.caption("上述头寸按所列期货或外盘报价公式计算。装置现金利润另见「下游指标」。")
        season_window = season_controls(f"fut_season_{product}_{category}_{focus}", series.index.min(), series.index.max()) if not series.empty else None
    left_art = _curves(market, dates, market_title, unit, SOURCE_LABELS[src], cutoff, axis_mode, anchor, changes)
    pos_source = "同品种跨期" if category == CALENDAR else "期货价差" if category == PL_LPG else "预设组合"
    right_art = _curves(frame, dates, pos_title, pos_unit, pos_source, cutoff, axis_mode, anchor, changes) if not frame.empty else None
    if pairs and right_art:
        ax = right_art.meta["monthly_axis"]
        ticktext = [f"{r['relative_month']}<br>{r['month']}−{pairs[r['month']]}" if axis_mode == "rolling" else
                    f"{r['month']}−{pairs[r['month']]}" for r in ax]
        right_art.fig.update_xaxes(ticktext=ticktext)
        for trace in right_art.fig.data:
            trace.customdata = [f"{r['relative_month']} · {r['month']}−{pairs[r['month']]}月" for r in ax]
    sample = seasonal_sample(series, **season_window) if season_window else pd.Series(dtype=float)
    seasonal = None
    if not sample.empty:
        seasonal = season_chart(sample, sorted(set(sample.index.year)), f"{pos_title} · {month_label(focus)}", pos_unit,
                                Path(workbook).name, cutoff, formula, months=season_window["months"])
        seasonal.meta.update(source_label="固定交割月", freshness_reference_date=str(cutoff))
    left, right = st.columns([1.12, 1], gap="small")
    with left:
        a = _card(left_art, "fut_market_plot", 602)
    with right:
        b = _card(right_art, "fut_position_plot", 230)
        c = _card(seasonal, "fut_season_plot", 248)
    items = [item for item in (a,b,c) if item and item.fig.data]
    if items:
        for item in items:
            item.meta["first_date"] = item.meta["window_start"]
        pin,export = st.columns([1,2])
        pins = weekly_pins(workbook)
        if pin.button("加入本周选图", key="fut_pin", disabled=all(i.chart_id in pins for i in items)):
            pins.update({i.chart_id:i for i in items})
            st.rerun()
        signature = sha256("|".join(item.fig.to_json() + item.title for item in items).encode()).hexdigest()
        if export.button("生成整版 PNG", key="fut_export"):
            description = f"{pos_title}　·　{month_label(focus)} 固定交割月季节性" if focus else pos_title
            try:
                sheet = _build_section_contact_sheet(items, f"{market_title}期货结构", description, "Dashboard 宽屏")
                buf = BytesIO()
                sheet.save(buf, format="PNG")
                st.session_state["fut_png"] = signature, buf.getvalue()
            except (ValueError, RuntimeError, OSError) as exc:
                st.error(f"整版出图失败：{exc}")
        saved = st.session_state.get("fut_png")
        if saved and saved[0] == signature:
            export.download_button("下载整版 PNG", saved[1], f"{product}_{cutoff}_期货结构.png", mime="image/png", on_click="ignore")
    if focus:
        st.caption(f"季节图按固定交割月比较历年报价。当前计算式：{formula}")
        with st.expander(f"{focus}月 · 相关头寸一览"):
            rows = []
            for link, relation in links.items():
                data, row_unit, row_formula = position_data(link, market, product, sources, portfolios, strategies, weight, fx, gap, unit)
                if focus not in data:
                    continue
                quotes = data[focus].loc[:pd.Timestamp(cutoff)].dropna()
                if quotes.empty:
                    continue
                rows.append({"头寸": _position_label(link,weight), "关联": relation, "公式": row_formula[focus],
                             "报价日": quotes.index[-1].date(), "最新值": float(quotes.iloc[-1]),
                             "较5个有价日前": float(quotes.iloc[-1]-quotes.iloc[-6]) if len(quotes)>5 else None, "单位":row_unit})
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
