from __future__ import annotations

import logging
import os
import re
import sys
import tempfile
from html import escape
from itertools import count
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

if not hasattr(np, "unicode_"):
    np.unicode_ = np.str_

_PLOTLY_KEY_COUNTER = count()

try:
    from .dashboard_data import load_dashboard_data, merge_formula_inputs
    from .data_freshness import diagnose_metric_freshness, format_freshness_warning, latest_reference_date
    from .driver_engine import (
        build_driver_diagnostics,
        build_driver_package,
        compute_factor_sensitivity,
        decompose_change_between_dates,
        run_driver_scenarios,
    )
    from .futures_section import render_futures_section
    from .research_workbench import quote_summary, render_series_view, render_workbench, select_polymer_weight, show_research_chart
    from .monthly_research import strategy_month
    from .research_charts import history_chart, research_chart
    from .industry_engine import NETBACK_WEIGHTS, NORMALIZED_NETBACK, POWDER_REGION_METRICS
    from .metric_metadata import resolve_metric_metadata
    from .portfolio_engine import POLYMER_MOPJ_CATEGORY, build_portfolios, polymer_mopj_label, polymer_mopj_strategies
    from .season_controls import season_controls
    from .season_legend import show_chart
    from .chart_factory import SEASON_CURRENT_INK, comparison_line, CurveEnd, build_seasonal_chart, build_spread_structure_chart, label_curve_ends
    from .report_pages import render_report_page
    from .risk_engine import build_risk_report, percentile_of_value, var_es_over_window, zscore_of_value
    from .seasonal_engine import remove_feb29, seasonal_matrix, seasonal_sample, seasonal_stats
    from .utils import default_workbook_path, load_yaml, setup_logging
except ImportError:
    from src.dashboard_data import load_dashboard_data, merge_formula_inputs
    from src.data_freshness import diagnose_metric_freshness, format_freshness_warning, latest_reference_date
    from src.driver_engine import (
        build_driver_diagnostics,
        build_driver_package,
        compute_factor_sensitivity,
        decompose_change_between_dates,
        run_driver_scenarios,
    )
    from src.futures_section import render_futures_section
    from src.research_workbench import quote_summary, render_series_view, render_workbench, select_polymer_weight, show_research_chart
    from src.monthly_research import strategy_month
    from src.research_charts import history_chart, research_chart
    from src.industry_engine import NETBACK_WEIGHTS, NORMALIZED_NETBACK, POWDER_REGION_METRICS
    from src.metric_metadata import resolve_metric_metadata
    from src.portfolio_engine import POLYMER_MOPJ_CATEGORY, build_portfolios, polymer_mopj_label, polymer_mopj_strategies
    from src.season_controls import season_controls
    from src.season_legend import show_chart
    from src.chart_factory import SEASON_CURRENT_INK, comparison_line, CurveEnd, build_seasonal_chart, build_spread_structure_chart, label_curve_ends
    from src.report_pages import render_report_page
    from src.risk_engine import build_risk_report, percentile_of_value, var_es_over_window, zscore_of_value
    from src.seasonal_engine import remove_feb29, seasonal_matrix, seasonal_sample, seasonal_stats
    from src.utils import default_workbook_path, load_yaml, setup_logging


if getattr(sys, "frozen", False):
    BASE_DIR = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))
else:
    BASE_DIR = Path(__file__).resolve().parents[1]

APP_CONFIG = load_yaml(BASE_DIR / "config" / "app.yaml")
METRIC_CONFIG = load_yaml(BASE_DIR / "config" / "metric.yaml")
REPORT_CONFIG = load_yaml(BASE_DIR / "config" / "report_charts.yaml")
RESEARCH_CONFIG = load_yaml(BASE_DIR / "config" / "research.yaml")
setup_logging(APP_CONFIG.get("logging", {}).get("level", "INFO"), APP_CONFIG.get("logging", {}).get("file"))
logger = logging.getLogger(__name__)

SOURCE_LABELS = {
    "wind": "Wind期货",
    "wind_continue": "连续/活跃合约",
    "manual": "Manual外盘",
    "spot": "现货产业链",
    "basis": "基差",
    "downstream": "下游衍生指标",
}
SOURCE_COLORS = {
    "wind": "#6f8fa8",
    "wind_continue": "#97a7c3",
    "manual": "#87a9b6",
    "spot": "#b88968",
    "basis": "#8aa08d",
    "downstream": "#7aa38f",
}
PLOT_TEMPLATE = "plotly_white"
PRESET_STRUCTURE_PREFIX = "__preset_combo_structure"
PRESET_STRUCTURE_MONTHS = [f"{month:02d}" for month in range(1, 13)]
PRESET_CATEGORY_LABEL_OVERRIDES = {
    "Domestic_PDH": "内盘PDH",
    "FEI_PDH": "外盘PDH",
}
CHINESE_NEW_YEAR_DATES = {
    2000: "2000-02-05",
    2001: "2001-01-24",
    2002: "2002-02-12",
    2003: "2003-02-01",
    2004: "2004-01-22",
    2005: "2005-02-09",
    2006: "2006-01-29",
    2007: "2007-02-18",
    2008: "2008-02-07",
    2009: "2009-01-26",
    2010: "2010-02-14",
    2011: "2011-02-03",
    2012: "2012-01-23",
    2013: "2013-02-10",
    2014: "2014-01-31",
    2015: "2015-02-19",
    2016: "2016-02-08",
    2017: "2017-01-28",
    2018: "2018-02-16",
    2019: "2019-02-05",
    2020: "2020-01-25",
    2021: "2021-02-12",
    2022: "2022-02-01",
    2023: "2023-01-22",
    2024: "2024-02-10",
    2025: "2025-01-29",
    2026: "2026-02-17",
    2027: "2027-02-06",
    2028: "2028-01-26",
    2029: "2029-02-13",
    2030: "2030-02-03",
    2031: "2031-01-23",
    2032: "2032-02-11",
    2033: "2033-01-31",
    2034: "2034-02-19",
    2035: "2035-02-08",
    2036: "2036-01-28",
}
CHINESE_NEW_YEAR = {year: pd.Timestamp(value) for year, value in CHINESE_NEW_YEAR_DATES.items()}
LUNAR_BASE_DATE = pd.Timestamp("1900-01-31")
LUNAR_INFO = [
    0x04BD8, 0x04AE0, 0x0A570, 0x054D5, 0x0D260, 0x0D950, 0x16554, 0x056A0, 0x09AD0, 0x055D2,
    0x04AE0, 0x0A5B6, 0x0A4D0, 0x0D250, 0x1D255, 0x0B540, 0x0D6A0, 0x0ADA2, 0x095B0, 0x14977,
    0x04970, 0x0A4B0, 0x0B4B5, 0x06A50, 0x06D40, 0x1AB54, 0x02B60, 0x09570, 0x052F2, 0x04970,
    0x06566, 0x0D4A0, 0x0EA50, 0x06E95, 0x05AD0, 0x02B60, 0x186E3, 0x092E0, 0x1C8D7, 0x0C950,
    0x0D4A0, 0x1D8A6, 0x0B550, 0x056A0, 0x1A5B4, 0x025D0, 0x092D0, 0x0D2B2, 0x0A950, 0x0B557,
    0x06CA0, 0x0B550, 0x15355, 0x04DA0, 0x0A5D0, 0x14573, 0x052D0, 0x0A9A8, 0x0E950, 0x06AA0,
    0x0AEA6, 0x0AB50, 0x04B60, 0x0AAE4, 0x0A570, 0x05260, 0x0F263, 0x0D950, 0x05B57, 0x056A0,
    0x096D0, 0x04DD5, 0x04AD0, 0x0A4D0, 0x0D4D4, 0x0D250, 0x0D558, 0x0B540, 0x0B5A0, 0x195A6,
    0x095B0, 0x049B0, 0x0A974, 0x0A4B0, 0x0B27A, 0x06A50, 0x06D40, 0x0AF46, 0x0AB60, 0x09570,
    0x04AF5, 0x04970, 0x064B0, 0x074A3, 0x0EA50, 0x06B58, 0x055C0, 0x0AB60, 0x096D5, 0x092E0,
    0x0C960, 0x0D954, 0x0D4A0, 0x0DA50, 0x07552, 0x056A0, 0x0ABB7, 0x025D0, 0x092D0, 0x0CAB5,
    0x0A950, 0x0B4A0, 0x0BAA4, 0x0AD50, 0x055D9, 0x04BA0, 0x0A5B0, 0x15176, 0x052B0, 0x0A930,
    0x07954, 0x06AA0, 0x0AD50, 0x05B52, 0x04B60, 0x0A6E6, 0x0A4E0, 0x0D260, 0x0EA65, 0x0D530,
    0x05AA0, 0x076A3, 0x096D0, 0x04AFB, 0x04AD0, 0x0A4D0, 0x1D0B6, 0x0D250, 0x0D520, 0x0DD45,
    0x0B5A0, 0x056D0, 0x055B2, 0x049B0, 0x0A577, 0x0A4B0, 0x0AA50, 0x1B255, 0x06D20, 0x0ADA0,
    0x14B63,
]
LUNAR_MONTH_NAMES = ["正月", "二月", "三月", "四月", "五月", "六月", "七月", "八月", "九月", "十月", "冬月", "腊月"]
LUNAR_DAY_NAMES = [
    "初一", "初二", "初三", "初四", "初五", "初六", "初七", "初八", "初九", "初十",
    "十一", "十二", "十三", "十四", "十五", "十六", "十七", "十八", "十九", "二十",
    "廿一", "廿二", "廿三", "廿四", "廿五", "廿六", "廿七", "廿八", "廿九", "三十",
]


def _inject_theme() -> None:
    st.markdown(
        """
        <style>
        :root {
            --ink: #143247; --text: #193448; --muted: #506b7c; --line: #d7e3eb;
            --accent: #0c6092; --tint: #e3f1fa; --panel: #fff;
        }
        .stApp { background: #f5f8fb; color: var(--ink);
            font-family: "Segoe UI", "Microsoft YaHei", sans-serif; }
        .block-container { max-width: 1480px; padding: 3.7rem clamp(.85rem, 3vw, 3.25rem) 3rem; }
        [data-testid="stHeader"] { background: rgba(245,248,251,.94); }
        [data-testid="stSidebar"] { background: #edf3f7; border-right: 1px solid var(--line); }
        [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p { color: var(--muted); }
        .desk-header { display: flex; align-items: center; justify-content: space-between;
            gap: 1rem; flex-wrap: wrap; padding: 1.1rem 1.5rem; border-radius: 12px;
            background: linear-gradient(108deg,#102b40 0%,#174661 75%,#1e5572 100%);
            box-shadow: 0 3px 12px rgba(16,43,64,.08); color: #fff; }
        .desk-header h1 { color: white; font-size: clamp(1.3rem,2.2vw,1.95rem);
            font-weight: 650; line-height: 1.3; letter-spacing: .015em; margin: 0; padding: 0; }
        .desk-brand { display: flex; align-items: center; gap: .85rem; }
        .desk-mark { display: flex; align-items: flex-end; gap: 3px; border-bottom: 2px solid #79caff; padding-bottom: 4px; }
        .desk-mark i { display: block; width: 4px; background: #79caff; height: 11px; }
        .desk-mark i:nth-child(2) { height: 18px; }
        .desk-mark i:nth-child(3) { height: 24px; background: #c5e7fe; }
        .desk-source { color: #d6edf8; font-size: .8rem; overflow-wrap: anywhere; }
        .desk-source b { color: #fff; font-weight: 600; }
        .quote-strip { display:grid; grid-template-columns:minmax(12rem,2fr) repeat(3,minmax(6rem,1fr));
            align-items:center; gap:.65rem 1.25rem; background:white; border:1px solid var(--line);
            border-left:4px solid var(--accent); border-radius:8px; padding:.7rem 1.05rem; }
        .futures-quote-strip { display:grid;grid-template-columns:repeat(auto-fit,minmax(145px,1fr));background:white;
            border:1px solid var(--line);border-left:3px solid var(--accent);border-radius:8px;padding:.65rem .2rem; }
        .futures-quote-strip div { display:grid;gap:.15rem;padding:0 .9rem;border-right:1px solid var(--line); }
        .futures-quote-strip div:last-child { border-right:0; }
        .futures-quote-strip span,.futures-quote-strip small { color:var(--muted);font-size:.78rem; }
        .futures-quote-strip strong { color:var(--ink);font-size:1.3rem;font-variant-numeric:tabular-nums; }
        .quote-strip h2 { margin:0; padding:0; font-size:1.15rem; line-height:1.4; overflow-wrap:anywhere; }
        .quote-strip span,.quote-strip summary { color:var(--muted); font-size:.77rem; }
        .quote-strip span { display:block; }
        .quote-strip summary { cursor:pointer; }
        .quote-strip p { margin:.3rem 0 0; font-size:.82rem; }
        .quote-strip strong,.quote-strip b,.quote-strip time { font-variant-numeric:tabular-nums; white-space:nowrap; }
        .quote-strip strong { font-size:1.4rem; color:var(--ink); }
        .report-meta-strip { display:flex; flex-wrap:wrap; gap:.35rem 1rem; padding:.5rem .8rem;
            border-left:2px solid #a4cde1; color:var(--ink); font-size:.82rem; font-variant-numeric:tabular-nums; }
        .report-meta-strip b { color:var(--muted); font-weight:500; margin-right:.25em; }
        .st-key-research_page [role="radiogroup"], [class*="st-key-wb_view_"] [role="radiogroup"],
        .st-key-wb_spot_view [role="radiogroup"] { display: flex; flex-wrap: wrap; gap: .22rem;
            align-items: stretch; padding: .3rem; background: white; border-radius: 9px; border: 1px solid var(--line); }
        :is(.st-key-research_page,[class*="st-key-wb_view_"],.st-key-wb_spot_view) [role="radiogroup"] label {
            position: relative; margin: 0; padding: .4rem .78rem; border-radius: 6px; cursor: pointer; }
        :is(.st-key-research_page,[class*="st-key-wb_view_"],.st-key-wb_spot_view) [role="radiogroup"] label > div:first-child {
            position: absolute; width: 1px; height: 1px; overflow: hidden; opacity: 0; }
        :is(.st-key-research_page,[class*="st-key-wb_view_"],.st-key-wb_spot_view) [role="radiogroup"] label p {
            margin: 0; font-weight: 550; font-size: .9rem; color: #405e72; }
        :is(.st-key-research_page,[class*="st-key-wb_view_"],.st-key-wb_spot_view) label:hover { background: #edf5fa; }
        :is(.st-key-research_page,[class*="st-key-wb_view_"],.st-key-wb_spot_view) label:has(input:checked) {
            background: #174661; }
        :is(.st-key-research_page,[class*="st-key-wb_view_"],.st-key-wb_spot_view) label:has(input:checked) p { color: white; }
        [role="radiogroup"] label:has(input:focus-visible) { outline: 2px solid #1482bc; outline-offset: 1px; }
        [data-testid="stMetric"], .hero-card, .research-snapshot, .formula-box {
            background: var(--panel); border: 1px solid var(--line); border-radius: 10px; padding: .85rem 1.1rem; }
        [data-testid="stMetric"] { border-top: 3px solid #9fcbe3; }
        [data-testid="stMetricLabel"] p, .section-note, .research-snapshot-note, .hero-meta-label { color: var(--muted); }
        [data-testid="stMetricValue"] { color: var(--ink); font-size: clamp(1.15rem,2vw,1.8rem);
            font-variant-numeric: tabular-nums; font-weight: 650; }
        h2, h3 { color: var(--ink); letter-spacing: -.015em; }
        .stPlotlyChart { background: white; border: 1px solid var(--line); border-radius: 10px;
            box-shadow: 0 3px 12px rgba(18,49,70,.045); }
        .stDataFrame, [data-testid="stExpander"] { border: 1px solid var(--line); border-radius: 9px; background: white; }
        [data-testid="stExpander"] details { border: 0; }
        [data-baseweb="select"] > div, [data-baseweb="input"] { background: white; border-color: #ccdce6; }
        [data-baseweb="tag"] { background: #d8ecf8; color: #14445f; }
        [data-baseweb="tag"] span, [data-baseweb="tag"] svg { color: #14445f; }
        .stButton button, .stDownloadButton button { border-radius: 7px; font-weight: 550; }
        .stTabs [data-baseweb="tab-list"] { gap: .8rem; border-bottom: 1px solid var(--line); }
        .section-title, .research-snapshot-title { font-size: 1.1rem; font-weight: 650; color: var(--ink); }
        .section-chip, .hero-kicker { font-size: .78rem; font-weight: 650; color: var(--accent); }
        .section-divider { border-top: 1px solid var(--line); margin: .6rem 0; }
        .hero-grid { display: grid; grid-template-columns: 1fr 1.1fr; gap: 1rem; }
        .hero-title { font-size: 1.55rem; font-weight: 650; }
        .hero-meta { display: grid; grid-template-columns: repeat(2,minmax(0,1fr)); gap: .6rem; }
        .hero-meta-label, .report-meta-strip { font-size: .82rem; }
        .hero-meta-value { overflow-wrap: anywhere; font-variant-numeric: tabular-nums; }
        .report-meta-strip, .signal-row { display: flex; gap: .55rem; flex-wrap: wrap; }
        .report-meta-strip span, .signal-pill { border-radius: 6px; padding: .25rem .55rem;
            background: var(--tint); color: #215c7d; }
        .signal-pill.hot { color: #884c2e; background: #faeade; }
        .signal-pill.cool { color: #276653; background: #ddeee7; }
        @media (max-width: 720px) {
            .quote-strip { grid-template-columns:repeat(3,minmax(0,1fr)); gap:.4rem; padding:.65rem; }
            .quote-strip .quote-name { grid-column:1/-1; }
            .quote-strip strong { font-size:1.15rem; }
            .quote-strip time { font-size:.78rem; }
            .st-key-research_page [role="radiogroup"] { display:grid; grid-template-columns:repeat(4,1fr); gap:.12rem; }
            .st-key-research_page [role="radiogroup"] label { justify-content:center; }
            .st-key-research_page [role="radiogroup"] label p { font-size:.76rem; white-space:nowrap; }
            .block-container { padding-inline: .7rem; }
            .desk-header { padding: .8rem 1rem; gap: .5rem; }
            .hero-grid { grid-template-columns: 1fr; }
            .st-key-research_page [role="radiogroup"] label { padding: .32rem .5rem; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _save_uploaded_excel(uploaded_file) -> str:
    suffix = Path(uploaded_file.name).suffix or ".xlsx"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.getbuffer())
        return tmp.name


@st.cache_data(show_spinner=False)
def load_all_data(workbook_path: str, workbook_mtime_ns: int):
    """Load quotes and the current preset catalogue for this workbook revision."""
    bundle = load_dashboard_data(workbook_path, APP_CONFIG, BASE_DIR)
    return (
        bundle.sources, bundle.portfolios, bundle.strategy_df, bundle.downstream_meta,
        bundle.basis_meta, bundle.basis_formula_df,
    )


def _format_metric(value: float | str, style: str = "number") -> str:
    if isinstance(value, str):
        return value
    if pd.isna(value):
        return "N/A"
    if style == "percentile":
        return f"{value:.2f}%"
    if style == "ratio_pct":
        return f"{value * 100:.2f}%"
    return f"{value:.2f}"


def _render_section_intro(chip: str, title: str, note: str = "") -> None:
    note_html = f"<div class='section-note'>{note}</div>" if note else ""
    st.html(
        f"""
        <div class="section-chip">{chip}</div>
        <div class="section-title">{title}</div>
        {note_html}
        <div class="section-divider"></div>
        """,
    )


def _series_summary(series: pd.Series) -> dict[str, str]:
    clean = series.dropna()
    if clean.empty:
        return {
            "current": "N/A",
            "daily_change": "N/A",
            "range": "N/A",
            "samples": "0",
        }

    current = clean.iloc[-1]
    previous = clean.iloc[-2] if len(clean) > 1 else np.nan
    daily_change = current - previous if pd.notna(previous) else np.nan
    start, end = clean.index.min(), clean.index.max()
    return {
        "current": _format_metric(current),
        "daily_change": _format_metric(daily_change),
        "range": f"{start.date().isoformat()} - {end.date().isoformat()}",
        "samples": f"{len(clean):,}",
    }


def _clean_datetime_series(series: pd.Series) -> pd.Series:
    clean = series.dropna().copy()
    if clean.empty:
        return clean
    if not isinstance(clean.index, pd.DatetimeIndex):
        clean.index = pd.to_datetime(clean.index, errors="coerce")
        clean = clean[clean.index.notna()]
    return clean.sort_index()


def _observed_change(clean: pd.Series, periods: int) -> float:
    if len(clean) <= periods:
        return float("nan")
    return float(clean.iloc[-1] - clean.iloc[-periods - 1])


def _safe_zscore(clean: pd.Series, window: int) -> float:
    if clean.empty:
        return float("nan")
    return zscore_of_value(clean, float(clean.iloc[-1]), min(window, len(clean)))


def _build_research_snapshot(series: pd.Series) -> dict[str, float | str]:
    clean = _clean_datetime_series(series)
    if clean.empty:
        return {}

    seasonal_percentile = float("nan")
    seasonal_deviation = float("nan")
    try:
        seasonal_source = clean
        if APP_CONFIG.get("analysis", {}).get("remove_feb29", True):
            seasonal_source = remove_feb29(seasonal_source.to_frame("value"))["value"]
        seasonal_metrics = seasonal_stats(seasonal_source, APP_CONFIG.get("analysis", {}).get("seasonal_years", 5))
        seasonal_percentile = float(seasonal_metrics.get("seasonal_percentile", np.nan))
        seasonal_deviation = float(seasonal_metrics.get("seasonal_deviation", np.nan))
    except Exception:
        logger.debug("Failed to compute seasonal snapshot", exc_info=True)

    return {
        "current": float(clean.iloc[-1]),
        "latest_date": clean.index[-1].date().isoformat(),
        "change_5d": _observed_change(clean, 5),
        "change_20d": _observed_change(clean, 20),
        "pct_all": percentile_of_value(clean, float(clean.iloc[-1])),
        "pct_250d": percentile_of_value(clean, float(clean.iloc[-1]), min(250, len(clean))),
        "z_60d": _safe_zscore(clean, 60),
        "seasonal_percentile": seasonal_percentile,
        "seasonal_deviation": seasonal_deviation,
    }


def _snapshot_signal_tags(snapshot: dict[str, float | str]) -> list[tuple[str, str]]:
    tags: list[tuple[str, str]] = []
    pct_250d = snapshot.get("pct_250d", np.nan)
    z_60d = snapshot.get("z_60d", np.nan)
    change_20d = snapshot.get("change_20d", np.nan)
    seasonal_percentile = snapshot.get("seasonal_percentile", np.nan)

    if pd.notna(pct_250d):
        if float(pct_250d) >= 80:
            tags.append(("近一年高位", "hot"))
        elif float(pct_250d) <= 20:
            tags.append(("近一年低位", "cool"))
        else:
            tags.append(("近一年中枢区间", ""))

    if pd.notna(z_60d):
        if float(z_60d) >= 1:
            tags.append(("60D 偏强", "hot"))
        elif float(z_60d) <= -1:
            tags.append(("60D 偏弱", "cool"))
        else:
            tags.append(("60D 正常波动", ""))

    if pd.notna(change_20d):
        tags.append(("20D 上行" if float(change_20d) > 0 else "20D 下行" if float(change_20d) < 0 else "20D 横盘", ""))

    if pd.notna(seasonal_percentile):
        if float(seasonal_percentile) >= 80:
            tags.append(("季节性偏高", "hot"))
        elif float(seasonal_percentile) <= 20:
            tags.append(("季节性偏低", "cool"))
        else:
            tags.append(("季节性中位", ""))

    return tags[:5]


def _render_research_snapshot(series: pd.Series, title: str) -> None:
    snapshot = _build_research_snapshot(series)
    if not snapshot:
        return

    st.markdown(
        f"""
        <div class="research-snapshot">
            <div class="research-snapshot-title">{escape(title)} 研究摘要</div>
            <div class="research-snapshot-note">
                先把当前值、近端动量、历史分位和季节位置放在同一屏，方便快速判断“现在贵不贵、强不强、是否偏离季节节奏”。
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    tags = _snapshot_signal_tags(snapshot)
    if tags:
        pills = "".join(f"<span class='signal-pill {style}'>{escape(label)}</span>" for label, style in tags)
        st.markdown(f"<div class='signal-row'>{pills}</div>", unsafe_allow_html=True)

    cols = st.columns(5)
    cols[0].metric("最新值", _format_metric(snapshot["current"]), help=f"最新日期：{snapshot['latest_date']}")
    cols[1].metric("5D变动", _format_metric(snapshot["change_5d"]))
    cols[2].metric("20D变动", _format_metric(snapshot["change_20d"]))
    cols[3].metric("250D分位", _format_metric(snapshot["pct_250d"], style="percentile"))
    cols[4].metric("60D ZScore", _format_metric(snapshot["z_60d"]))

    seasonal_cols = st.columns(2)
    seasonal_cols[0].metric("季节性分位", _format_metric(snapshot["seasonal_percentile"], style="percentile"))
    seasonal_cols[1].metric("季节性偏离", _format_metric(snapshot["seasonal_deviation"]))


def _render_workspace_shell(workbook_path: str) -> None:
    st.markdown(
        '<header class="desk-header"><div class="desk-brand">'
        '<span class="desk-mark" aria-hidden="true"><i></i><i></i><i></i></span>'
        '<h1>丙烯产业链研究工作台</h1></div>'
        f'<span class="desk-source">数据源　<b>{escape(Path(workbook_path).name)}</b></span></header>',
        unsafe_allow_html=True,
    )



def _series_groups(source_key: str, columns: list[str], downstream_meta: pd.DataFrame | None = None) -> dict[str, list[str]]:
    if source_key == "downstream" and downstream_meta is not None and not downstream_meta.empty:
        grouped: dict[str, list[str]] = {}
        meta = downstream_meta[downstream_meta["metric"].isin(columns)]
        for _, row in meta.iterrows():
            category = str(row["category"])
            if category == "原始映射":
                continue
            grouped.setdefault(category, []).append(str(row["metric"]))
        return {group: sorted(items) for group, items in grouped.items()}

    if source_key == "spot":
        rules = {
            "PO链": ["环氧丙烷", "液氯", "双氧水", "聚醚"],
            "丙烯下游": ["丙烯酸", "丙烯腈", "正丁醇", "辛醇", "合成氨", "苯酚", "丙酮", "纯苯", "丙烯"],
            "甲醇链": ["甲醇"],
            "乙烯与汇率": ["乙烯", "汇率"],
            "PP拉丝": ["PP：拉丝"],
        }
        grouped: dict[str, list[str]] = {name: [] for name in rules}
        grouped["PP粉料 · 山东"] = []
        grouped["PP粉料 · 华东"] = []
        grouped["其他"] = []
        for column in columns:
            if "PP粉" in column:
                region_group = "PP粉料 · 华东" if "华东" in column else "PP粉料 · 山东"
                grouped[region_group].append(column)
                continue
            placed = False
            for group, keywords in rules.items():
                if any(keyword in column for keyword in keywords):
                    grouped[group].append(column)
                    placed = True
                    break
            if not placed:
                grouped["其他"].append(column)
        return {group: sorted(items) for group, items in grouped.items() if items}

    if source_key == "basis":
        rules = {
            "PP基差": ["PP_basis_"],
            "丙烯基差": ["PL_basis_"],
            "MA基差": ["MA_basis_"],
        }
        grouped: dict[str, list[str]] = {name: [] for name in rules}
        grouped["其他"] = []
        for column in columns:
            placed = False
            for group, keywords in rules.items():
                if any(keyword in column for keyword in keywords):
                    grouped[group].append(column)
                    placed = True
                    break
            if not placed:
                grouped["其他"].append(column)
        return {group: sorted(items) for group, items in grouped.items() if items}

    if source_key == "manual":
        rules = [
            ("丙烷现货与区域", ["AFEI", "MB Spot"]),
            ("丙烷运费/套利成本", ["USGC terminal", "Ras Tanura-Chiba", "Houston-Chiba"]),
            ("石脑油现货与贴水", ["Naphtha MOPJ strip", "Naphtha C+F Japan"]),
            ("丙烷纸货曲线", ["FEI", "CP", "MB"]),
            ("石脑油纸货曲线", ["NAP", "MOPJ"]),
            ("外盘丙烯", ["ICIS"]),
        ]
        grouped: dict[str, list[str]] = {name: [] for name, _ in rules}
        grouped["其他"] = []
        for column in columns:
            placed = False
            for group, keywords in rules:
                if any(keyword in column for keyword in keywords):
                    grouped[group].append(column)
                    placed = True
                    break
            if not placed:
                grouped["其他"].append(column)
        return {group: sorted(items) for group, items in grouped.items() if items}

    grouped: dict[str, list[str]] = {}
    for col in columns:
        match = re.match(r"([A-Za-z]+)", col)
        prefix = match.group(1) if match else "Other"
        grouped.setdefault(prefix, []).append(col)
    return {group: sorted(items) for group, items in sorted(grouped.items())}


def _source_selectbox(label: str, key: str, allowed_sources: list[str]) -> str:
    return st.sidebar.selectbox(label, allowed_sources, format_func=lambda x: SOURCE_LABELS[x], key=key)


def _basis_metric_display_label(column: str) -> str:
    fixed_labels = {
        "PP_basis_north_china": "PP基差 · 华北",
        "PP_basis_east_china": "PP基差 · 华东",
        "PL_basis_shandong": "丙烯基差 · 山东现货-PL连续/活跃",
        "PL_basis_nea": "丙烯基差 · NEA现货-PL连续/活跃",
        "PL_basis_sea": "丙烯基差 · SEA现货-PL连续/活跃",
        "MA_basis_taicang": "MA基差 · 太仓进口-活跃合约",
    }
    if column in fixed_labels:
        return fixed_labels[column]

    match = re.match(r"^PL_basis_(shandong|nea|sea)_(0[1-9]|1[0-2])$", str(column))
    if not match:
        return column
    benchmark, month = match.groups()
    benchmark_label = {"shandong": "山东", "nea": "NEA", "sea": "SEA"}[benchmark]
    rolling_months = [f"{((pd.Timestamp.today().month - 1 + offset) % 12) + 1:02d}" for offset in range(3)]
    if month in rolling_months:
        offset = rolling_months.index(month)
        position = "M" if offset == 0 else f"M+{offset}"
        return f"丙烯基差 · {benchmark_label}现货-PL{month}（{position}）"
    return f"丙烯基差 · {benchmark_label}现货-PL{month}"


def _grouped_series_select(source_key: str, frame: pd.DataFrame, key_prefix: str, downstream_meta: pd.DataFrame | None = None) -> str:
    groups = _series_groups(source_key, frame.columns.tolist(), downstream_meta)
    group = st.sidebar.selectbox("选择类别", list(groups.keys()), key=f"{key_prefix}_group")
    format_func = _basis_metric_display_label if source_key == "basis" else str
    return st.sidebar.selectbox("选择指标", groups[group], format_func=format_func, key=f"{key_prefix}_item")


def _grouped_strategy_selectbox(strategy_df: pd.DataFrame, key_prefix: str) -> str:
    grouped: dict[str, list[str]] = {}
    for _, row in strategy_df.iterrows():
        category = str(row.get("Category", "Other") or "Other")
        grouped.setdefault(category, []).append(str(row["StrategyName"]))
    display_labels = {name: _strategy_category_label(name) for name in grouped}
    category = st.sidebar.selectbox("预设组合分类", sorted(grouped), format_func=display_labels.__getitem__,
                                    key=f"{key_prefix}_category")
    if category == POLYMER_MOPJ_CATEGORY:
        return st.sidebar.selectbox(
            "交割月份", sorted(grouped[category]),
            format_func=lambda name: f"{name[-2:]} 月", key="polymer_month",
        )
    return st.sidebar.selectbox("预设组合", sorted(grouped[category]), key=f"{key_prefix}_name")


def _series_valid_range(series: pd.Series) -> tuple[pd.Timestamp | None, pd.Timestamp | None]:
    clean = series.dropna()
    if clean.empty:
        return None, None
    return clean.index.min(), clean.index.max()


def _build_coverage_table(frame: pd.DataFrame, required_cols: list[str]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for col in required_cols:
        start, end = _series_valid_range(frame[col])
        rows.append(
            {
                "序列": col,
                "开始": start.date().isoformat() if start is not None else "N/A",
                "结束": end.date().isoformat() if end is not None else "N/A",
                "有效样本": int(frame[col].notna().sum()),
            }
        )
    overlap = frame.dropna(subset=required_cols)
    start, end = _series_valid_range(overlap[required_cols[0]]) if not overlap.empty else (None, None)
    rows.append(
        {
            "序列": "共同有效区间",
            "开始": start.date().isoformat() if start is not None else "N/A",
            "结束": end.date().isoformat() if end is not None else "N/A",
            "有效样本": int(len(overlap)),
        }
    )
    return pd.DataFrame(rows)


def _apply_date_filter(frame: pd.DataFrame, required_cols: list[str], key_prefix: str) -> tuple[pd.DataFrame, str]:
    clean_index = frame.dropna(how="all").index
    if clean_index.empty:
        return frame.iloc[0:0], "空区间"

    mode = st.sidebar.selectbox("分析区间", ["全区间", "共同有效区间", "自定义区间"], key=f"{key_prefix}_range_mode")
    if mode == "共同有效区间":
        return frame.dropna(subset=required_cols), mode
    if mode == "自定义区间":
        start_default = clean_index.min().date()
        end_default = clean_index.max().date()
        dates = st.sidebar.date_input(
            "选择日期区间",
            value=(start_default, end_default),
            min_value=start_default,
            max_value=end_default,
            key=f"{key_prefix}_date_input",
        )
        if len(dates) != 2:
            return frame.iloc[0:0], mode
        start_date, end_date = dates
        filtered = frame.loc[(frame.index >= pd.Timestamp(start_date)) & (frame.index <= pd.Timestamp(end_date))]
        return filtered, mode
    return frame, mode


def _sidebar_excel_path() -> str:
    default_path = default_workbook_path(APP_CONFIG, BASE_DIR)
    st.sidebar.markdown("### Excel 数据源")
    source_mode = st.sidebar.radio("选择方式", ["本地路径", "拖拽/上传Excel"], key="excel_source_mode")
    if source_mode == "本地路径":
        current = st.session_state.get("excel_path", default_path)
        excel_path = st.sidebar.text_input("Excel 路径", value=current)
        st.session_state["excel_path"] = excel_path.strip() or default_path
        return st.session_state["excel_path"]

    uploaded_file = st.sidebar.file_uploader("拖拽或选择Excel文件", type=["xlsx", "xlsm", "xls"], key="excel_uploader")
    if uploaded_file is None:
        return default_path

    upload_key = f"{uploaded_file.name}_{uploaded_file.size}"
    if st.session_state.get("uploaded_excel_key") != upload_key:
        st.session_state["uploaded_excel_key"] = upload_key
        st.session_state["uploaded_excel_path"] = _save_uploaded_excel(uploaded_file)
        load_all_data.clear()
    return st.session_state["uploaded_excel_path"]


def _build_term_expression(coefficient: float, column: str, multiplier_label: str | None = None) -> str:
    coefficient_text = "" if abs(coefficient - 1.0) < 1e-12 else f"{coefficient:g} × "
    base = f"{coefficient_text}{column}"
    if multiplier_label:
        base = f"{base} × {multiplier_label}"
    return base


def _collect_term_configs(sources: dict[str, pd.DataFrame], downstream_meta: pd.DataFrame) -> list[dict[str, object]]:
    mode = st.sidebar.selectbox("组合方式", ["价差组合", "价格比组合"], key="combo_mode")
    term_count = st.sidebar.selectbox("项数", [2, 3], key="combo_term_count")
    terms: list[dict[str, object]] = []

    for idx in range(term_count):
        st.sidebar.markdown(f"#### 第 {idx + 1} 项")
        source_key = _source_selectbox(f"第 {idx + 1} 项来源", f"combo_source_{idx}", list(SOURCE_LABELS))
        column = _grouped_series_select(source_key, sources[source_key], f"combo_{idx}", downstream_meta)
        coefficient = st.sidebar.number_input(
            f"第 {idx + 1} 项系数",
            value=(1.0 if idx == 0 else (-1.0 if mode == "价差组合" else 1.0)),
            step=0.1,
            format="%.2f",
            key=f"combo_coef_{idx}",
        )

        multiplier_source = None
        multiplier_col = None
        if st.sidebar.checkbox(f"第 {idx + 1} 项乘以其他列", key=f"combo_mult_flag_{idx}"):
            multiplier_source = _source_selectbox(f"第 {idx + 1} 项乘数字段来源", f"combo_mult_source_{idx}", list(SOURCE_LABELS))
            multiplier_col = _grouped_series_select(multiplier_source, sources[multiplier_source], f"combo_mult_{idx}", downstream_meta)

        side = "numerator"
        if mode == "价格比组合":
            side = st.sidebar.selectbox(
                f"第 {idx + 1} 项归属",
                ["numerator", "denominator"],
                format_func=lambda x: "分子" if x == "numerator" else "分母",
                index=0 if idx == 0 else 1,
                key=f"combo_side_{idx}",
            )

        terms.append(
            {
                "mode": mode,
                "source": source_key,
                "column": column,
                "coefficient": float(coefficient),
                "multiplier_source": multiplier_source,
                "multiplier_col": multiplier_col,
                "side": side,
            }
        )
    return terms


def _build_combo_frame(sources: dict[str, pd.DataFrame], terms: list[dict[str, object]]) -> tuple[pd.DataFrame, str, str, list[str]]:
    union_index = pd.DatetimeIndex([])
    for frame in sources.values():
        union_index = union_index.union(frame.index)
    frame = pd.DataFrame(index=union_index.sort_values())
    required_cols: list[str] = []
    numerator_parts: list[pd.Series] = []
    denominator_parts: list[pd.Series] = []
    spread_parts: list[pd.Series] = []
    expr_parts: list[str] = []
    name_tokens: list[str] = []
    mode = str(terms[0]["mode"])

    for idx, term in enumerate(terms, start=1):
        source_key = str(term["source"])
        column = str(term["column"])
        coefficient = float(term["coefficient"])
        base_name = f"term_{idx}_{column}"
        frame = frame.join(sources[source_key][column].rename(base_name), how="left")
        value = frame[base_name]
        required_cols.append(base_name)

        multiplier_label = None
        if term["multiplier_col"]:
            multiplier_source = str(term["multiplier_source"])
            multiplier_col = str(term["multiplier_col"])
            multiplier_name = f"term_{idx}_{multiplier_col}"
            if multiplier_name not in frame.columns:
                frame = frame.join(sources[multiplier_source][multiplier_col].rename(multiplier_name), how="left")
            value = value * frame[multiplier_name]
            required_cols.append(multiplier_name)
            multiplier_label = multiplier_col

        calc_name = f"calc_{idx}"
        frame[calc_name] = coefficient * value
        required_cols.append(calc_name)
        expr_parts.append(_build_term_expression(coefficient, column, multiplier_label))
        name_tokens.append(column)

        if mode == "价格比组合":
            if term["side"] == "numerator":
                numerator_parts.append(frame[calc_name])
            else:
                denominator_parts.append(frame[calc_name])
        else:
            spread_parts.append(frame[calc_name])

    if mode == "价格比组合":
        numerator = sum(numerator_parts[1:], numerator_parts[0]) if len(numerator_parts) > 1 else numerator_parts[0]
        denominator = sum(denominator_parts[1:], denominator_parts[0]) if len(denominator_parts) > 1 else denominator_parts[0]
        frame["target"] = numerator / denominator.replace(0, pd.NA)
        num_expr = [
            _build_term_expression(float(t["coefficient"]), str(t["column"]), str(t["multiplier_col"]) if t["multiplier_col"] else None)
            for t in terms
            if t["side"] == "numerator"
        ]
        den_expr = [
            _build_term_expression(float(t["coefficient"]), str(t["column"]), str(t["multiplier_col"]) if t["multiplier_col"] else None)
            for t in terms
            if t["side"] == "denominator"
        ]
        formula = f"({' + '.join(num_expr)}) / ({' + '.join(den_expr)})"
        target_name = "_".join(name_tokens) + "_ratio"
    else:
        frame["target"] = sum(spread_parts[1:], spread_parts[0]) if len(spread_parts) > 1 else spread_parts[0]
        formula = " + ".join(expr_parts).replace("+ -", "- ")
        target_name = "_".join(name_tokens) + "_spread"

    return frame, target_name, formula, required_cols


def _risk_controls(series: pd.Series) -> dict[str, float]:
    st.sidebar.markdown("### 风控参数")
    max_window = max(20, min(len(series.dropna()), 2000))
    percentile_window = int(st.sidebar.number_input("百分位窗口", min_value=20, max_value=max_window, value=min(250, max_window), step=10))
    zscore_window = int(st.sidebar.number_input("ZScore窗口", min_value=20, max_value=max_window, value=min(60, max_window), step=10))
    var_lookback = int(st.sidebar.number_input("VaR回看窗口", min_value=20, max_value=max_window, value=min(250, max_window), step=10))
    var_horizon = int(st.sidebar.number_input("VaR期限(日)", min_value=1, max_value=20, value=5, step=1))
    var_confidence = float(st.sidebar.slider("VaR置信度", min_value=0.80, max_value=0.995, value=0.95, step=0.005))
    default_value = float(series.dropna().iloc[-1]) if not series.dropna().empty else 0.0
    custom_value = float(st.sidebar.number_input("输入值", value=default_value))
    return {
        "percentile_window": percentile_window,
        "zscore_window": zscore_window,
        "var_lookback": var_lookback,
        "var_horizon": var_horizon,
        "var_confidence": var_confidence,
        "custom_value": custom_value,
    }


def _render_metric_table(title: str, data: dict[str, float], style: str = "number") -> None:
    frame = pd.DataFrame({"指标": list(data.keys()), "数值": [_format_metric(v, style) for v in data.values()]})
    st.subheader(title)
    st.dataframe(frame, use_container_width=True, hide_index=True)


def _apply_plot_style(fig, title: str, showlegend: bool = True) -> None:
    fig.update_layout(
        margin=dict(l=18, r=18, t=56, b=18),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.18)",
        title=title,
        title_font=dict(size=19, color="#243446"),
        font=dict(color="#4f6275"),
        showlegend=showlegend,
        legend_title_text="",
        xaxis=dict(showgrid=False, zeroline=False),
        yaxis=dict(gridcolor="rgba(88, 103, 122, 0.10)", zeroline=False),
    )


def _render_formula_box(formula: str, note: str = "") -> None:
    note_html = f"<div style='margin-top:0.55rem;color:var(--muted)'>{note}</div>" if note else ""
    st.markdown(
        f"<div class='formula-box'><strong>计算逻辑</strong><br>{formula}{note_html}</div>",
        unsafe_allow_html=True,
    )


def _render_market_header(title: str, source_key: str, workbook_path: str, formula: str, note: str, series: pd.Series) -> None:
    start, end = _series_valid_range(series)
    color = SOURCE_COLORS[source_key]
    summary = _series_summary(series)
    workbook = Path(workbook_path)
    st.html(
        f"""
        <div class="hero-card" style="border-top: 3px solid {color};">
            <div class="hero-grid">
                <div>
                    <div class="hero-kicker">{SOURCE_LABELS[source_key]}</div>
                    <div class="hero-title">{escape(title)}</div>

                </div>
                <div class="hero-meta">
                    <div class="hero-meta-block">
                        <div class="hero-meta-label">当前值</div>
                        <div class="hero-meta-value">{summary["current"]}</div>
                    </div>
                    <div class="hero-meta-block">
                        <div class="hero-meta-label">日变动</div>
                        <div class="hero-meta-value">{summary["daily_change"]}</div>
                    </div>
                    <div class="hero-meta-block">
                        <div class="hero-meta-label">样本区间</div>
                        <div class="hero-meta-value">{start.date().isoformat() if start else 'N/A'} 至 {end.date().isoformat() if end else 'N/A'}</div>
                    </div>
                    <div class="hero-meta-block">
                        <div class="hero-meta-label">工作簿</div>
                        <div class="hero-meta-value">{escape(workbook.name or workbook_path)}</div>
                    </div>
                </div>
            </div>
        </div>
        """,
    )
    _render_formula_box(formula, note)


def _render_risk_section(series: pd.Series, controls: dict[str, float], unit: str, basis: str | None = None) -> None:
    st.subheader("风险与定位")
    risk_cfg = {
        "percentile_windows": sorted(set(METRIC_CONFIG.get("risk", {}).get("percentile_windows", []) + [int(controls["percentile_window"])])),
        "zscore_windows": sorted(set(METRIC_CONFIG.get("risk", {}).get("zscore_windows", []) + [int(controls["zscore_window"])])),
        "volatility_windows": METRIC_CONFIG.get("risk", {}).get("volatility_windows", [20, 60, 120]),
        "mdd_windows": METRIC_CONFIG.get("risk", {}).get("mdd_windows", [60, 120, 250]),
        "var_horizons": sorted(set(METRIC_CONFIG.get("risk", {}).get("var_horizons", []) + [int(controls["var_horizon"])])),
        "var_confidence_levels": sorted(set(METRIC_CONFIG.get("risk", {}).get("var_confidence_levels", []) + [float(controls["var_confidence"])])),
    }
    report = build_risk_report(series, {**risk_cfg, "return_basis": basis})
    custom_percentile_all = percentile_of_value(series, controls["custom_value"])
    custom_percentile_window = percentile_of_value(series, controls["custom_value"], int(controls["percentile_window"]))
    custom_zscore = zscore_of_value(series, controls["custom_value"], int(controls["zscore_window"]))
    custom_var, custom_es, return_basis = var_es_over_window(
        series,
        int(controls["var_lookback"]),
        int(controls["var_horizon"]),
        float(controls["var_confidence"]),
        basis=basis,
    )
    relative = return_basis == "pct_change"
    risk_style = "ratio_pct" if relative else "number"
    risk_unit = "%" if relative else unit

    top = st.columns(4)
    top[0].metric("当前值", _format_metric(report["current_value"]))
    top[1].metric("全历史百分位", _format_metric(report["full_history_percentile"], style="percentile"))
    top[2].metric(f"最近{int(controls['percentile_window'])}日百分位", _format_metric(report["window_percentiles"][int(controls["percentile_window"])], style="percentile"))
    drawdown_label = "最大回撤" if relative else "最大峰谷跌幅"
    top[3].metric(f"全历史{drawdown_label} · {risk_unit}", _format_metric(report["max_drawdown"]["full"], style=risk_style))

    middle = st.columns(5)
    middle[0].metric("输入值", _format_metric(controls["custom_value"]))
    middle[1].metric("输入值全历史百分位", _format_metric(custom_percentile_all, style="percentile"))
    middle[2].metric("输入值窗口百分位", _format_metric(custom_percentile_window, style="percentile"))
    middle[3].metric("输入值ZScore", _format_metric(custom_zscore))
    middle[4].metric("变动口径", "百分比收益" if relative else "绝对变动")

    lower = st.columns(2)
    lower[0].metric(f"VaR ({int(controls['var_horizon'])}D, {controls['var_confidence']:.1%}) · {risk_unit}", _format_metric(custom_var, risk_style))
    lower[1].metric(f"ES ({int(controls['var_horizon'])}D, {controls['var_confidence']:.1%}) · {risk_unit}", _format_metric(custom_es, risk_style))

    col1, col2 = st.columns(2)
    with col1:
        _render_metric_table("滚动百分位", {f"{k}日": v for k, v in report["window_percentiles"].items()}, style="percentile")
        _render_metric_table("滚动ZScore", {f"{k}日": v for k, v in report["zscores"].items()})
    with col2:
        _render_metric_table(f"历史 VaR（{risk_unit}）", report["var"], risk_style)
        _render_metric_table(f"历史 ES（{risk_unit}）", report["es"], risk_style)

    bottom_left, bottom_right = st.columns(2)
    with bottom_left:
        _render_metric_table(f"年化波动（{risk_unit}）", {f"{k}日": v for k, v in report["volatility"].items()}, risk_style)
    with bottom_right:
        mdd = {("全历史" if k == "full" else f"{k}日"): v for k, v in report["max_drawdown"].items()}
        _render_metric_table(f"{drawdown_label}（{risk_unit}）", mdd, style=risk_style)


def _render_time_series_chart(series: pd.Series, title: str, color: str, key: str | None = None, unit: str = "") -> None:
    key = key or f"plotly_chart_{next(_PLOTLY_KEY_COUNTER)}"
    frame = series.dropna().rename("value").to_frame()
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=frame.index,
            y=frame["value"],
            mode="lines",
            line=dict(color=color, width=3),
            name="",
            showlegend=False,
        )
    )
    _apply_plot_style(fig, title, showlegend=False)
    if not frame.empty:
        fig.update_layout(height=380)
        end = CurveEnd(frame.index[-1], frame.index[-1], frame["value"].iloc[-1], color)
        label_curve_ends(fig, [end], frame["value"].min(), frame["value"].max())
    if unit:
        fig.update_yaxes(title_text=unit)
    st.plotly_chart(fig, use_container_width=True, key=key)


def _render_distribution_chart(series: pd.Series, title: str, color: str, key: str | None = None, unit: str = "") -> None:
    key = key or f"plotly_chart_{next(_PLOTLY_KEY_COUNTER)}"
    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=series.dropna(),
            nbinsx=45,
            marker=dict(color=color, line=dict(width=0)),
            name="",
            showlegend=False,
        )
    )
    _apply_plot_style(fig, title, showlegend=False)
    if unit:
        fig.update_xaxes(title_text=unit)
    st.plotly_chart(fig, use_container_width=True, key=key)


def _comparison_candidates(frame: pd.DataFrame, current_title: str) -> list[str]:
    if frame is None or frame.empty:
        return []
    candidates: list[str] = []
    for column in frame.columns:
        if str(column) == str(current_title):
            continue
        raw = frame[column]
        if isinstance(raw, pd.DataFrame):
            continue
        sample = pd.to_numeric(raw, errors="coerce").dropna()
        if len(sample) >= 20:
            candidates.append(str(column))
    return candidates


def _render_dual_axis_comparison(
    series: pd.Series,
    title: str,
    merged_for_formula: pd.DataFrame,
    color: str,
) -> None:
    candidates = _comparison_candidates(merged_for_formula, title)
    if not candidates:
        return

    with st.expander("双轴对照模式", expanded=False):
        st.caption("选择一个参考序列，与当前序列临时叠加。适合看价差和原料、基差和期货、利润和相关现货之间的同步或背离。")
        selected = st.selectbox("参考序列", ["不启用"] + candidates, key=f"dual_axis_ref_{title}")
        if selected == "不启用":
            return

        mode = st.radio(
            "展示方式",
            ["双轴原值", "起点=100指数化"],
            horizontal=True,
            key=f"dual_axis_mode_{title}",
        )
        left = _clean_datetime_series(series).rename(title)
        selected_series = merged_for_formula[selected]
        if isinstance(selected_series, pd.DataFrame):
            st.info("该参考序列存在重名列，暂时无法用于双轴对照。")
            return
        right = _clean_datetime_series(pd.to_numeric(selected_series, errors="coerce").rename(selected))
        aligned = pd.concat([left, right], axis=1).dropna()
        if len(aligned) < 2:
            st.info("当前序列和参考序列的重叠样本不足，暂时无法对照。")
            return

        if mode == "起点=100指数化":
            indexed = aligned.divide(aligned.iloc[0]).multiply(100)
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=indexed.index, y=indexed[title], mode="lines", name=title, line=dict(color=color, width=3)))
            fig.add_trace(go.Scatter(x=indexed.index, y=indexed[selected], mode="lines", name=selected, line=dict(color="#b88968", width=2.5)))
            _apply_plot_style(fig, f"{title} vs {selected} 指数化对照")
            st.plotly_chart(fig, use_container_width=True, key=f"plotly_chart_{next(_PLOTLY_KEY_COUNTER)}")
            st.caption("图表说明：两条线都以重叠区间起点=100，重点看相对弹性和方向背离。")
            return

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=aligned.index,
                y=aligned[title],
                mode="lines",
                name=title,
                line=dict(color=color, width=3),
                yaxis="y",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=aligned.index,
                y=aligned[selected],
                mode="lines",
                name=selected,
                line=dict(color="#b88968", width=2.5),
                yaxis="y2",
            )
        )
        _apply_plot_style(fig, f"{title} vs {selected} 双轴对照")
        fig.update_layout(
            yaxis=dict(title=title, gridcolor="rgba(88, 103, 122, 0.10)", zeroline=False),
            yaxis2=dict(title=selected, overlaying="y", side="right", showgrid=False, zeroline=False),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig, use_container_width=True, key=f"plotly_chart_{next(_PLOTLY_KEY_COUNTER)}")
        st.caption("图表说明：左轴为当前序列，右轴为参考序列，重点看拐点领先滞后和方向是否同步。")


def _add_latest_seasonal_marker(fig: go.Figure, seasonal_source: pd.Series, matrix: pd.DataFrame, title: str) -> None:
    clean = _clean_datetime_series(seasonal_source)
    if clean.empty:
        return

    latest_date = clean.index[-1]
    latest_value = float(clean.iloc[-1])
    latest_year = str(latest_date.year)
    marker_x = pd.to_datetime(f"2001-{latest_date:%m-%d}", errors="coerce")
    if pd.isna(marker_x):
        return

    for trace in fig.data:
        if str(getattr(trace, "name", "")) == latest_year:
            trace.update(line=dict(width=4, color="#ff4b4b"))

    if latest_date.strftime("%m-%d") in set(matrix.index.astype(str)):
        fig.add_trace(
            go.Scatter(
                x=[marker_x],
                y=[latest_value],
                mode="markers+text",
                marker=dict(color="#ff4b4b", size=12, line=dict(color="#ffffff", width=2)),
                text=["最新"],
                textposition="top center",
                name=f"{title or '当前序列'} 最新点",
                showlegend=True,
            )
        )


def _lunar_info(year: int) -> int:
    index = year - 1900
    if index < 0 or index >= len(LUNAR_INFO):
        raise ValueError(f"Lunar year {year} is outside supported range")
    return LUNAR_INFO[index]


def _lunar_leap_month(year: int) -> int:
    return _lunar_info(year) & 0xF


def _lunar_leap_days(year: int) -> int:
    if _lunar_leap_month(year) == 0:
        return 0
    return 30 if (_lunar_info(year) & 0x10000) else 29


def _lunar_month_days(year: int, month: int) -> int:
    return 30 if (_lunar_info(year) & (0x10000 >> month)) else 29


def _lunar_year_days(year: int) -> int:
    return sum(_lunar_month_days(year, month) for month in range(1, 13)) + _lunar_leap_days(year)


def _solar_to_lunar(date: pd.Timestamp) -> tuple[int, int, int, bool, int]:
    date = pd.Timestamp(date).normalize()
    offset = int((date - LUNAR_BASE_DATE).days)
    if offset < 0:
        raise ValueError("Date is outside supported lunar range")

    lunar_year = 1900
    while lunar_year < 1900 + len(LUNAR_INFO):
        days = _lunar_year_days(lunar_year)
        if offset < days:
            break
        offset -= days
        lunar_year += 1
    else:
        raise ValueError("Date is outside supported lunar range")

    ordinal = 1
    leap_month = _lunar_leap_month(lunar_year)
    month = 1
    while month <= 12:
        days = _lunar_month_days(lunar_year, month)
        if offset < days:
            return lunar_year, month, offset + 1, False, ordinal + offset
        offset -= days
        ordinal += days

        if leap_month == month:
            days = _lunar_leap_days(lunar_year)
            if offset < days:
                return lunar_year, month, offset + 1, True, ordinal + offset
            offset -= days
            ordinal += days
        month += 1

    raise ValueError("Failed to convert solar date to lunar date")


def _lunar_axis_key(month: int, day: int, is_leap: bool) -> str:
    prefix = "L" if is_leap else "M"
    return f"{prefix}{month:02d}-{day:02d}"


def _lunar_axis_label(month: int, day: int, is_leap: bool) -> str:
    month_label = LUNAR_MONTH_NAMES[month - 1]
    if is_leap:
        month_label = f"闰{month_label}"
    return f"{month_label}{LUNAR_DAY_NAMES[day - 1]}"


def _build_lunar_seasonal_matrix(series: pd.Series, years: int | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    clean = _clean_datetime_series(series)
    if clean.empty:
        return pd.DataFrame(), pd.DataFrame()

    rows: list[dict[str, object]] = []
    axis_rows: list[dict[str, object]] = []
    latest_lunar_year = _solar_to_lunar(clean.index.max())[0]
    axis_year = latest_lunar_year
    axis_days = _lunar_year_days(axis_year)
    for offset in range(axis_days):
        lunar_date = CHINESE_NEW_YEAR[axis_year] + pd.Timedelta(days=offset)
        lunar_year, lunar_month, lunar_day, is_leap, ordinal = _solar_to_lunar(lunar_date)
        if lunar_year != axis_year:
            continue
        axis_rows.append(
            {
                "axis_key": _lunar_axis_key(lunar_month, lunar_day, is_leap),
                "axis_label": _lunar_axis_label(lunar_month, lunar_day, is_leap),
                "ordinal": int(ordinal),
                "month": lunar_month,
                "day": lunar_day,
                "is_leap": is_leap,
            }
        )

    for date, value in clean.items():
        try:
            lunar_year, lunar_month, lunar_day, is_leap, ordinal = _solar_to_lunar(date)
        except ValueError:
            continue
        axis_key = _lunar_axis_key(lunar_month, lunar_day, is_leap)
        rows.append(
            {
                "axis_key": axis_key,
                "axis_label": _lunar_axis_label(lunar_month, lunar_day, is_leap),
                "ordinal": int(ordinal),
                "year": str(lunar_year),
                "date": date,
                "value": float(value),
            }
        )

    if not rows:
        return pd.DataFrame(), pd.DataFrame()

    raw = pd.DataFrame(rows)
    if years is not None:
        raw = raw[raw["year"].isin(sorted(raw["year"].unique())[-years:])]
    axis_meta = pd.DataFrame(axis_rows).drop_duplicates("axis_key").sort_values("ordinal").set_index("axis_key")
    plotted = raw[raw["axis_key"].isin(axis_meta.index)]
    axis_meta.attrs["last_quotes"] = plotted.groupby("year").tail(1).set_index("year")[["axis_label", "date", "value"]].to_dict("index")
    matrix = raw.groupby(["axis_key", "year"])["value"].last().unstack("year")
    matrix = matrix.reindex(axis_meta.index)
    matrix.index = axis_meta["axis_label"].tolist()
    axis_meta = axis_meta.copy()
    axis_meta["axis_label"] = matrix.index
    return matrix, axis_meta.reset_index(drop=True)


def _lunar_tick_values(axis_meta: pd.DataFrame) -> tuple[list[str], list[str]]:
    if axis_meta.empty:
        return [], []
    tick_rows = axis_meta[(axis_meta["day"].isin([1, 15])) | (axis_meta["ordinal"] == 1)].copy()
    if tick_rows.empty:
        return [], []

    def _short_label(row: pd.Series) -> str:
        month_label = LUNAR_MONTH_NAMES[int(row["month"]) - 1]
        if bool(row["is_leap"]):
            month_label = f"闰{month_label}"
        if int(row["day"]) == 1:
            return month_label
        return "十五"

    return tick_rows["axis_label"].tolist(), [_short_label(row) for _, row in tick_rows.iterrows()]


def _add_lunar_latest_marker(fig: go.Figure, series: pd.Series, matrix: pd.DataFrame, title: str) -> None:
    clean = _clean_datetime_series(series)
    if clean.empty:
        return
    latest_date = clean.index[-1]
    try:
        latest_year, lunar_month, lunar_day, is_leap, _ = _solar_to_lunar(latest_date)
    except ValueError:
        return
    axis_label = _lunar_axis_label(lunar_month, lunar_day, is_leap)
    if axis_label not in set(matrix.index.astype(str)):
        return

    for trace in fig.data:
        if str(getattr(trace, "name", "")) == str(latest_year):
            trace.update(line=dict(width=4, color="#ff4b4b"))

    fig.add_trace(
        go.Scatter(
            x=[axis_label],
            y=[float(clean.iloc[-1])],
            mode="markers+text",
            marker=dict(color="#ff4b4b", size=12, line=dict(color="#ffffff", width=2)),
            text=["最新"],
            textposition="top center",
            name=f"{title or '当前序列'} 最新点",
            showlegend=True,
        )
    )


def _render_lunar_seasonality_section(series: pd.Series, title: str, years: int | None, months=(1, 12)) -> None:
    matrix, axis_meta = _build_lunar_seasonal_matrix(series, years)
    if matrix.empty:
        st.info("当前样本不足，暂时无法生成农历季节图。")
        return
    observed = matrix.notna()
    if tuple(months) == (1, 12):
        matrix = matrix.interpolate(method="linear", limit_area="inside")

    clean = _clean_datetime_series(series)
    if clean.empty:
        st.info("当前样本不足，暂时无法生成农历季节图。")
        return

    tick_vals, tick_text = _lunar_tick_values(axis_meta)
    latest_date = clean.index[-1]
    latest_value = float(clean.iloc[-1])
    try:
        latest_lunar_year, lunar_month, lunar_day, is_leap, _ = _solar_to_lunar(latest_date)
        latest_axis_label = _lunar_axis_label(lunar_month, lunar_day, is_leap)
    except ValueError:
        latest_lunar_year = int(clean.index[-1].year)
        latest_axis_label = ""

    x_values = matrix.index.astype(str).tolist()
    fig = go.Figure()

    # Preserve the lunar view's historical convention of summarizing all displayed years.
    history = matrix
    if not history.empty:
        for group, lo, hi, color in [("decile", .1, .9, "rgba(112,140,156,.08)"), ("iqr", .25, .75, "rgba(108,147,171,.09)")]:
            fig.add_trace(go.Scatter(x=x_values, y=history.quantile(lo, axis=1), mode="lines", line=dict(width=0),
                                     legendgroup=group, meta={"quantile": lo}, showlegend=False, hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=x_values, y=history.quantile(hi, axis=1), mode="lines", line=dict(width=0),
                                     legendgroup=group, meta={"quantile": hi}, name=f"{lo:.0%}-{hi:.0%}",
                                     fill="tonexty", fillcolor=color, hoverinfo="skip"))
    if not history.empty:
        fig.add_trace(go.Scatter(x=x_values, y=history.mean(axis=1), mode="lines", legendgroup="mean",
                                 name="历史均值", line=dict(color="#768895", width=1.4, dash="dash")))
    for year in sorted(matrix.columns):
        lag = latest_lunar_year - int(year)
        fig.add_trace(go.Scatter(
            x=x_values, y=matrix[year], mode="lines", name=str(year), legendgroup=str(year), legendrank=lag,
            line=comparison_line(lag, lag == 0, seasonal=True), connectgaps=False,
            text=np.where(observed[year], "实际报价", "线性插值（当日无报价）"),
            hovertemplate="%{x}<br>%{text}　%{y:,.2f}<extra>%{fullData.name}</extra>",
        ))

    row = matrix.loc[latest_axis_label].dropna() if latest_axis_label in matrix.index else pd.Series(dtype=float)
    seasonal_deviation = float(latest_value - row.mean()) if not row.empty else np.nan
    seasonal_percentile = float((row <= latest_value).mean() * 100) if not row.empty else np.nan
    d5 = float(clean.iloc[-1] - clean.iloc[-6]) if len(clean) > 5 else np.nan

    ends = []
    for year, quote in axis_meta.attrs["last_quotes"].items():
        lag = latest_lunar_year - int(year)
        color = comparison_line(lag, lag == 0, seasonal=True)["color"]
        ends.append(CurveEnd(x_values.index(quote["axis_label"]), quote["date"], quote["value"], color, lag == 0, year))
    if latest_axis_label in matrix.index:
        fig.add_trace(go.Scatter(x=[latest_axis_label], y=[latest_value], mode="markers", name="最新点",
                                 legendgroup=str(latest_lunar_year), showlegend=False,
                                 marker=dict(color=SEASON_CURRENT_INK, size=12, line=dict(color="white", width=2))))

    chart_title = f"{title} 农历季节性" if title else "农历季节性曲线"
    subtitle = (
        f"最新 {latest_date.date().isoformat()}  |  "
        f"最新值 {_format_metric(latest_value)}  |  "
        f"5D {_format_metric(d5)}  |  "
        f"季节性分位 {_format_metric(seasonal_percentile, style='percentile')}  |  "
        f"季节性偏离 {_format_metric(seasonal_deviation)}"
    )
    fig.update_layout(
        title=dict(text=f"{chart_title}<br><sup>{subtitle}</sup>", x=0.02, xanchor="left", font=dict(size=22, color="#243447")),
        width=1280,
        height=720,
        paper_bgcolor="white",
        plot_bgcolor="white",
        margin=dict(l=54, r=24, t=82, b=52),
        font=dict(family="Microsoft YaHei, Arial, sans-serif", size=14, color="#555555"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.015,
            xanchor="right",
            x=1,
            bgcolor="rgba(255,255,255,0.70)",
            borderwidth=0,
            font=dict(size=11),
            itemwidth=30,
        ),
        hovermode="x unified",
    )
    fig.update_xaxes(
        title_text="",
        tickmode="array",
        tickvals=tick_vals,
        ticktext=tick_text,
        tickangle=0,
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
    fig.update_layout(meta=dict(season_current=latest_lunar_year, season_reference="all"), margin_b=90,
                      legend=dict(y=-.1, yanchor="top", x=0, xanchor="left"))
    fig.update_xaxes(type="category", categoryorder="array", categoryarray=x_values)
    label_curve_ends(fig, ends, matrix.min().min(), matrix.max().max())
    show_chart(fig, key=f"lunar_chart_{title}")

    cols = st.columns(2)
    cols[0].metric("季节性分位", _format_metric(seasonal_percentile, style="percentile"))
    cols[1].metric("季节性偏离", _format_metric(seasonal_deviation))


def _render_report_style_seasonal_chart(series: pd.Series, title: str, years: int | None, unit: str = "", months=(1, 12)) -> None:
    seasonal_source = _clean_datetime_series(series)
    if seasonal_source.empty:
        st.info("当前样本不足，暂时无法生成季节性图。")
        return
    chart_title = f"{title} 季节性" if title else "季节性曲线"
    artifact = build_seasonal_chart(
        seasonal_source,
        title=chart_title,
        chart_id=f"dashboard_seasonal_{next(_PLOTLY_KEY_COUNTER)}",
        aspect="PPT 16:9",
        years=years, months=months,
    )
    if artifact.status != "ready":
        st.info(artifact.message or "当前样本不足，暂时无法生成季节性图。")
        return
    if unit:
        artifact.fig.update_yaxes(title_text=unit)
    show_chart(artifact.fig, key=f"calendar_chart_{title}")
    metrics = seasonal_stats(seasonal_source, years)
    cols = st.columns(2)
    cols[0].metric("季节性分位", _format_metric(metrics["seasonal_percentile"], style="percentile"))
    cols[1].metric("季节性偏离", _format_metric(metrics["seasonal_deviation"]))


def _render_seasonality_section(series: pd.Series, title: str = "") -> None:
    _render_section_intro("Seasonality", "季节路径", "同一指标按年对齐后看路径、分位带和当前季节位置。")
    _seasonality_window(series, title, "", False)


def _seasonality_window(series, title, unit, lunar):
    clean = _clean_datetime_series(series)
    if clean.empty:
        st.info("当前区间没有有效报价。")
        return
    options = season_controls(f"risk_season_{title}", clean.index.min(), clean.index.max(),
                              calendar="农历年" if lunar else "自然年")
    if options is None:
        return
    window = {**options, "years": None}
    sample = seasonal_sample(clean, **window)
    if sample.empty:
        st.info("所选日期和月份内没有有效报价。")
        return
    if lunar:
        _render_lunar_seasonality_section(sample, title, options["years"], options["months"])
    else:
        _render_report_style_seasonal_chart(sample, title, options["years"], unit, options["months"])


def _render_seasonality_section_soft(series: pd.Series, title: str = "", unit: str = "") -> None:
    _render_section_intro("Seasonality", "季节路径", "把历年路径放在同一时间轴上，看当前点位在季节上偏高还是偏低。")
    view_mode = st.radio("季节性视图", ["自然日历", "农历日历"], horizontal=True, key=f"seasonal_view_{title}")
    _seasonality_window(series, title, unit, view_mode == "农历日历")


def _build_driver_frame(package) -> pd.DataFrame:
    frame = pd.DataFrame({component.key: component.series for component in package.components}, index=package.target_series.index)
    frame["target"] = package.target_series
    return frame.dropna()


def _build_driver_window_summary(package, frame: pd.DataFrame, windows: tuple[int, ...] = (5, 20, 60)) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for window in windows:
        if len(frame) <= window:
            continue
        start_date = frame.index[-window - 1]
        end_date = frame.index[-1]
        contribution = decompose_change_between_dates(package, start_date, end_date)
        if contribution.empty:
            continue

        ordered = contribution.reindex(contribution["contribution"].abs().sort_values(ascending=False).index)
        top_row = ordered.iloc[0]
        rows.append(
            {
                "窗口": f"{window}D",
                "起点": start_date.date().isoformat(),
                "终点": end_date.date().isoformat(),
                "目标变动": contribution.attrs.get("total_change", np.nan),
                "最大贡献因子": top_row["label"],
                "最大贡献": top_row["contribution"],
                "贡献占比": top_row["pct_of_total"],
            }
        )

    if not rows:
        return pd.DataFrame()

    summary = pd.DataFrame(rows)
    for column in ["目标变动", "最大贡献"]:
        summary[column] = summary[column].map(_format_metric)
    summary["贡献占比"] = summary["贡献占比"].map(lambda value: _format_metric(value, style="ratio_pct"))
    return summary


def _render_driver_window_summary(package, frame: pd.DataFrame) -> None:
    summary = _build_driver_window_summary(package, frame)
    if summary.empty:
        return
    st.markdown('<div class="section-chip">近端归因速览</div>', unsafe_allow_html=True)
    st.caption("图表说明：把 5D、20D、60D 的目标变动拆成因子贡献，先定位最近变化主要是谁在驱动。")
    st.dataframe(summary, use_container_width=True, hide_index=True)


def _render_driver_analysis(package) -> None:
    _render_section_intro("Decomposition", "变动拆解", "把目标序列拆成底层驱动，查看区间贡献、敏感性和情景冲击。")
    frame = _build_driver_frame(package)
    if frame.empty or len(frame) < 2:
        st.info("当前样本不足，暂时无法做变动拆解。")
        return

    _render_driver_window_summary(package, frame)

    max_back = min(len(frame) - 1, 250)
    default_back = min(60, max_back)
    days_back = st.slider("拆解回看区间", 1, max_back, default_back)
    start_date = frame.index[-days_back - 1]
    end_date = frame.index[-1]
    contribution = decompose_change_between_dates(package, start_date, end_date)

    if contribution.empty:
        st.info("当前区间没有足够的共同有效样本。")
        return

    total_change = contribution.attrs.get("total_change", float("nan"))
    summary_cols = st.columns(3)
    summary_cols[0].metric("拆解区间", f"{start_date.date().isoformat()} -> {end_date.date().isoformat()}")
    summary_cols[1].metric("目标变动", _format_metric(total_change))
    summary_cols[2].metric("驱动项数量", str(len(contribution)))

    chart_frame = contribution.copy()
    chart_frame["direction"] = np.where(chart_frame["contribution"] >= 0, "Positive", "Negative")
    fig = px.bar(
        chart_frame,
        x="label",
        y="contribution",
        color="direction",
        color_discrete_map={"Positive": "#7aa38f", "Negative": "#b88968"},
        title="区间贡献拆解",
        template=PLOT_TEMPLATE,
    )
    _apply_plot_style(fig, "区间贡献拆解")
    st.plotly_chart(fig, use_container_width=True, key=f"plotly_chart_{next(_PLOTLY_KEY_COUNTER)}")
    st.dataframe(contribution, use_container_width=True, hide_index=True)

    diagnostics = build_driver_diagnostics(package, windows=(60, 120, 250), z_window=60)
    sensitivity = compute_factor_sensitivity(package, bump_pct=0.01)
    scenarios = run_driver_scenarios(package, shock_pct=0.05)

    diag_col, sens_col = st.columns(2)
    with diag_col:
        st.subheader("定位诊断")
        st.dataframe(diagnostics, use_container_width=True, hide_index=True)
    with sens_col:
        st.subheader("1% 因子敏感性")
        st.dataframe(sensitivity, use_container_width=True, hide_index=True)

    if not sensitivity.empty:
        fig_sens = px.bar(
            sensitivity.sort_values("target_change"),
            x="target_change",
            y="label",
            orientation="h",
            title="敏感性排序",
            template=PLOT_TEMPLATE,
            color="target_change",
            color_continuous_scale=["#b88968", "#e6ddd1", "#7aa38f"],
        )
        _apply_plot_style(fig_sens, "敏感性排序")
        st.plotly_chart(fig_sens, use_container_width=True, key=f"plotly_chart_{next(_PLOTLY_KEY_COUNTER)}")

    st.subheader("±5% 情景冲击")
    st.dataframe(scenarios, use_container_width=True, hide_index=True)


def _lookup_strategy_row(strategy_df: pd.DataFrame, name: str) -> pd.Series | None:
    if strategy_df.empty:
        return None
    matched = strategy_df[strategy_df["StrategyName"] == name]
    if matched.empty:
        return None
    return matched.iloc[0]


def _lookup_downstream_meta(meta: pd.DataFrame, metric_name: str) -> tuple[str, str]:
    if meta.empty:
        return metric_name, ""
    matched = meta[meta["metric"] == metric_name]
    if matched.empty:
        return metric_name, ""
    row = matched.iloc[0]
    return str(row.get("formula", metric_name) or metric_name), str(row.get("note", "") or "")


def _lookup_basis_meta(meta: pd.DataFrame, metric_name: str) -> tuple[str, str]:
    if meta.empty:
        return metric_name, ""
    matched = meta[meta["metric"] == metric_name]
    if matched.empty:
        return metric_name, ""
    row = matched.iloc[0]
    return str(row.get("formula", metric_name) or metric_name), str(row.get("note", "") or "")


def _strategy_category_label(category: str) -> str:
    if category == POLYMER_MOPJ_CATEGORY:
        return polymer_mopj_label(st.session_state.get("research_l_percent", 50))
    if category in PRESET_CATEGORY_LABEL_OVERRIDES:
        return PRESET_CATEGORY_LABEL_OVERRIDES[category]
    research_meta = RESEARCH_CONFIG.get("category_map", {}).get(category, {})
    display_category = str(research_meta.get("display_category", "") or "").strip()
    return display_category or category


def _extract_strategy_month(name: str) -> str | None:
    return strategy_month(name)


def _build_preset_structure_frame(
    portfolios: pd.DataFrame,
    strategy_df: pd.DataFrame,
    category: str,
) -> tuple[pd.DataFrame, dict[str, str], list[str]]:
    if portfolios.empty or strategy_df.empty or not category:
        return pd.DataFrame(), {}, PRESET_STRUCTURE_MONTHS

    monthly_columns: dict[str, str] = {}
    category_rows = strategy_df[strategy_df["Category"].astype(str) == category]
    for _, row in category_rows.iterrows():
        strategy_name = str(row.get("StrategyName", "") or "")
        if strategy_name not in portfolios.columns:
            continue
        month = _extract_strategy_month(strategy_name)
        if month is None:
            continue
        monthly_columns.setdefault(month, strategy_name)

    if len(monthly_columns) < 6:
        return pd.DataFrame(), monthly_columns, PRESET_STRUCTURE_MONTHS

    available_months = [month for month in PRESET_STRUCTURE_MONTHS if month in monthly_columns]
    selected_columns = [monthly_columns[month] for month in available_months]
    structure_frame = portfolios[selected_columns].rename(
        columns={monthly_columns[month]: f"{PRESET_STRUCTURE_PREFIX}_{month}" for month in available_months}
    )
    return structure_frame, monthly_columns, PRESET_STRUCTURE_MONTHS


def _render_structure_metric_cards(artifact) -> None:
    meta = artifact.meta or {}
    items = [
        ("近端斜率 M+1-M", meta.get("near_slope")),
        ("M+2-M", meta.get("m_to_m2")),
        ("结构高点", meta.get("curve_high")),
        ("结构低点", meta.get("curve_low")),
        ("较一周前曲线均变", meta.get("week_mean_change")),
        ("近端斜率周变化", meta.get("near_slope_week_change")),
    ]
    columns = st.columns(len(items))
    for column, (label, value) in zip(columns, items):
        if isinstance(value, (int, float, np.integer, np.floating)):
            display = _format_metric(float(value)) if pd.notna(value) else "N/A"
        else:
            display = str(value or "N/A")
        column.metric(label, display)


def _render_preset_structure_section(
    portfolios: pd.DataFrame,
    strategy_df: pd.DataFrame,
    driver_strategy_row: pd.Series | None,
) -> None:
    if driver_strategy_row is None:
        return

    category = str(driver_strategy_row.get("Category", "") or "")
    if category == POLYMER_MOPJ_CATEGORY and st.session_state.get("preset_range_mode") == "自定义区间":
        dates = st.session_state.get("preset_date_input", ())
        if len(dates) != 2:
            return
        portfolios = portfolios.loc[pd.Timestamp(dates[0]):pd.Timestamp(dates[1])]
    structure_frame, monthly_columns, tenors = _build_preset_structure_frame(portfolios, strategy_df, category)
    if structure_frame.dropna(how="all").empty:
        return

    display_category = _strategy_category_label(category)
    anchor_choice = st.radio(
        "结构月份锚点",
        ["数据最新日期", "当前自然月"],
        horizontal=True,
        key=f"preset_structure_anchor_{category}",
    )
    latest_structure_date = structure_frame.dropna(how="all").index.max()
    anchor_date = pd.Timestamp.today() if anchor_choice == "当前自然月" else pd.Timestamp(latest_structure_date)
    anchor_month = f"{anchor_date.month:02d}"
    structure_view = st.radio("结构图横轴", ["滚动月份", "固定交割月"], horizontal=True, key=f"preset_axis_{category}")
    _render_section_intro(
        "Structure",
        "预设组合月度结构",
        f"{display_category} 同一口径下的月份结构，锚点月 M={anchor_month}，横轴按{structure_view}展示。",
    )

    artifact = build_spread_structure_chart(
        spread_family=PRESET_STRUCTURE_PREFIX,
        structure_view="rolling" if structure_view == "滚动月份" else "fixed",
        display_family=display_category,
        tenors=tenors,
        snapshot_offsets=REPORT_CONFIG.get("snapshot_offsets", []),
        frame=structure_frame,
        title=f"{display_category} 月度结构",
        chart_id=f"preset_structure_{re.sub(r'[^0-9A-Za-z_]+', '_', category)}",
        aspect="Dashboard 宽屏",
        tenor_mode="calendar_month" if anchor_choice == "当前自然月" else "data_latest_month",
        tenor_count=12,
    )
    artifact.fig.update_yaxes(title_text="元/吨" if category == POLYMER_MOPJ_CATEGORY else "数值")
    st.plotly_chart(artifact.fig, use_container_width=True, key=f"plotly_chart_{next(_PLOTLY_KEY_COUNTER)}")
    _render_structure_metric_cards(artifact)

    latest_frame = structure_frame.dropna(how="all")
    if not latest_frame.empty:
        latest_date = latest_frame.index.max()
        latest_row = structure_frame.loc[latest_date]
        tenor_order = [str(item) for item in artifact.meta.get("tenor_order", tenors)]
        rows: list[dict[str, object]] = []
        for idx, month in enumerate(tenor_order):
            column = f"{PRESET_STRUCTURE_PREFIX}_{month}"
            if column not in latest_row.index:
                continue
            value = latest_row.get(column)
            rows.append(
                {
                    "滚动位置": artifact.meta["monthly_axis"][idx]["relative_month"],
                    "月份": month,
                    "组合": monthly_columns.get(month, ""),
                    "最新值": _format_metric(float(value)) if pd.notna(value) else "N/A",
                    "数据日期": pd.Timestamp(latest_date).date().isoformat(),
                }
            )
        with st.expander("查看最新结构数据", expanded=False):
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def _propylene_basis_family(metric_name: str) -> tuple[str, str] | None:
    match = re.match(r"^PL_basis_(shandong|nea|sea)(?:_(?:0[1-9]|1[0-2]))?$", str(metric_name))
    if match:
        benchmark = match.group(1)
    else:
        preset_names = {
            "丙烯基差_山东": "shandong",
            "丙烯基差_NEA": "nea",
            "丙烯基差_SEA": "sea",
        }
        benchmark = preset_names.get(str(metric_name))
        if benchmark is None:
            return None
    labels = {"shandong": "山东", "nea": "NEA", "sea": "SEA"}
    return f"PL_basis_{benchmark}", labels[benchmark]


def _render_propylene_basis_structure_section(
    source_key: str,
    metric_name: str,
    merged_for_formula: pd.DataFrame,
) -> None:
    if source_key != "basis":
        return
    family = _propylene_basis_family(metric_name)
    if family is None:
        return

    family_prefix, benchmark_label = family
    structure_columns = [f"{family_prefix}_{month}" for month in PRESET_STRUCTURE_MONTHS]
    available_columns = [column for column in structure_columns if column in merged_for_formula.columns]
    if len(available_columns) < 3:
        st.info("丙烯固定月份基差数据不足，暂时无法生成 M 到 M+2 结构图。")
        return

    structure_frame = merged_for_formula[available_columns].dropna(how="all")
    if structure_frame.empty:
        st.info("所选基差的月份合约在当前区间没有有效报价。")
        return
    anchor_choice = st.radio(
        "结构月份锚点",
        ["数据最新日期", "当前自然月"],
        horizontal=True,
        key=f"basis_structure_anchor_{benchmark_label}",
    )
    latest_structure_date = structure_frame.index.max()
    anchor_date = pd.Timestamp.today() if anchor_choice == "当前自然月" else pd.Timestamp(latest_structure_date)
    anchor_month = f"{anchor_date.month:02d}"
    _render_section_intro(
        "Basis Structure",
        f"丙烯基差期限结构 · {benchmark_label}",
        f"同一现货口径分别减去 PL 月份合约；从锚点月 M={anchor_month} 展示到 M+2。",
    )
    structure_view = st.radio("结构图横轴", ["滚动月份", "固定交割月"], horizontal=True,
                              key=f"basis_axis_{benchmark_label}")
    artifact = build_spread_structure_chart(
        structure_view="rolling" if structure_view == "滚动月份" else "fixed",
        spread_family=family_prefix,
        display_family=f"{benchmark_label}基差",
        tenors=PRESET_STRUCTURE_MONTHS,
        snapshot_offsets=REPORT_CONFIG.get("snapshot_offsets", []),
        frame=structure_frame,
        title=f"丙烯基差结构 · {benchmark_label}现货-PL",
        chart_id=f"propylene_basis_structure_{benchmark_label}",
        aspect="Dashboard 宽屏",
        tenor_mode="calendar_month" if anchor_choice == "当前自然月" else "data_latest_month",
        tenor_count=3,
    )
    artifact.fig.update_yaxes(title_text="基差（元/吨）")
    st.plotly_chart(artifact.fig, use_container_width=True, key=f"plotly_chart_{next(_PLOTLY_KEY_COUNTER)}")
    _render_structure_metric_cards(artifact)

    latest_date = pd.Timestamp(latest_structure_date)
    latest_row = structure_frame.loc[latest_date]
    tenor_order = [str(item) for item in artifact.meta.get("tenor_order", [])]
    rows = []
    for offset, month in enumerate(tenor_order):
        column = f"{family_prefix}_{month}"
        value = latest_row.get(column, np.nan)
        rows.append(
            {
                "滚动位置": artifact.meta["monthly_axis"][offset]["relative_month"],
                "月份合约": f"PL{month}",
                "计算公式": f"{benchmark_label}现货 - PL{month}",
                "最新基差": _format_metric(float(value)) if pd.notna(value) else "N/A",
                "数据日期": latest_date.date().isoformat(),
            }
        )
    with st.expander("查看最新基差结构数据", expanded=False):
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def _merge_notes(*notes: str) -> str:
    cleaned = [note.strip() for note in notes if isinstance(note, str) and note.strip()]
    return "<br><br>".join(cleaned)


def _infer_source_from_formula(sources: dict[str, pd.DataFrame], formula: str) -> str:
    for source_key, frame in sources.items():
        if formula in frame.columns:
            return source_key
    return "wind"


def _build_analysis_target(
    mode: str,
    preset_name: str,
    sources: dict[str, pd.DataFrame],
    portfolios: pd.DataFrame,
    strategy_df: pd.DataFrame,
    downstream_meta: pd.DataFrame,
    basis_meta: pd.DataFrame,
) -> tuple[str, str, pd.Series, str, pd.DataFrame | None, pd.DataFrame | None, str, pd.Series | None]:
    if mode == "单序列":
        source_key = _source_selectbox("数据板块", "single_source", list(SOURCE_LABELS))
        frame = sources[source_key]
        column = _grouped_series_select(source_key, frame, "single_select", downstream_meta)
        aligned = frame[[column]].rename(columns={column: "target"})
        filtered, _ = _apply_date_filter(aligned, ["target"], "single")
        if source_key == "downstream":
            formula, note = _lookup_downstream_meta(downstream_meta, column)
        elif source_key == "basis":
            formula, note = _lookup_basis_meta(basis_meta, column)
        else:
            formula, note = column, ""
        return source_key, column, filtered["target"], formula, None, None, note, None

    if mode == "自定义组合":
        terms = _collect_term_configs(sources, downstream_meta)
        combo_frame, default_name, formula, required_cols = _build_combo_frame(sources, terms)
        filtered_frame, _ = _apply_date_filter(combo_frame, required_cols, "combo")
        coverage = _build_coverage_table(combo_frame, required_cols)
        custom_name = st.sidebar.text_input("组合名称", value="", key="combo_name")
        return "spot", custom_name.strip() or default_name, filtered_frame["target"], formula, combo_frame, coverage, "", None

    if portfolios.empty:
        fallback = sources["wind"].columns[0]
        return "wind", fallback, sources["wind"][fallback], fallback, None, None, "", None

    name = preset_name
    formula_map = dict(zip(strategy_df["StrategyName"], strategy_df["Formula"]))
    frame = portfolios[[name]].rename(columns={name: "target"})
    filtered, _ = _apply_date_filter(frame, ["target"], "preset")
    row = _lookup_strategy_row(strategy_df, name)
    note = str(row.get("Notes", "") or "") if row is not None else ""
    formula = formula_map.get(name, name)
    basis_formula, basis_note = _lookup_basis_meta(basis_meta, formula)
    source_key = _infer_source_from_formula(sources, formula)
    if basis_formula != formula or basis_note:
        formula = basis_formula
        note = _merge_notes(note, basis_note)
    return source_key, name, filtered["target"], formula, None, None, note, row


def _render_market_view(
    workbook_path: str,
    source_key: str,
    title: str,
    series: pd.Series,
    formula: str,
    note: str,
    combo_frame: pd.DataFrame | None,
    coverage: pd.DataFrame | None,
    driver_strategy_row: pd.Series | None,
    merged_for_formula: pd.DataFrame,
    portfolios: pd.DataFrame,
    strategy_df: pd.DataFrame,
) -> None:
    if series.dropna().empty:
        st.warning("当前选择没有可分析的数据。")
        return

    metadata_source = "portfolios" if driver_strategy_row is not None else source_key
    metadata = resolve_metric_metadata(metadata_source, title, label=title, formula=formula)
    metadata_note = (
        f"单位：{metadata['unit']} ｜ 数据源：{metadata['source_label']} ｜ "
        f"更新频率：{metadata['frequency']} ｜ 允许滞后：{metadata['lag_tolerance_days']}天"
    )
    note = _merge_notes(note, metadata_note)
    controls = _risk_controls(series)
    driver_package = build_driver_package(merged_for_formula, driver_strategy_row) if driver_strategy_row is not None else None
    metric_key = title
    is_polymer = driver_strategy_row is not None and driver_strategy_row.get("Category") == POLYMER_MOPJ_CATEGORY
    if is_polymer:
        title = f"{_strategy_category_label(POLYMER_MOPJ_CATEGORY)} {metric_key[-2:]}月"
    _render_market_header(title, source_key, workbook_path, formula, note, series)
    freshness_frames = {
        "merged": merged_for_formula,
        "portfolios": portfolios,
    }
    diagnostic = diagnose_metric_freshness(
        metadata_source,
        metric_key,
        series,
        freshness_frames,
        strategy_df=strategy_df,
        reference_date=latest_reference_date(freshness_frames),
        tolerance_days=int(metadata["lag_tolerance_days"]),
    )
    freshness_warning = format_freshness_warning(diagnostic)
    if freshness_warning:
        st.warning(freshness_warning)

    overview_tab, driver_tab, risk_tab, seasonal_tab = st.tabs(["概览", "拆解分析", "风控分析", "季节性"])
    with overview_tab:
        if is_polymer:
            _render_preset_structure_section(portfolios, strategy_df, driver_strategy_row)
        top_left, top_right = st.columns([1.9, 1.1])
        with top_left:
            _render_time_series_chart(
                series,
                f"{title} 历史走势",
                SOURCE_COLORS.get(source_key, "#6f8fa8"),
                unit=metadata["unit"],
            )
        with top_right:
            _render_distribution_chart(
                series,
                f"{title} 数值分布",
                SOURCE_COLORS.get(source_key, "#6f8fa8"),
                unit=metadata["unit"],
            )
        _render_propylene_basis_structure_section(source_key, title, merged_for_formula)
        _render_research_snapshot(series, title)
        _render_dual_axis_comparison(series, title, merged_for_formula, SOURCE_COLORS.get(source_key, "#6f8fa8"))
        if not is_polymer:
            _render_preset_structure_section(portfolios, strategy_df, driver_strategy_row)

        if coverage is not None:
            st.markdown('<div class="section-chip">可用区间</div>', unsafe_allow_html=True)
            st.dataframe(coverage, use_container_width=True, hide_index=True)
        if combo_frame is not None:
            st.markdown('<div class="section-chip">组合对齐数据</div>', unsafe_allow_html=True)
            st.dataframe(combo_frame.tail(120), use_container_width=True)

    with driver_tab:
        if driver_package is None:
            st.info("当前视图没有可自动拆解的驱动配置。预设组合会优先支持这部分分析。")
        else:
            _render_driver_analysis(driver_package)

    with risk_tab:
        _render_risk_section(series, controls, "组合单位" if combo_frame is not None else metadata["unit"],
                             "diff" if combo_frame is not None else metadata.get("risk_basis"))
    with seasonal_tab:
        _render_seasonality_section_soft(series, title, metadata["unit"])


def _render_downstream_board(downstream_df: pd.DataFrame, downstream_meta: pd.DataFrame,
                             workbook: Path, cutoff: pd.Timestamp | None) -> None:
    st.subheader("下游指标")
    if downstream_df.empty or downstream_meta.empty or cutoff is None:
        st.info("当前工作簿没有可展示的下游指标。")
        return
    snapshots: dict[str, tuple[object, str]] = {}
    downstream_df = downstream_df.loc[:pd.Timestamp(cutoff)]
    for column in downstream_df.columns:
        clean = downstream_df[column].dropna()
        snapshots[column] = (clean.iloc[-1], clean.index[-1].date().isoformat()) if not clean.empty else (float("nan"), "无有效数据")

    def _format_powder_price(value: object) -> str:
        return "NA" if pd.isna(value) else _format_metric(float(value))

    headline_metrics = [
        ("山东PP粉料最低价", POWDER_REGION_METRICS["山东"]),
        ("华东PP粉料最低价", POWDER_REGION_METRICS["华东"]),
        ("下游综合利润", "下游综合利润"),
        ("综合净回值", "综合净回值"),
    ]
    st.markdown(
        """<style>
        .st-key-downstream_headlines [data-testid="stMetricValue"] > div {
            font-size: clamp(16px, 1.7vw, 40px);
        }
        </style>""",
        unsafe_allow_html=True,
    )
    with st.expander("下游主要指标快照"):
        top = st.columns(4)
        for column, (label, metric) in zip(top, headline_metrics):
            value, date = snapshots.get(metric, (float("nan"), "无有效数据"))
            column.metric(label, _format_powder_price(value))
            column.caption(f"有效观察日：{date}")
    for metric in ("下游综合利润", "综合净回值"):
        warning = downstream_df.attrs.get("metric_metadata", {}).get(metric, {}).get("quality_warning", "")
        if warning:
            st.warning(warning)

    preferred_categories = ["综合", "利润", "净回值", "粉料价格"]
    selectable = downstream_meta[downstream_meta["metric"].isin(downstream_df.columns)]
    available_category_set = set(selectable["category"].astype(str)) - {"原始映射"}
    available_categories = [category for category in preferred_categories if category in available_category_set]
    available_categories.extend(sorted(available_category_set - set(available_categories)))

    snapshot_rows: list[dict[str, object]] = []
    for category in available_categories:
        meta_rows = downstream_meta[downstream_meta["category"] == category]
        for _, row in meta_rows.iterrows():
            metric_name = str(row["metric"])
            if metric_name not in downstream_df.columns:
                continue
            value, date = snapshots[metric_name]
            snapshot_rows.append({"分类": category, "指标": metric_name, "最新值": _format_metric(value), "有效观察日": date})

    if not available_categories:
        st.info("当前工作簿的下游指标未匹配到分类。")
        return
    selection = st.columns([1, 2])
    category = selection[0].selectbox("指标分类", available_categories, key="downstream_category")
    metric_options = selectable.loc[selectable["category"] == category, "metric"].tolist()
    metric_name = selection[1].selectbox("指标", metric_options, key=f"downstream_metric_{category}")
    formula, note = _lookup_downstream_meta(downstream_meta, metric_name)
    quote_summary(downstream_df[metric_name].dropna(), metric_name, "元/吨", formula)
    if metric_name in ("综合净回值", NORMALIZED_NETBACK) and NORMALIZED_NETBACK in downstream_df:
        comparable = downstream_df[["综合净回值", NORMALIZED_NETBACK]].dropna()
        if not comparable.empty:
            row = comparable.iloc[-1]
            st.caption(f"{comparable.index[-1]:%Y-%m-%d} 同日核对 · 原权重 {sum(NETBACK_WEIGHTS.values()):.2%}："
                       f"{row.iloc[0]:,.2f} 元/吨　｜　七项归一：{row.iloc[1]:,.2f} 元/吨　｜　"
                       f"差额 {row.iloc[1] - row.iloc[0]:+,.2f} 元/吨")
    view = st.radio("分析视图", ["季节性", "历史走势", "同类对比"], horizontal=True, key="downstream_view")
    if view == "同类对比":
        compare_frame = downstream_df.loc[:cutoff, metric_options].dropna(how="all").tail(180).dropna(axis=1, how="all")
        if not compare_frame.empty and len(compare_frame) > 1:
            modes = ["较期初变化", "实际值"]
            if compare_frame.min().gt(0).all():
                modes.append("起点为100")
            basis = st.radio("对比口径", modes, horizontal=True, key=f"downstream_compare_{category}")
            lines = []
            for name in compare_frame:
                values = compare_frame[name].dropna()
                if basis == "较期初变化":
                    values = values - values.iloc[0]
                elif basis == "起点为100":
                    values = values / values.iloc[0] * 100
                lines.append((name, values, pd.Series(values.index, index=values.index)))
            chart = research_chart(f"{category} · {basis}", lines, "指数" if basis == "起点为100" else "元/吨",
                                   workbook.name, cutoff, "最近180个有报价日 · 各指标以窗口内首个有效报价为起点")
            show_research_chart(chart, workbook, "downstream_compare")
        else:
            st.info("同类对比至少需要两个有效观察日。")
    else:
        metric_series = downstream_df[metric_name].loc[:cutoff].dropna()
        render_series_view(metric_series, metric_name, "元/吨", workbook, cutoff, formula, view,
                           scope="downstream", history_default=0)
    with st.expander("指标口径与计算公式"):
        _render_formula_box(formula, note)
    with st.expander("全部下游指标快照"):
        st.dataframe(pd.DataFrame(snapshot_rows), use_container_width=True, hide_index=True)


def _render_data_preview(
    sources: dict[str, pd.DataFrame],
    portfolios: pd.DataFrame,
    downstream_meta: pd.DataFrame,
    basis_meta: pd.DataFrame,
    basis_formula_df: pd.DataFrame,
    strategies: pd.DataFrame,
    workbook: Path,
) -> None:
    st.subheader("数据目录")
    groups = {"wind": "Wind 分月期货", "wind_continue": "连续与活跃合约", "manual": "外盘报价",
              "spot": "现货产业链", "basis_formula": "基差与计算字段", "downstream": "下游指标", "portfolios": "固定组合"}
    frames = {**sources, "basis_formula": basis_formula_df, "portfolios": portfolios}
    search_col, source_col = st.columns([2, 1])
    query = search_col.text_input("搜索指标、代码或公式", key="catalog_query").strip().casefold()
    selected = source_col.selectbox("数据分类", ["全部", *groups.values()], key="catalog_source")
    strategy_formulas = dict(zip(strategies["StrategyName"], strategies["Formula"]))
    meta_rows = pd.concat([basis_meta, downstream_meta], ignore_index=True)
    formulas = dict(zip(meta_rows.get("metric", []), meta_rows.get("formula", [])))
    rows = []
    for source, label in groups.items():
        if selected not in ("全部", label):
            continue
        frame = frames[source]
        window = frame.dropna(how="all").tail(20)
        for name in frame:
            formula = str((strategy_formulas if source == "portfolios" else formulas).get(name, ""))
            if query and query not in f"{name} {label} {formula}".casefold():
                continue
            values = frame[name].dropna()
            unit = frame.attrs.get("column_units", {}).get(name) or resolve_metric_metadata(source, name)["unit"]
            last = values.iloc[-1] if len(values) else None
            numeric = pd.to_numeric(last, errors="coerce")
            source_text = str(last) if last is not None and pd.isna(numeric) else ""
            rows.append({"指标": name, "分类": label, "单位": "文本" if source_text else unit, "最新值": numeric,
                         "最新文本记录": source_text,
                         "最近报价": values.index[-1].date() if len(values) else None,
                         "最早报价": values.index[0].date() if len(values) else None, "有效观测数": len(values),
                         "近20个源观察日缺口": int(window[name].isna().sum()), "公式或字段": formula or name})
    st.caption(f"匹配 {len(rows)} 条序列。缺口按同一数据源最近 20 个有报价日统计。")
    if rows:
        table = pd.DataFrame(rows)
        event = st.dataframe(table, hide_index=True, use_container_width=True, on_select="rerun",
                             selection_mode="single-row", key=f"catalog_rows_{selected}_{query}")
        if event.selection.rows:
            row = table.iloc[event.selection.rows[0]]
            source = next(key for key, label in groups.items() if label == row["分类"])
            detail = frames[source][row["指标"]].dropna()
            if row["单位"] == "文本":
                st.dataframe(detail.rename(row["指标"]).sort_index(ascending=False), use_container_width=True)
            elif not detail.empty:
                detail_view = st.radio("目录指标图", ["历史走势", "季节性"], horizontal=True, key="catalog_chart_type")
                render_series_view(pd.to_numeric(detail, errors="coerce").dropna(), row["指标"], row["单位"],
                                   workbook, detail.index[-1],
                                   row["公式或字段"], detail_view, scope="catalog")
    else:
        st.info("没有匹配项。可以搜索交割月、地区或计算公式中的字段。")
    with st.expander("原始数据明细与字段映射"):
        _render_source_tables(sources, portfolios, downstream_meta, basis_meta, basis_formula_df)


def _render_source_tables(sources, portfolios, downstream_meta, basis_meta, basis_formula_df) -> None:
    tab_names = ["Wind 分月", "连续合约", "外盘报价", "现货产业链", "基差", "下游指标", "预设组合", "字段映射"]
    wind_tab, wind_continue_tab, manual_tab, spot_tab, basis_tab, downstream_tab, preset_tab, meta_tab = st.tabs(tab_names)
    with wind_tab:
        st.dataframe(sources["wind"].tail(200), use_container_width=True)
    with wind_continue_tab:
        st.dataframe(sources["wind_continue"].tail(200), use_container_width=True)
    with manual_tab:
        st.dataframe(sources["manual"].tail(200), use_container_width=True)
    with spot_tab:
        st.dataframe(sources["spot"].tail(200), use_container_width=True)
    with basis_tab:
        st.dataframe(basis_formula_df.tail(200), use_container_width=True)
    with downstream_tab:
        st.dataframe(sources["downstream"].tail(200), use_container_width=True)
    with preset_tab:
        if portfolios.empty:
            st.info("当前没有可用的预设组合。")
        else:
            st.dataframe(portfolios.tail(200), use_container_width=True)
    with meta_tab:
        meta_view = pd.concat(
            [
                downstream_meta.assign(source="downstream"),
                basis_meta.assign(source="basis"),
            ],
            ignore_index=True,
            sort=False,
        )
        st.dataframe(meta_view, use_container_width=True, hide_index=True)


def run_dashboard_app() -> None:
    st.set_page_config(page_title="丙烯研究看板", layout="wide")
    _inject_theme()

    workbook_path = _sidebar_excel_path()
    workbook = Path(workbook_path)

    _render_workspace_shell(workbook_path)

    if st.sidebar.button("重新读取工作簿"):
        load_all_data.clear()

    try:
        sources, portfolios, strategy_df, downstream_meta, basis_meta, basis_formula_df = load_all_data(workbook_path, workbook.stat().st_mtime_ns)
    except Exception as exc:
        st.error(f"数据加载失败：{exc}")
        logger.exception("Failed to load workbook data")
        return

    pages = ["品种行情", "期货结构分析", "固定头寸", "现货与基差", "组合与风险分析", "下游指标", "周报出图", "日报出图", "数据目录"]
    page = st.radio("研究板块", pages, index=pages.index("期货结构分析") if st.query_params.get("section") == "futures" else 0, horizontal=True, key="research_page", label_visibility="collapsed")
    if page == "期货结构分析":
        render_futures_section(workbook, sources, portfolios, strategy_df, APP_CONFIG)
        return
    if page in ("品种行情", "固定头寸", "现货与基差"):
        render_workbench(page, workbook, sources, portfolios, strategy_df, downstream_meta, APP_CONFIG)
        return
    if page == "数据目录":
        _render_data_preview(sources, portfolios, downstream_meta, basis_meta, basis_formula_df, strategy_df, workbook)
        return
    if page == "下游指标":
        _render_downstream_board(sources["downstream"], downstream_meta, workbook, latest_reference_date(sources))
        return

    merged_for_formula = merge_formula_inputs(
        sources["wind"], sources["wind_continue"], sources["manual"], sources["spot"], basis_formula_df
    )

    def _reload_for_report() -> bool:
        load_all_data.clear()
        return True

    if page == "组合与风险分析":
        mode = st.sidebar.radio("市场序列模式", ["单序列", "自定义组合", "预设组合"], key="market_mode")
        preset_name = ""
        if mode == "预设组合" and not portfolios.empty:
            preset_name = _grouped_strategy_selectbox(strategy_df, "preset")
            row = _lookup_strategy_row(strategy_df, preset_name)
            if row is not None and row["Category"] == POLYMER_MOPJ_CATEGORY:
                l_percent = select_polymer_weight(st.sidebar, "polymer_l_percent")
                if l_percent != 50:
                    adjusted = polymer_mopj_strategies(l_percent, APP_CONFIG["excel"].get("fx_column", "USDCHY"))
                    strategy_df = pd.concat([
                        strategy_df.loc[strategy_df["Category"] != POLYMER_MOPJ_CATEGORY], adjusted
                    ], ignore_index=True)
                    recalculated = build_portfolios(merged_for_formula, adjusted)
                    portfolios = pd.concat([portfolios.drop(columns=recalculated.columns), recalculated], axis=1)
        source_key, title, series, formula, combo_frame, coverage, note, driver_strategy_row = _build_analysis_target(
            mode,
            preset_name,
            sources,
            portfolios,
            strategy_df,
            downstream_meta,
            basis_meta,
        )
        series = series.dropna()
        if series.empty:
            st.warning("当前选择没有可用样本。")
            if driver_strategy_row is not None and driver_strategy_row.get("Category") == POLYMER_MOPJ_CATEGORY:
                _render_preset_structure_section(portfolios, strategy_df, driver_strategy_row)
        else:
            _render_market_view(
                workbook_path,
                source_key,
                title,
                series,
                formula,
                note,
                combo_frame,
                coverage,
                driver_strategy_row,
                merged_for_formula,
                portfolios,
                strategy_df,
            )

            if st.checkbox("将当前分析序列用于周报", key="research_pin_advanced"):
                unit = resolve_metric_metadata(source_key, title)["unit"]
                if mode == "自定义组合":
                    unit = st.text_input("组合输出单位", value="自定义单位", key="advanced_export_unit")
                if driver_strategy_row is not None and driver_strategy_row.get("Category") == POLYMER_MOPJ_CATEGORY:
                    title = f"{polymer_mopj_label(l_percent)} {preset_name[-2:]}月"
                    unit = "元/吨"
                show_research_chart(history_chart(series, title, unit, workbook.name, series.index.max(), formula),
                                    workbook, "advanced")
        return

    render_report_page(
        "weekly" if page == "周报出图" else "daily", workbook_path, sources, portfolios, basis_formula_df,
        merged_for_formula, strategy_df, REPORT_CONFIG, _reload_for_report,
    )


def main() -> None:
    run_dashboard_app()


if __name__ == "__main__":
    main()
