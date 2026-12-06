"""Shared seasonal sample controls for the workbench, risk charts and report templates."""

import pandas as pd
import streamlit as st


def season_controls(key, earliest, latest, *, calendar="自然年"):
    first, last = pd.Timestamp(earliest).date(), pd.Timestamp(latest).date()
    periods = {"近 5 个有价年份": 5, "近 3 个有价年份": 3, "近 10 个有价年份": 10, "全部历史": None, "自定义日期": None}
    left, right = st.columns(2)
    mode = left.selectbox("季节图时间区间", list(periods), key=f"{key}_period",
                          help=f"按有实际报价的{calendar}计数，包含最新有报价的年份。")
    months = right.select_slider("每年对比月份（公历）", options=list(range(1, 13)), value=(1, 12),
                                 format_func=lambda m: f"{m}月", key=f"{key}_months")
    window = {"years": periods[mode], "months": months}
    if mode == "自定义日期":
        dates = st.date_input("报价起止日期", value=(first, last), min_value=first, max_value=last,
                              format="YYYY-MM-DD", key=f"{key}_dates_{first}_{last}")
        if len(dates) != 2:
            st.info("请选择开始和结束两个日期。")
            return None
        window.update(start_date=dates[0], end_date=dates[1])
    return window
