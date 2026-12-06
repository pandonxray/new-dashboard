from __future__ import annotations

import numpy as np
import pandas as pd


SEASONAL_YEAR = 2001


def _ensure_datetime_index(data: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
    if isinstance(data.index, pd.DatetimeIndex):
        return data.sort_index()

    coerced_index = pd.to_datetime(data.index, errors="coerce")
    valid_mask = ~pd.isna(coerced_index)
    cleaned = data.loc[valid_mask].copy()
    cleaned.index = pd.DatetimeIndex(coerced_index[valid_mask])
    return cleaned.sort_index()


def remove_feb29(df: pd.DataFrame) -> pd.DataFrame:
    df = _ensure_datetime_index(df)
    mask = ~((df.index.month == 2) & (df.index.day == 29))
    return df.loc[mask]


def _continuous_seasonal_index() -> pd.Index:
    return pd.date_range(f"{SEASONAL_YEAR}-01-01", f"{SEASONAL_YEAR}-12-31", freq="D").strftime("%m-%d")


def seasonal_sample(series, years=5, start_date=None, end_date=None, months=(1, 12)):
    """Apply inclusive observation dates and in-year months before counting quoted years."""
    clean = _ensure_datetime_index(series.dropna()).replace([np.inf, -np.inf], np.nan).dropna()
    if start_date is not None and end_date is not None and pd.Timestamp(start_date) > pd.Timestamp(end_date):
        raise ValueError("开始日期不能晚于结束日期")
    if not 1 <= months[0] <= months[1] <= 12:
        raise ValueError("年内月份必须在 1 至 12 月之间，且起始月不晚于结束月")
    clean = clean.loc[start_date:end_date]
    if tuple(months) != (1, 12):
        clean = clean.loc[(clean.index.month >= months[0]) & (clean.index.month <= months[1])]
    if years is not None:
        if years < 1:
            raise ValueError("年份数至少为 1")
        valid_years = clean.index.year.unique()[-years:]
        clean = clean.loc[clean.index.year.isin(valid_years)]
    return clean


def season_axis_range(anchor_year, months):
    first = pd.Timestamp(anchor_year, months[0], 1)
    last = pd.Timestamp(anchor_year, months[1], 1) + pd.offsets.MonthEnd(0)
    return [first.date().isoformat(), last.date().isoformat()]


def seasonal_matrix(series: pd.Series, years: int | None = 5, interpolate: bool = True) -> pd.DataFrame:
    s = seasonal_sample(series, years=years)
    if s.empty:
        return pd.DataFrame()

    frame = pd.DataFrame({"value": s.values}, index=s.index)
    frame["year"] = frame.index.year
    frame["doy"] = frame.index.strftime("%m-%d")
    matrix = frame.pivot(index="doy", columns="year", values="value")
    matrix = matrix.reindex(_continuous_seasonal_index())

    if interpolate:
        # Only fill gaps between known observations; keep future tail gaps empty.
        matrix = matrix.interpolate(method="linear", limit_area="inside")

    return matrix


def seasonal_stats(series: pd.Series, years: int | None = 5) -> dict[str, float | int]:
    series = _ensure_datetime_index(series.dropna())
    matrix = seasonal_matrix(series, years=years)
    if matrix.empty:
        return {"seasonal_percentile": np.nan, "seasonal_deviation": np.nan}

    latest = series
    if latest.empty:
        return {"seasonal_percentile": np.nan, "seasonal_deviation": np.nan}

    current_year = int(latest.index.max().year)
    history_matrix = matrix.drop(columns=[current_year], errors="ignore")
    today = latest.index.max().strftime("%m-%d")
    row = history_matrix.loc[today].dropna() if today in history_matrix.index else pd.Series(dtype=float)
    current = latest.iloc[-1]
    if row.empty:
        return {
            "seasonal_percentile": np.nan,
            "seasonal_deviation": np.nan,
            "history_years": int(history_matrix.shape[1]),
            "history_samples": 0,
        }

    percentile = float((row <= current).mean() * 100)
    deviation = float(current - row.mean())
    return {
        "seasonal_percentile": percentile,
        "seasonal_deviation": deviation,
        "history_years": int(history_matrix.shape[1]),
        "history_samples": int(row.shape[0]),
    }


def seasonal_percentile_band(
    series: pd.Series,
    years: int = 10,
    lower: float = 10,
    upper: float = 90,
    interpolate: bool = True,
) -> pd.DataFrame:
    matrix = seasonal_matrix(series, years=years, interpolate=interpolate)
    if matrix.empty:
        return pd.DataFrame(columns=["doy", "lower", "median", "upper"])
    band = pd.DataFrame(
        {
            "doy": matrix.index,
            "lower": matrix.quantile(lower / 100.0, axis=1),
            "median": matrix.median(axis=1),
            "upper": matrix.quantile(upper / 100.0, axis=1),
        }
    )
    return band.reset_index(drop=True)


def monthly_box_frame(series: pd.Series, years: int = 10) -> pd.DataFrame:
    s = _ensure_datetime_index(series.dropna())
    if s.empty:
        return pd.DataFrame(columns=["date", "year", "month", "value"])
    cutoff_year = s.index.max().year - years + 1
    s = s[s.index.year >= cutoff_year]
    return pd.DataFrame(
        {
            "date": s.index,
            "year": s.index.year,
            "month": s.index.month,
            "value": s.values,
        }
    )


def calendar_heatmap_frame(series: pd.Series, year: int | None = None) -> pd.DataFrame:
    s = _ensure_datetime_index(series.dropna())
    if s.empty:
        return pd.DataFrame(columns=["date", "week", "weekday", "value"])
    selected_year = int(year or s.index.max().year)
    s = s[s.index.year == selected_year]
    if s.empty:
        return pd.DataFrame(columns=["date", "week", "weekday", "value"])
    iso = s.index.isocalendar()
    return pd.DataFrame(
        {
            "date": s.index,
            "week": iso.week.astype(int).to_numpy(),
            "weekday": s.index.weekday,
            "value": s.values,
        }
    )
