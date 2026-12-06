import pandas as pd

from src.seasonal_engine import remove_feb29, seasonal_matrix, seasonal_stats


def test_remove_feb29():
    idx = pd.to_datetime(["2024-02-28", "2024-02-29", "2024-03-01"])
    df = pd.DataFrame({"x": [1, 2, 3]}, index=idx)
    out = remove_feb29(df)
    assert len(out) == 2


def test_seasonal_matrix_is_continuous_after_reindex():
    idx = pd.to_datetime(["2024-01-01", "2024-01-03", "2025-01-01", "2025-01-03"])
    series = pd.Series([1.0, 3.0, 2.0, 4.0], index=idx)
    matrix = seasonal_matrix(series, years=2, interpolate=True)
    assert "01-02" in matrix.index
    assert matrix.loc["01-02"].notna().all()


def test_seasonal_matrix_does_not_fill_future_tail():
    idx = pd.to_datetime(["2026-01-01", "2026-01-02"])
    series = pd.Series([10.0, 11.0], index=idx)
    matrix = seasonal_matrix(series, years=1, interpolate=True)
    assert pd.isna(matrix.loc["01-05", 2026])


def test_seasonal_matrix_accepts_string_index():
    series = pd.Series(
        [1.0, 3.0, 2.0, 4.0],
        index=["2024-01-01", "2024-01-03", "2025-01-01", "2025-01-03"],
    )
    matrix = seasonal_matrix(series, years=2, interpolate=True)
    assert "01-02" in matrix.index
    assert matrix.loc["01-02"].notna().all()


def test_remove_feb29_accepts_non_datetime_index():
    df = pd.DataFrame(
        {"x": [1, 2, 3]},
        index=["2024-02-28", "2024-02-29", "2024-03-01"],
    )
    out = remove_feb29(df)
    assert len(out) == 2


def test_seasonal_stats_excludes_current_year_from_history():
    index = pd.to_datetime(["2024-07-10", "2025-07-10", "2026-07-10"])
    series = pd.Series([10.0, 20.0, 100.0], index=index)

    stats = seasonal_stats(series, years=5)

    assert stats["seasonal_percentile"] == 100.0
    assert stats["seasonal_deviation"] == 85.0
    assert stats["history_years"] == 2
    assert stats["history_samples"] == 2


def test_choose_quoted_years_after_date_and_month_filters():
    from src.seasonal_engine import seasonal_sample

    days = pd.to_datetime(["2015-05-01", "2017-05-01", "2019-05-01", "2020-05-01",
                           "2021-01-04", "2023-05-01", "2025-05-01", "2026-05-01"])
    series = pd.Series([1, 2, 3, 4, 5, 6, 7, None], index=days)
    selected = seasonal_sample(series, months=(5, 5))
    assert selected.index.year.tolist() == [2017, 2019, 2020, 2023, 2025]
    custom = seasonal_sample(series, None, "2019-05-01", "2023-05-01", (5, 5))
    assert custom.tolist() == [3, 4, 6]
    matrix = seasonal_matrix(series, years=5, interpolate=False)
    assert matrix.columns.tolist() == [2019, 2020, 2021, 2023, 2025]
