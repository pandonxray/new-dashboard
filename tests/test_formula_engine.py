import pandas as pd

from src.formula_engine import evaluate_formula
from src.portfolio_engine import build_portfolios, polymer_mopj_strategies


def test_evaluate_formula_basic():
    df = pd.DataFrame({"PP": [10, 20], "PG": [2, 5]})
    df.index = pd.to_datetime(["2024-01-01", "2024-01-02"])
    series = evaluate_formula(df, "PP / PG")
    assert series.iloc[0] == 5
    assert series.iloc[1] == 4


def test_evaluate_formula_supports_date_int_switch():
    df = pd.DataFrame({"PP01": [100, 100], "FEI01": [10, 10], "USDCHY": [7, 7]})
    df.index = pd.to_datetime(["2025-03-31", "2025-04-01"])
    formula = "(DATE_INT < 20250401) * (PP01 - FEI01 * USDCHY * 1.01) + (DATE_INT >= 20250401) * (PP01 - FEI01 * USDCHY * 1.11)"
    series = evaluate_formula(df, formula)
    assert round(series.iloc[0], 4) == round(100 - 10 * 7 * 1.01, 4)
    assert round(series.iloc[1], 4) == round(100 - 10 * 7 * 1.11, 4)


def test_monthly_polymer_spread_uses_matching_legs_and_requires_only_nonzero_weights():
    dates = pd.date_range("2026-11-27", periods=3)
    data = pd.DataFrame({
        "L01": [8100, None, 8000], "PP01": [8500, 8600, 8400],
        "NAP01": [700, 710, None], "USDCHY": [7, 7, 7],
        "L12": [9000, 9000, 9000], "PP12": [9400, 9400, 9400], "NAP12": [800, 800, 800],
    }, index=dates)
    weighted = build_portfolios(data, polymer_mopj_strategies(70))
    assert len(weighted.columns) == 12
    assert weighted.at[dates[0], "L_PP_MOPJ_01"] == 3320
    assert weighted["L_PP_MOPJ_12"].eq(3520).all()
    assert weighted["L_PP_MOPJ_01"].iloc[1:].isna().all()
    assert weighted["L_PP_MOPJ_02"].isna().all()
    pure_pp = build_portfolios(data, polymer_mopj_strategies(0))
    assert pure_pp.at[dates[1], "L_PP_MOPJ_01"] == 3630
