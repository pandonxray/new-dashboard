import numpy as np
import pandas as pd
import pytest

from src.industry_engine import PROFIT_WEIGHTS, RAW_ALIAS_MAP
from src.weekly_research import TITLES, weekly_research_chart


ASPECT = "PPT 16:9"
DATES = pd.to_datetime(["2026-11-20", "2026-11-23", "2026-11-27", "2026-11-30"])
OPTIONAL = "环氧氯丙烷"


def _profit_frames(ech=True):
    parts = pd.DataFrame(
        {k: np.array([-30.0, -40.0, 5.0, 100.0]) + i * 15 for i, k in enumerate(PROFIT_WEIGHTS) if k != OPTIONAL},
        index=DATES,
    )
    spot = pd.DataFrame(index=DATES)
    all_parts = parts.copy()
    if ech and OPTIONAL in PROFIT_WEIGHTS:
        name = RAW_ALIAS_MAP["ech_shandong"][0]
        spot[name] = [np.nan, np.nan, 1010.0, 990.0]
        all_parts[OPTIONAL] = spot[name]
    weights = pd.Series(PROFIT_WEIGHTS).reindex(all_parts.columns)
    parts["下游综合利润"] = all_parts.mul(weights).sum(axis=1) / all_parts.notna().dot(weights)
    return {"spot": spot, "downstream": parts}


def test_profit_reconciles_when_composition_changes():
    frames = _profit_frames()
    result = weekly_research_chart("profit_contributions", frames, ASPECT)
    assert result.status == "ready"
    meta = result.meta
    assert meta["latest_date"] == "2026-11-30" and meta["reference_date"] == "2026-11-23"
    assert sum(meta["contributions"].values()) == pytest.approx(meta["total_change"])
    if OPTIONAL in PROFIT_WEIGHTS:
        assert meta["entered"] == [OPTIONAL]
        assert meta["weights_start"][OPTIONAL] == 0 < meta["weights_end"][OPTIONAL]
    frames["downstream"].loc[DATES[-1], "下游综合利润"] += 1
    invalid = weekly_research_chart("profit_contributions", frames, ASPECT)
    assert invalid.status == "missing"
    assert "复核" in invalid.message


def _market_frames():
    series = {}
    for idx, m in enumerate(("01", "05", "09")):
        series["PP" + m] = np.array([8000.0, 8090.0, 8220.0, 8550.0]) + 100 * idx
        series["L" + m] = np.array([7500.0, 7650.0, 7700.0, 8400.0]) + 60 * idx
        series["PL" + m] = np.array([7800.0, 8100.0, 7900.0, 8050.0]) - 210 * idx
        series["NAP" + m] = np.array([505.0, 490.0, 552.0, 559.0]) + 8 * idx
        series["LPG" + m] = np.array([4920.0, 4930.0, 4990.0, 5000.0]) + 25 * idx
    series["USDCHY"] = [7.31, 7.25, 7.22, 7.13]
    raw = pd.DataFrame(series, index=DATES)
    folios = pd.DataFrame({f"Domestic_PDH_{m}": raw[f"PP{m}"] - 1.18 * raw[f"LPG{m}"] for m in ("01", "05", "09")})
    return {"wind": raw.filter(regex="^(L|PP|PL)[0-9]"), "portfolios": folios, "merged": raw}


@pytest.mark.parametrize("weight", [0, 31, 50, 100])
def test_basket_weights_zero_legs_and_driver_closure(weight):
    frames = _market_frames()
    if weight == 100:
        frames["merged"] = frames["merged"].drop(columns=["PP01"])
    if weight == 0:
        frames["merged"] = frames["merged"].drop(columns=["L01"])
    raw = frames["merged"]
    result = weekly_research_chart("basket_contributions", frames, ASPECT, weight)
    assert result.status == "ready"
    p = raw.PP01 if weight < 100 else 0
    l = raw.L01 if weight > 0 else 0
    expected = weight / 100 * l + (1 - weight / 100) * p - raw.NAP01 * raw.USDCHY
    meta = result.meta
    assert meta["end_value"] == pytest.approx(expected.iloc[-1])
    assert sum(meta["contributions"].values()) == pytest.approx(expected.iloc[-1] - expected.iloc[1])
    assert meta["reference_date"] == "2026-11-23"
    assert ("L01" in meta["contributions"]) == bool(weight)
    assert ("PP01" in meta["contributions"]) == (weight < 100)
    fx_effect = -(raw.USDCHY.iloc[-1] - raw.USDCHY.iloc[1]) * (raw.NAP01.iloc[-1] + raw.NAP01.iloc[1]) / 2
    assert meta["contributions"]["美元兑人民币"] == pytest.approx(fx_effect)


def test_position_grid_same_date_and_no_stale_legs():
    frames = _market_frames()
    frames["wind"].loc[DATES[-1], "L01"] = np.nan
    result = weekly_research_chart("position_monitor", frames, ASPECT, 31)
    assert result.status == "ready"
    assert len(result.meta["rows"]) == 9
    by = {(r["position"], r["month"]): r for r in result.meta["rows"]}
    assert np.isnan(by["L−PP", "01"]["current"])
    assert "L−PP 01月" in result.meta["quality_warning"]
    assert by["内盘 PDH", "01"]["current"] == pytest.approx(8550 - 1.18 * 5000)
    assert by["L+PP-MOPJ(L31%+P69%)", "01"]["current"] == pytest.approx(0.31 * 8400 + 0.69 * 8550 - 559 * 7.13)


def test_matched_months_share_asof_with_short_history_and_missing_row():
    frames = _market_frames()
    frames["wind"].loc[DATES[-1], "PL05"] = np.nan
    result = weekly_research_chart("matched_calendar_spreads", frames, ASPECT)
    assert result.status == "ready"
    rows = {r["label"]: r for r in result.meta["rows"]}
    assert rows["01−05　PP"]["current"] == pytest.approx(-100)
    assert np.isnan(rows["01−05　PL"]["current"])
    assert np.isnan(rows["01−05　PP"]["q10"])
    assert rows["01−05　PL"]["observations"] == 3


def test_historical_band_excludes_latest_spread():
    dates = pd.bdate_range("2026-10-01", periods=21)
    history = np.arange(20, dtype=float)
    wind = pd.DataFrame({"PP01": [*history, 1000.0], "PP05": 0.0}, index=dates)
    result = weekly_research_chart("matched_calendar_spreads", {"wind": wind}, ASPECT)
    row = result.meta["rows"][0]
    assert row["current"] == 1000.0 and row["observations"] == 20
    assert row["q90"] == pytest.approx(np.quantile(history, 0.9))


def test_regional_and_netback_latest_require_simultaneous_prices():
    fields = ["PL_basis_shandong", "PL_basis_nea", "PL_basis_sea", "PP_basis_north_china", "PP_basis_east_china"]
    basis = pd.DataFrame({key: np.arange(4) + 10 * i for i, key in enumerate(fields)}, index=DATES)
    basis.loc[DATES[-1], fields[1]] = np.nan
    frames = {
        "basis": basis,
        "downstream": pd.DataFrame({"综合净回值": [6000.0, 6500.0, 6800.0, 6790.0]}, index=DATES),
        "spot": pd.DataFrame({RAW_ALIAS_MAP["propylene_shandong"][0]: [6700.0, 6800.0, 6870.0, np.nan]}, index=DATES),
    }
    regional = weekly_research_chart("regional_basis", frames, ASPECT)
    netback = weekly_research_chart("netback_spot", frames, ASPECT)
    assert regional.status == netback.status == "ready"
    assert regional.meta["latest_date"] == netback.meta["latest_date"] == "2026-11-27"
    assert netback.meta["latest_values"]["净回值减现货"] == -70
    assert len(regional.meta["latest_values"]) == 5
    # Kaleido's image serializer accepts ISO strings for individual endpoint markers.
    assert all(isinstance(trace.x[0], str) for trace in netback.fig.data if trace.mode == "markers")


@pytest.mark.parametrize("kind", TITLES.keys())
def test_missing_source_yields_unexportable_artifact(kind):
    artifact = weekly_research_chart(kind, {}, ASPECT)
    assert artifact.status == "missing" and artifact.message
    assert not artifact.fig.data
