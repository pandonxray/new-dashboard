import pytest
import pandas as pd

from src.chart_factory import _structure_metrics, build_curve_snapshot_chart


def test_structure_metrics_are_objective_and_use_week_comparison():
    metrics = _structure_metrics(
        ["07", "08", "09", "10"],
        [100.0, 130.0, 150.0, 120.0],
        [90.0, 110.0, 140.0, 100.0],
    )

    assert metrics["near_slope"] == 30.0
    assert metrics["m_to_m2"] == 50.0
    assert metrics["curve_high"] == "09月 150.0"
    assert metrics["curve_low"] == "07月 100.0"
    assert metrics["week_mean_change"] == pytest.approx(15.0)
    assert metrics["near_slope_week_change"] == 10.0


def test_curve_anchor_uses_family_latest_date_not_other_columns():
    frame = pd.DataFrame(
        {
            "PL07": [6000.0, 6010.0, None],
            "PL08": [6020.0, 6030.0, None],
            "unrelated": [1.0, 2.0, 3.0],
        },
        index=pd.to_datetime(["2026-07-10", "2026-07-11", "2026-08-03"]),
    )

    artifact = build_curve_snapshot_chart(
        curve_family="PL",
        tenors=[f"{month:02d}" for month in range(1, 13)],
        tenor_mode="data_latest_month",
        tenor_count=2,
        snapshot_offsets=[{"label": "最新", "days": 0}],
        frame=frame,
    )

    assert artifact.meta["structure_anchor_date"] == "2026-07-11"
    assert artifact.meta["tenor_order"] == ["07", "08"]
