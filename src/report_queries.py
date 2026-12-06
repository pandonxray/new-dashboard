"""Read-only MCP results from the same templates and calculations as the report pages."""

import pandas as pd

from .chart_factory import build_move_leaderboard, move_leaderboard_groups
from .dashboard_data import merge_formula_inputs
from .monthly_research import STRUCTURE_VIEWS
from .industry_engine import NORMALIZED_NETBACK, build_propylene_profit_dashboard
from .report_pages import _chart_from_spec, _metric_series_map, _report_metric_units


def report_catalog(config, report):
    if report not in ("weekly", "daily"):
        raise ValueError("report must be weekly or daily")
    sections = []
    for section in config[report]["sections"]:
        charts = []
        for key in section["charts"]:
            spec = config["charts"][key]
            charts.append({"chart_id": key, "title": spec["title"], "type": spec["type"]})
        sections.append({"section_id": section["id"], "title": section["title"], "charts": charts})
    return {"report": report, "chart_slots": sum(len(s["charts"]) for s in sections),
            "sections": sections, "daily_movers_tool": "get_daily_movers" if report == "daily" else None}


def dated_frames(bundle, cutoff):
    frames = {**bundle.sources, "portfolios": bundle.portfolios, "basis_formula": bundle.basis_formula_df}
    if cutoff is not None:
        frames = {key: frame.loc[:cutoff] if not frame.empty else frame for key, frame in frames.items()}
    return frames


def report_chart(config, bundle, chart_id, cutoff, l_percent, structure_view, season_window=None):
    if structure_view not in STRUCTURE_VIEWS:
        raise ValueError("structure_view must be rolling or fixed")
    if chart_id not in config["charts"]:
        raise ValueError("Unknown chart_id. Use list_report_charts to find the template.")
    if not 0 <= l_percent <= 100:
        raise ValueError("l_percent must be between 0 and 100")
    spec = config["charts"][chart_id]
    frames = dated_frames(bundle, cutoff)
    # Historical downstream quality notes can refer to the most recent fallback quote.
    # Rebuild these annotations from the same dated inputs as the requested chart.
    if cutoff is not None and spec.get("source") == "downstream" and not frames["spot"].empty:
        frames["downstream"], _ = build_propylene_profit_dashboard(frames["spot"])
    frames["merged"] = merge_formula_inputs(
        frames["wind"], frames["wind_continue"], frames["manual"], frames["spot"], frames["basis_formula"]
    )
    frames["strategies"] = bundle.strategy_df
    spec = {**spec, "l_percent": l_percent, "structure_view": structure_view, "season_window": season_window or {}}
    chart = _chart_from_spec(chart_id, spec, frames, config["snapshot_offsets"], "PPT 16:9")
    result = {"chart_id": chart_id, "title": chart.title, "type": spec["type"], "status": chart.status,
              "message": chart.message, "source_series": chart.source_series, "metadata": chart.meta}
    if chart.status != "ready":
        return result
    if "tenor_order" in chart.meta:
        tenors = chart.meta["tenor_order"]
        result["snapshots"] = [
            {"period": line.meta["period"], "date": line.meta["date"], "values": dict(zip(tenors, line.y))}
            for line in chart.fig.data if line.mode == "lines+markers"
        ]
    if spec["type"] in ("seasonal", "seasonal_spread"):
        result["year_ends"] = [
            {"year": int(end["group"]), "date": end["date"], "value": end["value"]}
            for end in (chart.fig.layout.meta or {}).get("season_ends", [])
        ]
    if chart_id == "netback_spot":
        day = pd.Timestamp(chart.meta["latest_date"])
        series = frames["downstream"].get(NORMALIZED_NETBACK)
        result["same_day_netback"] = {
            "date": chart.meta["latest_date"], "unit": chart.meta["unit"],
            "original": chart.meta["latest_values"]["综合净回值"],
            "normalized": series.get(day) if series is not None else None,
        }
    return result


def daily_movers(config, bundle, cutoff, window):
    if window not in (1, 5, 20):
        raise ValueError("window must be 1, 5 or 20 valid observations")
    metrics = _metric_series_map(config, dated_frames(bundle, cutoff))
    ranking = build_move_leaderboard(metrics, window, units=_report_metric_units(config, metrics))
    groups = []
    for (unit, day, standalone), rows in move_leaderboard_groups(ranking):
        groups.append({"unit": unit, "latest_date": day, "standalone_metric": standalone or None,
                       "rows": rows.to_dict("records")})
    return {"window_observations": window, "max_rows_per_group": 12, "groups": groups}
