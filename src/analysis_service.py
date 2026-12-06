from __future__ import annotations

import math
import threading
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .dashboard_data import DashboardDataBundle, SOURCE_LABELS, load_dashboard_data, series_groups
from .metric_metadata import resolve_metric_metadata
from .portfolio_engine import POLYMER_MOPJ_CATEGORY, polymer_mopj_strategies
from .monthly_research import L_MINUS_PP, STRUCTURE_VIEWS, delivery_axis, curve_snapshots, market_families, market_months, month_spread, position_months
from .risk_engine import summarize_risk_metrics
from .seasonal_engine import seasonal_stats
from .utils import default_workbook_path, load_yaml


def _json_safe(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (pd.Timestamp, datetime, date)):
        return pd.Timestamp(value).isoformat()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return None if not math.isfinite(number) else number
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _annual_quotes(series, years):
    if not 1 <= len(set(years)) <= 10 or any(not 1 <= year <= 9999 for year in years):
        raise ValueError("quote_years must specify 1 to 10 distinct calendar years")
    result = []
    for year in sorted(set(years), reverse=True):
        part = series.loc[series.index.year == year].dropna()
        result.append({
            "year": year, "count": len(part),
            "last_quote_date": part.index[-1].date().isoformat() if len(part) else None,
            "last_value": part.iloc[-1] if len(part) else None,
            "dates": part.index.strftime("%Y-%m-%d").tolist(), "values": part.tolist(),
        })
    return result


class DashboardAnalysisService:
    """Read-only access to dashboard data with workbook-mtime based caching."""

    def __init__(
        self,
        project_root: str | Path | None = None,
        workbook_path: str | Path | None = None,
    ) -> None:
        self.project_root = Path(project_root or Path(__file__).resolve().parents[1])
        self.app_config = load_yaml(self.project_root / "config" / "app.yaml")
        self.workbook_path = Path(workbook_path or default_workbook_path(self.app_config, self.project_root))
        self._bundle: DashboardDataBundle | None = None
        self._workbook_mtime_ns: int | None = None
        self._loaded_at: datetime | None = None
        self._lock = threading.RLock()
        self.report_config = load_yaml(self.project_root / "config" / "report_charts.yaml")

    def _workbook_stamp(self) -> int:
        if not self.workbook_path.exists():
            raise FileNotFoundError(f"Dashboard workbook not found: {self.workbook_path}")
        return self.workbook_path.stat().st_mtime_ns

    def _ensure_loaded(self, force: bool = False) -> DashboardDataBundle:
        with self._lock:
            stamp = self._workbook_stamp()
            if force or self._bundle is None or stamp != self._workbook_mtime_ns:
                self._bundle = load_dashboard_data(self.workbook_path, self.app_config, self.project_root)
                self._workbook_mtime_ns = stamp
                self._loaded_at = datetime.now(timezone.utc)
            return self._bundle

    @staticmethod
    def _parse_date(value: str | None, field_name: str) -> pd.Timestamp | None:
        if value is None or not str(value).strip():
            return None
        parsed = pd.to_datetime(value, errors="coerce")
        if pd.isna(parsed):
            raise ValueError(f"Invalid {field_name}: {value}. Use YYYY-MM-DD.")
        return pd.Timestamp(parsed)

    def _metadata_maps(self, bundle: DashboardDataBundle) -> dict[str, dict[str, dict[str, Any]]]:
        maps: dict[str, dict[str, dict[str, Any]]] = {"basis": {}, "downstream": {}}
        if not bundle.basis_meta.empty:
            maps["basis"] = {
                str(row["metric"]): row.to_dict()
                for _, row in bundle.basis_meta.iterrows()
            }
        if not bundle.downstream_meta.empty:
            maps["downstream"] = {
                str(row["metric"]): row.to_dict()
                for _, row in bundle.downstream_meta.iterrows()
            }
        return maps

    def _catalog(self, bundle: DashboardDataBundle) -> list[dict[str, Any]]:
        metadata_maps = self._metadata_maps(bundle)
        rows: list[dict[str, Any]] = []
        for source, frame in bundle.sources.items():
            groups = series_groups(source, frame.columns.tolist(), bundle.downstream_meta)
            category_by_metric = {
                metric: category
                for category, metrics in groups.items()
                for metric in metrics
            }
            for metric in frame.columns:
                metric_name = str(metric)
                extra = metadata_maps.get(source, {}).get(metric_name, {})
                metadata = resolve_metric_metadata(
                    source,
                    metric_name,
                    label=str(extra.get("label") or metric_name),
                    formula=str(extra.get("formula") or metric_name),
                )
                if source in bundle.sources:
                    metadata["unit"] = bundle.sources[source].attrs.get("column_units", {}).get(metric_name, metadata["unit"])
                clean = pd.to_numeric(frame[metric], errors="coerce").dropna()
                rows.append(
                    {
                        "metric_id": f"{source}:{metric_name}",
                        "source": source,
                        "source_label": SOURCE_LABELS.get(source, source),
                        "category": category_by_metric.get(metric_name, "其他"),
                        "metric": metric_name,
                        "label": metadata["label"],
                        "unit": metadata["unit"],
                        "frequency": metadata["frequency"],
                        "risk_basis": metadata.get("risk_basis"),
                        "formula": metadata["formula"],
                        "note": str(extra.get("note") or ""),
                        "observations": int(len(clean)),
                        "start_date": clean.index.min() if not clean.empty else None,
                        "latest_date": clean.index.max() if not clean.empty else None,
                        "latest_value": clean.iloc[-1] if not clean.empty else None,
                    }
                )
        source_order = {source: index for index, source in enumerate(SOURCE_LABELS)}
        rows.sort(key=lambda row: (source_order.get(row["source"], 99), row["category"], row["metric"]))
        return rows

    def _resolve_metric(
        self,
        metric: str,
        source: str | None = None,
    ) -> tuple[DashboardDataBundle, str, str, pd.Series, dict[str, Any]]:
        bundle = self._ensure_loaded()
        requested = str(metric).strip()
        if not requested:
            raise ValueError("metric is required")
        if source is None and ":" in requested:
            possible_source, possible_metric = requested.split(":", 1)
            if possible_source in bundle.sources:
                source, requested = possible_source, possible_metric
        if source is not None and source not in bundle.sources:
            raise ValueError(f"Unknown source '{source}'. Available: {', '.join(bundle.sources)}")

        catalog = self._catalog(bundle)
        candidates = [row for row in catalog if source is None or row["source"] == source]
        exact = [row for row in candidates if row["metric"] == requested or row["metric_id"] == requested]
        if len(exact) == 1:
            match = exact[0]
        else:
            needle = requested.casefold()
            partial = [
                row
                for row in candidates
                if needle in row["metric"].casefold() or needle in str(row["label"]).casefold()
            ]
            if len(partial) != 1:
                suggestions = [row["metric_id"] for row in partial[:10]]
                if not suggestions:
                    raise ValueError(f"Metric not found: {requested}. Use list_metrics to search the catalog.")
                raise ValueError(
                    f"Metric is ambiguous: {requested}. Use one exact metric_id. Candidates: {', '.join(suggestions)}"
                )
            match = partial[0]

        resolved_source = str(match["source"])
        resolved_metric = str(match["metric"])
        series = pd.to_numeric(bundle.sources[resolved_source][resolved_metric], errors="coerce").sort_index()
        return bundle, resolved_source, resolved_metric, series, match

    @staticmethod
    def _filter_series(
        series: pd.Series,
        start_date: pd.Timestamp | None,
        end_date: pd.Timestamp | None,
    ) -> pd.Series:
        result = series
        if start_date is not None:
            result = result.loc[result.index >= start_date]
        if end_date is not None:
            result = result.loc[result.index <= end_date]
        return result

    @staticmethod
    def _snapshot(series: pd.Series) -> dict[str, Any]:
        clean = series.dropna()
        if clean.empty:
            return {
                "observations": 0,
                "start_date": None,
                "latest_date": None,
                "latest_value": None,
                "changes": {},
            }
        changes: dict[str, Any] = {}
        for periods in (1, 5, 20, 60):
            if len(clean) <= periods:
                continue
            current = float(clean.iloc[-1])
            previous = float(clean.iloc[-1 - periods])
            changes[f"{periods}obs"] = {
                "absolute": current - previous,
                "percent": None if previous == 0 else (current / previous - 1.0),
            }
        return {
            "observations": int(len(clean)),
            "start_date": clean.index.min(),
            "latest_date": clean.index.max(),
            "latest_value": clean.iloc[-1],
            "changes": changes,
        }

    def status(self) -> dict[str, Any]:
        bundle = self._ensure_loaded()
        source_summary: dict[str, Any] = {}
        for source, frame in bundle.sources.items():
            valid_dates = frame.dropna(how="all").index
            source_summary[source] = {
                "label": SOURCE_LABELS.get(source, source),
                "metrics": int(len(frame.columns)),
                "rows": int(len(frame)),
                "start_date": valid_dates.min() if len(valid_dates) else None,
                "latest_date": valid_dates.max() if len(valid_dates) else None,
            }
        return _json_safe(
            {
                "service": "new-dashboard-mcp",
                "mode": "read-only",
                "analytics_version": "6.2",
                "workbook_path": str(self.workbook_path),
                "workbook_modified_at": datetime.fromtimestamp(
                    self._workbook_stamp() / 1_000_000_000,
                    tz=timezone.utc,
                ),
                "loaded_at": self._loaded_at,
                "sources": source_summary,
            }
        )

    def reload(self) -> dict[str, Any]:
        self._ensure_loaded(force=True)
        return self.status()

    def list_metrics(
        self,
        source: str | None = None,
        category: str | None = None,
        search: str | None = None,
        limit: int = 200,
    ) -> dict[str, Any]:
        bundle = self._ensure_loaded()
        if source is not None and source not in bundle.sources:
            raise ValueError(f"Unknown source '{source}'. Available: {', '.join(bundle.sources)}")
        rows = self._catalog(bundle)
        if source:
            rows = [row for row in rows if row["source"] == source]
        if category:
            rows = [row for row in rows if row["category"] == category]
        if search:
            needle = search.casefold()
            rows = [
                row
                for row in rows
                if needle in row["metric"].casefold()
                or needle in str(row["label"]).casefold()
                or needle in row["category"].casefold()
            ]
        bounded_limit = max(1, min(int(limit), 500))
        return _json_safe(
            {
                "matched": len(rows),
                "returned": min(len(rows), bounded_limit),
                "truncated": len(rows) > bounded_limit,
                "metrics": rows[:bounded_limit],
            }
        )

    def get_series(
        self,
        metric: str,
        source: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        limit: int = 500,
        quote_years: list[int] | None = None,
    ) -> dict[str, Any]:
        _, resolved_source, resolved_metric, series, metadata = self._resolve_metric(metric, source)
        filtered = self._filter_series(
            series,
            self._parse_date(start_date, "start_date"),
            self._parse_date(end_date, "end_date"),
        ).dropna()
        bounded_limit = max(1, min(int(limit), 2000))
        returned = filtered.tail(bounded_limit)
        # Scope catalog observation fields to the requested interval too.
        if start_date or end_date:
            snapshot = self._snapshot(filtered)
            metadata = {**metadata, **{k: snapshot[k] for k in ("observations", "start_date", "latest_date", "latest_value")}}
        return _json_safe(
            {
                "metric_id": f"{resolved_source}:{resolved_metric}",
                "metadata": metadata,
                "summary": self._snapshot(filtered),
                **({"annual_quotes": _annual_quotes(filtered, quote_years)} if quote_years is not None else {}),
                "total_observations": int(len(filtered)),
                "returned_observations": int(len(returned)),
                "truncated": len(filtered) > len(returned),
                "observations": [
                    {"date": index, "value": value}
                    for index, value in returned.items()
                ],
            }
        )

    def analyze_series(
        self,
        metric: str,
        source: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        lookback_observations: int = 1250,
        seasonal_years: int = 5,
    ) -> dict[str, Any]:
        _, resolved_source, resolved_metric, series, metadata = self._resolve_metric(metric, source)
        filtered = self._filter_series(
            series,
            self._parse_date(start_date, "start_date"),
            self._parse_date(end_date, "end_date"),
        ).dropna()
        bounded_lookback = max(60, min(int(lookback_observations), 10000))
        sample = filtered.tail(bounded_lookback)
        risk_basis = resolve_metric_metadata(resolved_source, resolved_metric).get("risk_basis")
        risk = summarize_risk_metrics(sample, {"return_basis": risk_basis})
        try:
            seasonality = seasonal_stats(sample, years=max(3, min(int(seasonal_years), 15)))
        except Exception as exc:
            seasonality = {"available": False, "reason": str(exc)}
        return _json_safe(
            {
                "metric_id": f"{resolved_source}:{resolved_metric}",
                "metadata": metadata,
                "sample": self._snapshot(sample),
                "risk": risk,
                "seasonality": seasonality,
            }
        )

    def compare_series(
        self,
        metrics: list[str],
        start_date: str | None = None,
        end_date: str | None = None,
        lookback_observations: int = 500,
    ) -> dict[str, Any]:
        if not 2 <= len(metrics) <= 10:
            raise ValueError("metrics must contain between 2 and 10 metric names or metric_ids")
        start = self._parse_date(start_date, "start_date")
        end = self._parse_date(end_date, "end_date")
        resolved: list[tuple[str, pd.Series, dict[str, Any]]] = []
        seen: set[str] = set()
        for requested in metrics:
            _, source, metric, series, metadata = self._resolve_metric(requested)
            metric_id = f"{source}:{metric}"
            if metric_id in seen:
                continue
            seen.add(metric_id)
            resolved.append((metric_id, self._filter_series(series, start, end), metadata))
        if len(resolved) < 2:
            raise ValueError("At least two distinct metrics are required")

        frame = pd.concat([series.rename(metric_id) for metric_id, series, _ in resolved], axis=1).sort_index()
        bounded_lookback = max(20, min(int(lookback_observations), 5000))
        frame = frame.tail(bounded_lookback)
        transformed = pd.DataFrame(index=frame.index)
        return_basis: dict[str, str] = {}
        for column, _, metadata in resolved:
            clean = frame[column].dropna()
            if metadata["risk_basis"] != "diff" and not clean.empty and (clean > 0).all():
                transformed[column] = frame[column].pct_change(fill_method=None)
                return_basis[column] = "pct_change"
            else:
                transformed[column] = frame[column].diff()
                return_basis[column] = "difference"

        return _json_safe(
            {
                "metrics": [
                    {
                        "metric_id": metric_id,
                        "metadata": metadata,
                        "snapshot": self._snapshot(frame[metric_id]),
                    }
                    for metric_id, _, metadata in resolved
                ],
                "aligned_rows": int(len(frame.dropna(how="all"))),
                "return_basis": return_basis,
                "level_correlation": frame.corr(min_periods=3).to_dict(),
                "change_correlation": transformed.corr(min_periods=3).to_dict(),
            }
        )

    def get_polymer_mopj_curve(self, l_percent: int = 50, as_of_date: str | None = None) -> dict[str, Any]:
        bundle = self._ensure_loaded()
        fx = self.app_config["excel"].get("fx_column", "USDCHY")
        strategies = polymer_mopj_strategies(l_percent, fx)
        curve, _, _ = position_months(bundle.sources, bundle.portfolios, bundle.strategy_df,
                                      POLYMER_MOPJ_CATEGORY, l_percent, fx)
        curve = curve.rename(columns={row.StrategyName[-2:]: row.StrategyName for row in strategies.itertuples()})
        end = self._parse_date(as_of_date, "as_of_date")
        if end is not None:
            curve = curve.loc[curve.index <= end]
        valid = curve.dropna(how="all")
        latest = valid.index.max() if not valid.empty else None
        values = valid.iloc[-1] if latest is not None else pd.Series(dtype=float)
        return _json_safe({
            "workbook_path": str(self.workbook_path),
            "workbook_modified_at": datetime.fromtimestamp(self._workbook_mtime_ns / 1e9, tz=timezone.utc),
            "observation_date": latest, "as_of_date": as_of_date,
            "l_percent": l_percent, "pp_percent": 100 - l_percent, "unit": "元/吨", "frequency": "工作日",
            "missing_months": [name[-2:] for name in strategies["StrategyName"] if pd.isna(values.get(name))],
            "months": [
                {"month": row.StrategyName[-2:], "value": values.get(row.StrategyName), "formula": row.Formula}
                for row in strategies.itertuples()
            ],
        })

    def monthly_research(self, family=None, group="market", first_month="01", second_month=None,
                         l_percent=50, as_of_date=None, limit=120, quote_years=None, structure_view="rolling"):
        if structure_view not in STRUCTURE_VIEWS:
            raise ValueError("structure_view must be rolling or fixed")
        bundle = self._ensure_loaded()
        families = market_families(bundle.sources)
        positions = list(dict.fromkeys([L_MINUS_PP, *bundle.strategy_df.get("Category", pd.Series(dtype=str)).dropna()]))
        if group not in ("market", "position"):
            raise ValueError("group must be market or position")
        choices = [name for _, name in families] if group == "market" else positions
        if group == "position" and family == "聚烯烃篮子 − MOPJ":
            family = POLYMER_MOPJ_CATEGORY
        if family is None:
            return {"group": group, "families": choices}
        if family not in choices or not 1 <= limit <= 5000:
            raise ValueError("Unknown family or limit outside 1–5000")
        if group == "market":
            source = next(key for key, name in families if name == family)
            frame = market_months(bundle.sources, source, family)
            unit = resolve_metric_metadata(source, family + frame.columns[0])["unit"]
            formulas = {m: family + m for m in frame}
        else:
            frame, unit, formulas = position_months(bundle.sources, bundle.portfolios, bundle.strategy_df,
                family, l_percent, self.app_config["excel"].get("fx_column", "USDCHY"))
        if first_month not in frame:
            raise ValueError(f"Available months: {list(frame.columns)}")
        series = frame[first_month] if second_month is None else month_spread(frame, first_month, second_month)
        cutoff = self._parse_date(as_of_date, "as_of_date")
        if cutoff is None:
            cutoff = pd.Timestamp.today().normalize()
        series = series.loc[:cutoff].dropna()
        samples = curve_snapshots(frame, cutoff)
        axis = delivery_axis(frame.columns, samples["最新"][0], structure_view) if samples else []
        curves = []
        for label, (day, row) in samples.items():
            row = row.reindex([item["month"] for item in axis])
            curves.append({"period": label, "date": day, "values": row.to_dict(),
                           "change_to_latest": (samples["最新"][1].reindex(row.index) - row).to_dict()})
        formula = formulas[first_month] if second_month is None else f"({formulas[first_month]}) − ({formulas[second_month]})"
        return _json_safe({"family": family, "formula": formula, "unit": unit, "frequency": "工作日",
                           "workbook_path": str(self.workbook_path), "as_of_date": cutoff,
                           "workbook_modified_at": datetime.fromtimestamp(self._workbook_mtime_ns / 1e9, tz=timezone.utc),
                           "last_observation": series.index.max() if not series.empty else None,
                           "history": [{"date": d, "value": v} for d, v in series.tail(limit).items()],
                           **({"annual_quotes": _annual_quotes(series, quote_years)} if quote_years is not None else {}),
                           "months": list(frame), "curves": curves, "monthly_axis": axis, "structure_view": structure_view})

    def list_report_charts(self, report="weekly"):
        from .report_queries import report_catalog
        return report_catalog(self.report_config, report)

    def _report_provenance(self, cutoff):
        return {
            "workbook_path": str(self.workbook_path),
            "workbook_modified_at": datetime.fromtimestamp(self._workbook_mtime_ns / 1e9, tz=timezone.utc),
            "as_of_date": cutoff.date().isoformat() if cutoff is not None else None,
        }

    def get_report_chart(self, chart_id, l_percent=50, as_of_date=None, structure_view="rolling",
                         season_start_date=None, season_end_date=None, season_months=None):
        from .report_queries import report_chart
        cutoff = self._parse_date(as_of_date, "as_of_date")
        start = self._parse_date(season_start_date, "season_start_date")
        end = self._parse_date(season_end_date, "season_end_date")
        if start is not None and end is not None and start > end:
            raise ValueError("season_start_date must be on or before season_end_date")
        months = (1, 12) if season_months is None else season_months
        if len(months) != 2 or not 1 <= months[0] <= months[1] <= 12:
            raise ValueError("season_months must be an inclusive month pair from 1 to 12")
        window = {"years": 5 if start is None and end is None else None, "start_date": start, "end_date": end, "months": months}
        with self._lock:
            result = report_chart(self.report_config, self._ensure_loaded(), chart_id, cutoff, l_percent, structure_view, window)
            return _json_safe({**self._report_provenance(cutoff), **result})

    def get_daily_movers(self, window=1, as_of_date=None):
        from .report_queries import daily_movers
        cutoff = self._parse_date(as_of_date, "as_of_date")
        with self._lock:
            result = daily_movers(self.report_config, self._ensure_loaded(), cutoff, window)
            return _json_safe({**self._report_provenance(cutoff), **result})

    def get_pp_powder_prices(
        self,
        region: str | None = None,
        grade: str | None = None,
        as_of_date: str | None = None,
        lookback_observations: int = 30,
    ) -> dict[str, Any]:
        bundle = self._ensure_loaded()
        if region not in {None, "山东", "华东"}:
            raise ValueError("region must be 山东, 华东, or omitted")
        normalized_grade = str(grade).strip() if grade is not None else None
        if normalized_grade == "045":
            normalized_grade = "45"

        frame = bundle.sources["downstream"]
        metrics = [column for column in frame.columns if str(column).startswith("PP粉料价格 · ")]
        if region:
            metrics = [metric for metric in metrics if f"· {region} ·" in metric]
        if normalized_grade:
            metrics = [metric for metric in metrics if metric.endswith(f"牌号{normalized_grade}")]
        if not metrics:
            detail = f"region={region or '全部'}, grade={normalized_grade or '全部'}"
            raise ValueError(f"No PP powder price metrics found for {detail}")

        selected = frame[metrics].sort_index()
        as_of = self._parse_date(as_of_date, "as_of_date")
        if as_of is not None:
            selected = selected.loc[selected.index <= as_of]
        selected = selected.dropna(how="all")
        bounded_lookback = max(1, min(int(lookback_observations), 500))
        returned = selected.tail(bounded_lookback)
        metadata_map = self._metadata_maps(bundle)["downstream"]
        latest = {
            metric: self._snapshot(selected[metric])
            for metric in metrics
        }
        return _json_safe(
            {
                "region": region or "全部",
                "grade": normalized_grade or "全部",
                "as_of_date": as_of,
                "metrics": [
                    {
                        "metric_id": f"downstream:{metric}",
                        "metric": metric,
                        "formula": str(metadata_map.get(metric, {}).get("formula") or metric),
                        "note": str(metadata_map.get(metric, {}).get("note") or ""),
                        "latest": latest[metric],
                    }
                    for metric in metrics
                ],
                "observations": [
                    {
                        "date": index,
                        "values": {metric: row[metric] for metric in metrics},
                    }
                    for index, row in returned.iterrows()
                ],
            }
        )
