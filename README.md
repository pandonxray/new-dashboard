# New Dashboard

`New Dashboard` is a standalone trading dashboard project extracted from the original `Excel-` workflow and tuned for daily research use.

## What it includes

- Preset combinations kept as high-frequency entry points
- Custom combination analysis, decomposition, risk, and seasonality views
- Basis and downstream profit monitoring
- Softer workspace-style UI with clearer chart annotations
- Lunar-calendar seasonality view for China-specific seasonal reading

The 期货结构分析 section links each product curve to a related monthly position and its fixed-delivery-month seasonality. Both curves use the same rolling-month anchor, with their own actual quote dates. It supports configurable calendar spreads, comparison dates, weekly selections and a three-panel PNG export.

## Project structure

- `src/`: dashboard app, launcher, and analysis engines
- `config/`: app and metric configuration
- `assets/`: icon assets
- `scripts/`: build and desktop shortcut scripts
- `tests/`: test files

## Run locally

Use the batch launcher:

```bat
start_dashboard.bat
```

The packaged desktop app prefers port `8511` and will automatically move to the next available local port if it is already in use.

## Report charts and data coverage

Weekly and daily charts use the same industry calculations as the market and downstream views. The loader supports both current and historical column names for Shandong soft-foam polyether and benzene, and preserves the workbook's quote-definition notes.

Horizontal exports with repeated date headers are read as independent blocks and joined by their own observation dates. Different calendars, history lengths and extra metadata rows (including PP powder frequency/update rows) do not shift quotes onto another block's dates. Shandong ammonia accepts both the current market-price name and the historical self-pickup-price name, with the original quote notes preserved.

Downstream snapshots and report charts stop at each metric's latest valid observation date. Current Shandong butanol/octanol quote names are preferred, with the historical North China fields retained as legacy fallbacks. Composite profit requires all seven core profits on the same date; epichlorohydrin remains optional and available weights are normalized. Composite profit and netback do not calculate dates with a missing required component or carry old quotes forward. Their charts identify the latest complete observation date and the missing inputs at the workbook reference date.

PNG exports and section copies exclude charts without valid data. `summary.json` reports successful, missing, and failed chart counts separately; `chart_manifest.json` retains every requested chart's status, source fields, quote notes, and coverage warnings. Seasonal chart legends sit below the plot so they do not overlap report titles.

PP powder calculations exclude Qingdao Petrochemical quotes. Profit and netback use the same-day Shandong minimum from the remaining producers; only when all such quotes are missing do they fall back to the same-day Satellite Petrochemical quote. Neither source is carried forward. Regional price tables remain regional (Satellite is not relabeled as Shandong); calculation metadata and exports disclose the fallback, including its observation date and quote.

## MCP analytics server

The project includes a read-only stdio MCP server for querying the same workbook and analytics engines used by the dashboard.

```powershell
.\.venv\Scripts\python.exe .\mcp_server.py
```

Available tools include metric discovery, time-series retrieval, single-series risk and seasonality analysis, multi-series comparison, and PP powder price queries. The server automatically reloads data when the configured workbook changes. Override the workbook for a session with the `DASHBOARD_WORKBOOK_PATH` environment variable.

For clients that do not pass environment variables, set `workbook_path` in the local-only `config/workbook.local.yaml`. Both the dashboard and MCP prefer `DASHBOARD_WORKBOOK_PATH` when provided.

The V6 report tools use the dashboard templates and the current saved workbook. They return structured data over stdio.

| Tool | Example |
| --- | --- |
| `list_report_charts` | `{"report":"weekly"}` returns sections and chart IDs. Use `daily` for the daily templates. |
| `get_report_chart` | `{"chart_id":"basket_contributions","l_percent":65}` returns the January position's weekly change and its legs. `netback_spot` includes the original and normalized netback at the same spot quotation date. |
| `get_daily_movers` | `{"window":5}` returns group rankings by unit and end date, with actual start and end dates. Valid windows are 1, 5 and 20 quoted observations. |

Both report data tools accept `as_of_date` (YYYY-MM-DD) to restrict observations in the saved workbook. `get_series` and `monthly_research` accept an optional `quote_years` list of up to ten calendar years for actual dated quotes and each year's last value. `monthly_research` also supplies up to seven dated curve snapshots. Both `monthly_research` and `get_report_chart` support `structure_view="rolling"` (M, M+1 through M+11 with the underlying delivery months) and `"fixed"` (calendar-month order). All snapshots use the same delivery-month axis. The dashboard supports viewing the two structures together and adding each to the weekly report.

Seasonal charts default to the latest five years with valid observations for the selected series. Only the latest visible actual quote carries a date and value label. The workbench and daily/weekly report templates offer custom inclusive observation dates and a recurring calendar-month window. On the MCP, use `season_start_date`, `season_end_date` and optionally `season_months` (for example `[4, 9]`) on `get_report_chart`.

To check the running process, call `dashboard_status` and look for `analytics_version` **6.2**. Reconnect a client with a cached tool list to discover the new tools.

## Build the Windows executable

Run:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\build_exe.ps1
```
