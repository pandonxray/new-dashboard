# New Dashboard

`New Dashboard` is a standalone trading dashboard project extracted from the original `Excel-` workflow and tuned for daily research use.

## What it includes

- Preset combinations kept as high-frequency entry points
- Custom combination analysis, decomposition, risk, and seasonality views
- Basis and downstream profit monitoring
- Softer workspace-style UI with clearer chart annotations
- Lunar-calendar seasonality view for China-specific seasonal reading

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

## Build the Windows executable

Run:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\build_exe.ps1
```
