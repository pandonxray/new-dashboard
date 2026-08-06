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
