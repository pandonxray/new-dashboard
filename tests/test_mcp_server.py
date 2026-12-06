from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from src.utils import load_yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKBOOK_PATH = Path(os.environ.get("DASHBOARD_WORKBOOK_PATH") or load_yaml(PROJECT_ROOT / "config" / "app.yaml")["excel"]["workbook_path"])


async def _exercise_stdio_server() -> tuple[set[str], bool, bool]:
    parameters = StdioServerParameters(
        command=sys.executable,
        args=[str(PROJECT_ROOT / "mcp_server.py")],
        env={"DASHBOARD_WORKBOOK_PATH": str(WORKBOOK_PATH)},
    )
    async with stdio_client(parameters) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            tools = await session.list_tools()
            tool_names = {tool.name for tool in tools.tools}
            status = await session.call_tool("dashboard_status", {})
            powder = await session.call_tool(
                "get_pp_powder_prices",
                {"region": "山东", "grade": "045", "lookback_observations": 1},
            )
            return tool_names, bool(status.isError), bool(powder.isError)


@pytest.mark.skipif(not WORKBOOK_PATH.exists(), reason="Configured dashboard workbook is not available")
def test_stdio_server_handshake_and_real_data_calls():
    tool_names, status_error, powder_error = asyncio.run(_exercise_stdio_server())

    assert {
        "dashboard_status",
        "list_metrics",
        "get_series",
        "analyze_series",
        "compare_series",
        "get_pp_powder_prices",
        "list_report_charts",
        "get_report_chart",
        "get_daily_movers",
    }.issubset(tool_names)
    assert status_error is False
    assert powder_error is False
