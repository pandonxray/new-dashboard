from __future__ import annotations

import os
from pathlib import Path

from src.static_export import configure_static_export_browser


def test_configure_static_export_browser_prefers_operator_override(tmp_path: Path, monkeypatch) -> None:
    override = tmp_path / "operator" / "chrome.exe"
    override.parent.mkdir()
    override.touch()
    bundled = tmp_path / "static_browser" / "chrome-win64" / "chrome.exe"
    bundled.parent.mkdir(parents=True)
    bundled.touch()
    monkeypatch.setenv("TRADE_DASHBOARD_BROWSER_PATH", str(override))
    monkeypatch.delenv("BROWSER_PATH", raising=False)

    selected = configure_static_export_browser(tmp_path)

    assert selected == override.resolve()
    assert Path(os.environ["BROWSER_PATH"]) == override.resolve()


def test_configure_static_export_browser_uses_bundled_browser(tmp_path: Path, monkeypatch) -> None:
    bundled = tmp_path / "static_browser" / "chrome-win64" / "chrome.exe"
    bundled.parent.mkdir(parents=True)
    bundled.touch()
    monkeypatch.delenv("TRADE_DASHBOARD_BROWSER_PATH", raising=False)
    monkeypatch.delenv("BROWSER_PATH", raising=False)

    selected = configure_static_export_browser(tmp_path)

    assert selected == bundled.resolve()
    assert Path(os.environ["BROWSER_PATH"]) == bundled.resolve()


def test_configure_static_export_browser_returns_none_without_valid_browser(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("TRADE_DASHBOARD_BROWSER_PATH", str(tmp_path / "missing.exe"))
    monkeypatch.setenv("BROWSER_PATH", str(tmp_path / "also-missing.exe"))

    selected = configure_static_export_browser(tmp_path)

    assert selected is None
