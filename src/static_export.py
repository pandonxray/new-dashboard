from __future__ import annotations

import os
import sys
from pathlib import Path


_BROWSER_ENV = "BROWSER_PATH"
_APP_BROWSER_ENV = "TRADE_DASHBOARD_BROWSER_PATH"


def _default_base_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
    return Path(__file__).resolve().parents[1]


def _browser_candidates(base_dir: Path) -> tuple[Path, ...]:
    return (
        base_dir / "static_browser" / "chrome-win64" / "chrome.exe",
        base_dir / ".build-cache" / "chrome-for-testing" / "chrome-win64" / "chrome.exe",
    )


def configure_static_export_browser(base_dir: str | Path | None = None) -> Path | None:
    """Point Kaleido at the dashboard's known-good Chromium executable."""

    for env_name in (_APP_BROWSER_ENV, _BROWSER_ENV):
        configured = os.environ.get(env_name, "").strip().strip('"')
        if configured:
            candidate = Path(configured).expanduser()
            if candidate.is_file():
                resolved = candidate.resolve()
                os.environ[_BROWSER_ENV] = str(resolved)
                return resolved

    root = Path(base_dir).resolve() if base_dir is not None else _default_base_dir()
    for candidate in _browser_candidates(root):
        if candidate.is_file():
            resolved = candidate.resolve()
            os.environ[_BROWSER_ENV] = str(resolved)
            return resolved
    return None
