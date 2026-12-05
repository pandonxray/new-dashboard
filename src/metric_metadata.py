from __future__ import annotations

import re
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

from .utils import load_yaml


def _base_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))
    return Path(__file__).resolve().parents[1]


@lru_cache(maxsize=1)
def load_metric_metadata_config() -> dict[str, Any]:
    return load_yaml(_base_dir() / "config" / "metric_metadata.yaml")


def resolve_metric_metadata(
    source: str,
    metric: str,
    *,
    label: str | None = None,
    formula: str | None = None,
) -> dict[str, Any]:
    config = load_metric_metadata_config()
    metadata = dict(config.get("source_defaults", {}).get(source, {}))
    # The same FX quote may be supplied by either market sheet.
    rule_source = "manual" if source == "wind" and metric == "USDCHY" else source
    for rule in config.get("rules", []):
        if str(rule.get("source", "")) != rule_source:
            continue
        if re.search(str(rule.get("pattern", "")), str(metric)):
            metadata.update({key: value for key, value in rule.items() if key not in {"source", "pattern"}})

    metadata.update(
        {
            "metric": str(metric),
            "label": str(label or metric),
            "formula": str(formula or metric),
            "source": source,
            "source_label": str(metadata.get("source_label", source)),
            "unit": str(metadata.get("unit", "")),
            "frequency": str(metadata.get("frequency", "未知")),
            "lag_tolerance_days": int(metadata.get("lag_tolerance_days", 3)),
        }
    )
    return metadata

