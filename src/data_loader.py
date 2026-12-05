from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable

import pandas as pd

logger = logging.getLogger(__name__)
MISSING_MARKERS = {"", "NA", "N/A", "NULL", "NONE", "NAN", "#N/A"}


def _flatten_columns(columns: pd.Index, column_name_row: int) -> list[str]:
    if not isinstance(columns, pd.MultiIndex):
        return [str(col).strip() for col in columns]

    flattened: list[str] = []
    for col in columns:
        parts = [str(part).strip() for part in col]
        selected = parts[column_name_row].strip()
        if selected.startswith("Unnamed:"):
            selected = ""
        flattened.append(selected)
    return flattened


def _make_unique_columns(columns: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    unique: list[str] = []
    for raw_name in columns:
        name = str(raw_name).strip()
        count = seen.get(name, 0) + 1
        seen[name] = count
        unique.append(name if count == 1 else f"{name}__{count}")
    return unique


def _base_column_name(name: str) -> str:
    if "__" not in name:
        return name
    return name.split("__", 1)[0]


def _coerce_excel_dates(values: pd.Series) -> pd.Series:
    cleaned = values.astype("object").where(~values.isna(), None)
    cleaned = cleaned.map(lambda x: None if isinstance(x, str) and x.strip().upper() in MISSING_MARKERS else x)
    values = pd.Series(cleaned, index=values.index)
    numeric = pd.to_numeric(values, errors="coerce")
    parsed = pd.to_datetime(values, errors="coerce")
    excel_serials = numeric.notna() & numeric.between(20000, 60000)
    if excel_serials.any():
        parsed.loc[excel_serials] = pd.to_datetime(
            numeric.loc[excel_serials],
            unit="D",
            origin="1899-12-30",
            errors="coerce",
        )
    return parsed


def _looks_like_duplicate_date_column(values: pd.Series, reference_dates: pd.Series) -> bool:
    parsed = _coerce_excel_dates(values)
    comparable = parsed.notna() & reference_dates.notna()
    if not comparable.any():
        return False
    return bool((parsed.loc[comparable] == reference_dates.loc[comparable]).mean() >= 0.95)


def load_timeseries_from_excel(
    workbook_path: str | Path,
    data_sheet: str,
    date_column: str = "Date",
    header_rows: int | Iterable[int] = 0,
    column_name_row: int = 0,
) -> pd.DataFrame:
    try:
        df = pd.read_excel(workbook_path, sheet_name=data_sheet, header=header_rows)
    except Exception as exc:
        logger.exception("Failed to read Excel data: %s", exc)
        raise

    df = df.replace(r"^\s*$", pd.NA, regex=True)
    df = df.replace(list(MISSING_MARKERS), pd.NA)

    column_names = _make_unique_columns(_flatten_columns(df.columns, column_name_row))
    column_units: dict[str, str] = {}
    column_notes: dict[str, str] = {}
    if isinstance(df.columns, pd.MultiIndex) and df.columns.nlevels >= 4:
        for name, header in zip(column_names, df.columns):
            unit = str(header[2]).strip()
            if unit and not unit.startswith("Unnamed:") and unit.upper() not in MISSING_MARKERS:
                column_units[name] = unit
            note = str(header[3]).strip()
            if note and not note.startswith("Unnamed:") and note.upper() not in MISSING_MARKERS:
                column_notes[name] = note
    df.columns = column_names
    df = df.loc[:, [bool(str(col).strip()) for col in df.columns]]

    date_candidates = [col for col in df.columns if _base_column_name(str(col)) == date_column]
    if not date_candidates:
        raise ValueError(f"Missing date column: {date_column}")

    # Repeated date headers delimit independent horizontal exports. Their
    # calendars, history lengths and extra metadata rows need not match.
    date_positions = [df.columns.get_loc(col) for col in date_candidates]
    blocks: list[pd.DataFrame] = []
    for index, date_col in enumerate(date_candidates):
        start = 0 if index == 0 else date_positions[index]
        end = date_positions[index + 1] if index + 1 < len(date_positions) else len(df.columns)
        block = df.iloc[:, start:end].copy()
        date_values = _coerce_excel_dates(block[date_col])
        drop_cols = [
            col for col in block.columns
            if col == date_col or _looks_like_duplicate_date_column(block[col], date_values)
        ]
        block = block.drop(columns=drop_cols).loc[date_values.notna()].copy()
        block.index = pd.DatetimeIndex(date_values.loc[date_values.notna()])
        block = block.loc[~block.index.duplicated(keep="first")]
        blocks.append(block)

    df = pd.concat(blocks, axis=1, sort=True).sort_index()
    df.index.name = date_column

    numeric_cols = [c for c in df.columns if c]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(axis=1, how="all")
    df.attrs["column_units"] = {name: unit for name, unit in column_units.items() if name in df.columns}
    df.attrs["column_notes"] = {name: note for name, note in column_notes.items() if name in df.columns}

    logger.info("Loaded timeseries data with %s rows and %s columns", len(df), len(df.columns))
    return df


def load_strategy_table(workbook_path: str | Path, strategy_sheet: str) -> pd.DataFrame:
    df = pd.read_excel(workbook_path, sheet_name=strategy_sheet)
    required = {"StrategyName", "Formula", "Enabled"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing strategy fields: {missing}")

    df["Enabled"] = df["Enabled"].astype(str).str.upper().isin(["Y", "YES", "TRUE", "1"])
    return df
