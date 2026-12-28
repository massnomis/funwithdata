"""Turn pandas data into plain JSON values."""

from __future__ import annotations

import contextlib
import math
from datetime import date, datetime
from typing import Any

import numpy as np
import pandas as pd


def clean(value: Any) -> Any:
    """A JSON-safe scalar: NaN and NaT become None, timestamps become ISO strings."""
    if value is None or value is pd.NaT:
        return None
    if isinstance(value, np.ndarray):
        return [clean(v) for v in value.tolist()]
    if isinstance(value, (list, tuple, set, frozenset)):
        return [clean(v) for v in value]
    if isinstance(value, (pd.Timestamp, datetime, date)):
        return None if pd.isna(value) else pd.Timestamp(value).isoformat()
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        with contextlib.suppress(ValueError, TypeError):
            value = value.item()  # numpy scalar -> python scalar
    if isinstance(value, float):
        return None if math.isnan(value) or math.isinf(value) else round(value, 4)
    if isinstance(value, (str, int, bool)):
        return value
    try:
        return None if pd.isna(value) else str(value)
    except (TypeError, ValueError):
        return str(value)


def pipeline_status(raw: dict, feeds: pd.DataFrame) -> str:
    """Honest pipeline status from feed ages, not the upstream's own word.

    The upstream service calls itself healthy while every chain feed is
    late (2026-12-28: 0 of 79 fresh, newest file 37 h old, status
    "healthy"). A visitor reads "Data status: healthy" as "prices are
    current", so derive it: healthy only when at least half the feeds
    published within a day, degraded when some did, behind when none did.
    """
    if feeds is None or feeds.empty or "hours" not in feeds:
        return (raw.get("status") or "unknown").lower()
    fresh = int((pd.to_numeric(feeds["hours"], errors="coerce") <= 26).sum())
    if fresh == 0:
        return "behind"
    if fresh * 2 < len(feeds):
        return "degraded"
    return (raw.get("status") or "healthy").lower()


def records(df: pd.DataFrame | None, columns: list[str] | None = None) -> list[dict]:
    """Rows of a frame as dicts. Missing columns are skipped rather than failing."""
    if df is None or df.empty:
        return []
    if columns is not None:
        df = df[[c for c in columns if c in df.columns]]
    return [{k: clean(v) for k, v in row.items()} for row in df.to_dict("records")]
