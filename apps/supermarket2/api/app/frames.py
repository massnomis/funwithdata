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


def records(df: pd.DataFrame | None, columns: list[str] | None = None) -> list[dict]:
    """Rows of a frame as dicts. Missing columns are skipped rather than failing."""
    if df is None or df.empty:
        return []
    if columns is not None:
        df = df[[c for c in columns if c in df.columns]]
    return [{k: clean(v) for k, v in row.items()} for row in df.to_dict("records")]
