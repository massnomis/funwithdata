"""Provenance helpers for other.ziondata.link (pure stdlib, unit-testable).

One place owns three honesty rules that used to be repeated as literals
across app.py, where they could drift apart:

- the cache window: the fetch decorators and every caption that states
  the window read the same constant;
- the source's own date: a tab either shows the date its payload
  carries or says plainly that the source provides none, so the
  "Checked" fetch time is never read as the data's age;
- payload date extraction ignores missing/unparseable values instead
  of guessing.
"""
from __future__ import annotations

import re
from datetime import datetime

CACHE_TTL_SECONDS = 900  # 15 minutes; captions derive from this, never restate it

NOT_PROVIDED = "not provided by source"

_ISO_PREFIX = re.compile(r"^\d{4}-\d{2}-\d{2}([T ]\d{2}:\d{2}(:\d{2})?)?")


def cache_note() -> str:
    """Caption text for the cache window, derived from the real TTL."""
    minutes = CACHE_TTL_SECONDS // 60
    return f"cached ≤{minutes} min"


def _parse(value):
    """Return a comparable datetime for an ISO-ish payload value, else None."""
    if value is None:
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        # A bare year (e.g. a budget row) is a period, not a timestamp.
        return None
    text = str(value).strip()
    if not _ISO_PREFIX.match(text):
        return None
    text = text.replace(" ", "T", 1).replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    # Compare naive wall-clock values; drop offsets rather than convert,
    # since payload dates here are displayed, not used for arithmetic.
    return parsed.replace(tzinfo=None)


def latest_date(values) -> str | None:
    """Latest parseable ISO date/datetime in *values*, as 'YYYY-MM-DD HH:MM'.

    Date-only values render as 'YYYY-MM-DD'. Returns None when nothing
    parseable is present — callers must then say the source provides
    no date instead of falling back to the fetch time.
    """
    best = None
    for value in values or []:
        parsed = _parse(value)
        if parsed is not None and (best is None or parsed > best):
            best = parsed
    if best is None:
        return None
    if (best.hour, best.minute, best.second) == (0, 0, 0):
        return best.strftime("%Y-%m-%d")
    return best.strftime("%Y-%m-%d %H:%M")


def latest_in_records(records, fields) -> str | None:
    """Latest date across *fields* of dict records (fixture-friendly)."""
    values = []
    for record in records or []:
        if isinstance(record, dict):
            values.extend(record.get(field) for field in fields)
    return latest_date(values)


def source_date_label(source_date: str | None) -> str:
    """The exact caption fragment every source line ends with."""
    if source_date:
        return f"Source date: {source_date}"
    return f"Source date: {NOT_PROVIDED}"
