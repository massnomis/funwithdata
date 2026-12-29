"""One plain-Hebrew provenance line for every map that draws shared shapes.

The core meta envelope already carries source, source_time and status
(fresh|late|stale|partial|failed); the towns adapter reports where the
document actually came from (``core``, ``core+file-fill``, ``file``,
``shadow-file``, ``last-good``). Until now that reached an operator header
at most, never the visitor, and each site that did show a source line
worded it differently. This is the shared wording:

    מקור גבולות היישובים: השרת המשותף · נכון ל־28/12/2026 · מעודכן ·
    גרסת הגבולות אינה ידועה

Rules, same honesty as the rest of the family: a missing or unreadable
date says so instead of guessing, a fallback is named as a fallback, and
stale data is called stale in words, never by colour alone. Stdlib only,
so any app can import it next to ``shared/towns.py``.
"""

from __future__ import annotations

import html
from datetime import date, datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo

TZ = ZoneInfo("Asia/Jerusalem")

# Where the served document came from, in plain words. Keys are the source
# tokens shared/towns.py (and the stores adapter) already report.
_SOURCE_HE = {
    "core": "השרת המשותף",
    "core+file-fill": "השרת המשותף, עם השלמות מהקובץ המקומי",
    "file": "הקובץ המקומי",
    "shadow-file": "הקובץ המקומי",
    "last-good": "עותק שמור מהשרת המשותף (השרת אינו זמין כרגע)",
    "fallback": "עותק שמור (המקור אינו זמין כרגע)",
    "cache": "עותק שמור",
}

# Envelope status, in plain words. Unknown is its own state: never fresh.
_STATUS_HE = {
    "fresh": "מעודכן",
    "late": "מתעכב מעט",
    "stale": "אינו מעודכן",
    "partial": "חלקי",
    "failed": "העדכון נכשל",
}


def _as_date(value: Any) -> date | None:
    """An ISO date/datetime (or date/datetime) as an Israel-time date, else None."""
    if isinstance(value, datetime):
        dt = value if value.tzinfo else value.replace(tzinfo=timezone.utc)
        return dt.astimezone(TZ).date()
    if isinstance(value, date):
        return value
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    try:
        return date.fromisoformat(text)
    except ValueError:
        pass
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        return None  # a naive timestamp's day is a guess; say unknown instead
    return dt.astimezone(TZ).date()


def provenance_line_he(
    source: str | None,
    as_of: Any = None,
    status: str | None = None,
    *,
    subject: str = "גבולות היישובים",
    version: Any = None,
    as_of_kind: str = "as_of",
) -> str:
    """The one line: subject, where it came from, as of when, how fresh.

    ``source`` is a served-from token (``core``, ``file``, ``last-good``…)
    or any other non-empty name, shown as given. ``as_of`` is an ISO
    date/datetime; anything unreadable reads as unknown, never invented.
    ``status`` is an envelope status; unknown or absent adds no freshness
    claim at all. ``version`` is the boundary/dataset version when the
    adapter actually has one; absent reads as unknown, never invented.
    ``as_of_kind="built"`` words the date as the file's build stamp, for
    baked files whose build time is known but whose boundary vintage is
    not — the two must not be conflated.
    """
    name = _SOURCE_HE.get(str(source or "").strip().lower())
    if name is None:
        given = str(source or "").strip()
        name = given if given else "לא ידוע"
    day = _as_date(as_of)
    if day and as_of_kind == "built":
        when = f"הקובץ נבנה ב־{day:%d/%m/%Y}"
    elif day:
        when = f"נכון ל־{day:%d/%m/%Y}"
    else:
        when = "תאריך העדכון אינו ידוע"
    parts = [f"מקור {subject}: {name}", when]
    word = _STATUS_HE.get(str(status or "").strip().lower())
    if word:
        parts.append(word)
    ver = str(version).strip() if isinstance(version, (str, int)) else ""
    parts.append(f"גרסה {ver}" if ver else "גרסת הגבולות אינה ידועה")
    return " · ".join(parts)


def provenance_html_he(
    source: str | None,
    as_of: Any = None,
    status: str | None = None,
    *,
    subject: str = "גבולות היישובים",
    version: Any = None,
    as_of_kind: str = "as_of",
) -> str:
    """The line as RTL-safe HTML: lang/dir set, every value escaped.

    For Streamlit/HTML captions. The plain-text line is the same words;
    the wrapper only fixes direction so the date and any Latin source
    name cannot reorder the Hebrew around them.
    """
    line = html.escape(
        provenance_line_he(
            source, as_of, status, subject=subject, version=version, as_of_kind=as_of_kind
        )
    )
    return f'<span lang="he" dir="rtl">{line}</span>'


def from_meta(
    meta: dict | None,
    served_from: str | None = None,
    *,
    subject: str = "גבולות היישובים",
) -> dict:
    """Provenance dict from a core meta envelope plus where it was served from.

    Returns ``{source, as_of, status, version, line_he}`` ready to put in an API
    answer. ``as_of`` prefers the source's own time, then when core fetched
    it, then when core published it; a malformed envelope yields unknown
    fields and an honest line, never an exception in a visitor's page.
    """
    meta = meta if isinstance(meta, dict) else {}
    as_of = None
    for field in ("source_time", "fetched_at", "published_at"):
        if _as_date(meta.get(field)) is not None:
            as_of = meta[field]
            break
    status = meta.get("status") if meta.get("status") in _STATUS_HE else None
    source = served_from or meta.get("source")
    version = None
    for field in ("version", "dataset_version", "revision"):
        value = meta.get(field)
        if isinstance(value, (str, int)) and str(value).strip():
            version = str(value).strip()
            break
    return {
        "source": source,
        "as_of": as_of,
        "status": status,
        "version": version,
        "line_he": provenance_line_he(
            source, as_of, status, subject=subject, version=version
        ),
    }
