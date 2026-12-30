"""Canonical Estimated / Live / Scheduled wording for the whole family.

One classification, mutually exclusive, so no surface invents its own
taxonomy or calls a scheduled/estimated figure "live":

- ``live``      -- a measurement reported by the source itself, recent
                   enough under a threshold the caller confirms.
- ``estimated`` -- derived/predicted by us or the source (never live).
- ``scheduled`` -- a published timetable/plan time (never live).
- ``unknown``   -- anything else, including missing/unconfirmed input.
                   Unknown is its own state and is never labelled live.

English is the default; Hebrew equivalents are supplied for surfaces
with a Hebrew toggle. Stdlib only, like the rest of ``shared/``.
"""

from __future__ import annotations

STATES = ("live", "estimated", "scheduled", "unknown")

LABELS = {
    "en": {
        "live": "Live",
        "estimated": "Estimated",
        "scheduled": "Scheduled",
        "unknown": "Status unknown",
    },
    "he": {
        "live": "חי",
        "estimated": "משוער",
        "scheduled": "מתוכנן",
        "unknown": "הסטטוס לא ידוע",
    },
}

# Source tokens already used across the family, mapped to the one state
# each may claim. Anything unlisted is unknown, never live by default.
_ALIASES = {
    "live": "live",
    "live_prediction": "estimated",
    "estimated": "estimated",
    "estimate": "estimated",
    "predicted": "estimated",
    "prediction": "estimated",
    "scheduled": "scheduled",
    "timetable": "scheduled",
    "planned": "scheduled",
}


def classify(kind: object, *, age_seconds: float | None = None,
             live_within_seconds: float | None = None) -> str:
    """The one state a figure may claim.

    A ``live`` claim also needs a confirmed age and threshold: without
    either, it falls back to ``unknown`` rather than borrowing freshness.
    Estimated/scheduled never upgrade to live, however recent they are.
    """
    state = _ALIASES.get(str(kind or "").strip().lower(), "unknown")
    if state != "live":
        return state
    if age_seconds is None or live_within_seconds is None:
        return "unknown"
    if age_seconds < 0 or age_seconds > live_within_seconds:
        return "unknown"
    return "live"


def label(kind: object, lang: str = "en", **classify_kwargs) -> str:
    """Reader-facing label for ``kind`` in ``lang`` (English default)."""
    state = classify(kind, **classify_kwargs)
    return LABELS.get(lang, LABELS["en"])[state]
