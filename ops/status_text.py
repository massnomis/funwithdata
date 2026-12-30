"""Plain-language status and alert wording for operations surfaces.

Pure functions, standard library only, no I/O. One wording source for the
hub status chips, the health-check log and phone alerts, so every surface
says the same thing in the same words.

Rules this module enforces:
- Shape plus words, never colour alone ("OK", "Needs attention", "Down",
  "Old data", "Not checked").
- Honest age in plain words ("checked 5 minutes ago", "last updated
  3 hours ago"); a future timestamp is called out, not hidden.
- Placeholder junk (None, "", "undefined", "nan") never reaches a reader;
  it becomes an honest "not checked yet" / "details unavailable".
- English and Hebrew strings side by side. The default language is a
  product decision made by the caller; this module only supplies both
  and reports the text direction for each.
"""

from __future__ import annotations

STATES = ("ok", "degraded", "down", "stale", "unknown")

_JUNK = {"", "none", "undefined", "nan", "null", "-1"}

_LABELS = {
    "en": {
        "ok": "OK",
        "degraded": "Needs attention",
        "down": "Down",
        "stale": "Old data",
        "unknown": "Not checked",
    },
    "he": {
        "ok": "תקין",
        "degraded": "דורש תשומת לב",
        "down": "לא עובד",
        "stale": "נתונים ישנים",
        "unknown": "לא נבדק",
    },
}


def text_direction(lang: str) -> str:
    """Return "rtl" for Hebrew, "ltr" otherwise (for dir= attributes)."""
    return "rtl" if lang == "he" else "ltr"


def _clean(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return None if text.lower() in _JUNK else text


def _isolate(name: str, lang: str) -> str:
    # Keep a Latin site name from shuffling Hebrew sentence order.
    return f"\u2068{name}\u2069" if lang == "he" else name


def age_words(seconds: float | None, lang: str = "en") -> str:
    """Plain age: 'just now', '5 minutes ago', '3 hours ago', '2 days ago'."""
    if seconds is None:
        return "זמן לא ידוע" if lang == "he" else "time unknown"
    if seconds < 0:
        return "השעון נראה שגוי" if lang == "he" else "clock looks wrong"
    if seconds < 45:
        return "עכשיו" if lang == "he" else "just now"
    minutes = round(seconds / 60)
    if minutes < 60:
        if lang == "he":
            return "לפני דקה" if minutes == 1 else f"לפני {minutes} דקות"
        return "1 minute ago" if minutes == 1 else f"{minutes} minutes ago"
    hours = round(seconds / 3600)
    if hours < 48:
        if lang == "he":
            return "לפני שעה" if hours == 1 else f"לפני {hours} שעות"
        return "1 hour ago" if hours == 1 else f"{hours} hours ago"
    days = round(seconds / 86400)
    if lang == "he":
        return "לפני יום" if days == 1 else f"לפני {days} ימים"
    return "1 day ago" if days == 1 else f"{days} days ago"


def freshness_label(
    age_seconds: float | None,
    warn_after: float,
    stale_after: float,
    lang: str = "en",
) -> str:
    """'Fresh', 'Getting old' or 'Old data' from explicit thresholds."""
    if age_seconds is None or age_seconds < 0:
        return _LABELS.get(lang, _LABELS["en"])["unknown"]
    if age_seconds <= warn_after:
        return "עדכני" if lang == "he" else "Fresh"
    if age_seconds <= stale_after:
        return "מתיישן" if lang == "he" else "Getting old"
    return _LABELS.get(lang, _LABELS["en"])["stale"]


def status_line(
    site: object,
    state: str,
    age_seconds: float | None = None,
    detail: object = None,
    lang: str = "en",
) -> str:
    """One honest sentence, e.g. 'Down — Bus Map, checked 5 minutes ago.'"""
    labels = _LABELS.get(lang, _LABELS["en"])
    state = state if state in STATES else "unknown"
    name = _clean(site) or ("אתר" if lang == "he" else "Site")
    name = _isolate(name, lang)
    label = labels[state]
    if state == "unknown":
        base = (
            f"{label} — {name}, עדיין אין בדיקה."
            if lang == "he"
            else f"{label} — {name}, no check yet."
        )
    elif state == "stale":
        base = (
            f"{label} — {name}, עודכן {age_words(age_seconds, lang)}; "
            "התייחסו לזמנים כלא עדכניים."
            if lang == "he"
            else f"{label} — {name}, last updated "
            f"{age_words(age_seconds, lang)}; treat times as out of date."
        )
    else:
        base = (
            f"{label} — {name}, נבדק {age_words(age_seconds, lang)}."
            if lang == "he"
            else f"{label} — {name}, checked {age_words(age_seconds, lang)}."
        )
    extra = _clean(detail)
    if extra:
        base = f"{base} {extra}"
    return base


def alert_text(
    site: object,
    state: str,
    age_seconds: float | None = None,
    action: object = None,
    lang: str = "en",
) -> tuple[str, str]:
    """(title, body) for a phone alert: short title, one next step."""
    labels = _LABELS.get(lang, _LABELS["en"])
    state = state if state in STATES else "unknown"
    name = _clean(site) or ("אתר" if lang == "he" else "Site")
    title = f"{labels[state]}: {_isolate(name, lang)}"
    body = status_line(site, state, age_seconds, lang=lang)
    step = _clean(action)
    if step:
        body = f"{body} {step}"
    elif state in ("down", "degraded"):
        body += (
            " בדקו את מצב השירות במחשב."
            if lang == "he"
            else " Check the service status on the PC."
        )
    return title, body


def freshness_as_of(
    age_seconds: float | None,
    stale_after: float | None,
    lang: str = "en",
) -> str:
    """'Fresh/Stale/Freshness unknown' as-of wording for operations.

    Fresh/stale are claimed only with both a confirmed age and a
    confirmed threshold; either missing is unknown, never fresh.
    """
    if age_seconds is None or stale_after is None or age_seconds < 0:
        return "טריות לא ידועה" if lang == "he" else "Freshness unknown"
    if age_seconds <= stale_after:
        return f"עדכני · עודכן {age_words(age_seconds, lang)}" if lang == "he" else f"Fresh · updated {age_words(age_seconds, lang)}"
    return f"ישן · עודכן {age_words(age_seconds, lang)}" if lang == "he" else f"Stale · updated {age_words(age_seconds, lang)}"
