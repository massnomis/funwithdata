"""Shared English/Hebrew core: language choice, direction, lookup and isolates.

Standard library only. Apps that build from their own folder keep a
byte-identical copy (shared/tests/test_i18n_core.py fails on drift), so edit
this file and copy it over. The rules are written up in docs/hebrew-rtl.md.

English is the default. The browser's language is never consulted.
"""

from __future__ import annotations

LANGS = ("en", "he")
DEFAULT_LANG = "en"

# Unicode isolates: FSI for text of unknown direction, LRI for numbers and times.
_FSI, _LRI, _PDI = "\u2068", "\u2066", "\u2069"

COMMON: dict[str, dict[str, str]] = {
    "en": {
        "language": "Language",
        "menu": "Menu",
        "you_are_here": "you are here",
        "loading": "Loading…",
        "retry": "Try again",
        "source": "Source",
        "updated": "Updated",
        "search": "Search",
        "close": "Close",
        "back": "Back",
        "home": "Home",
    },
    "he": {
        "language": "שפה",
        "menu": "תפריט",
        "you_are_here": "אתם כאן",
        "loading": "טוען…",
        "retry": "נסו שוב",
        "source": "מקור",
        "updated": "עודכן",
        "search": "חיפוש",
        "close": "סגירה",
        "back": "חזרה",
        "home": "דף הבית",
    },
}


def normalize_lang(value: object) -> str:
    """Anything that is not a known language code falls back to English."""
    return value if value in LANGS else DEFAULT_LANG


def dir_for(lang: str) -> str:
    return "rtl" if normalize_lang(lang) == "he" else "ltr"


def html_lang(lang: str) -> str:
    return "he" if normalize_lang(lang) == "he" else "en"


def resolve_lang(query: object = None, stored: object = None) -> str:
    """`?lang=` beats the stored choice, which beats English."""
    for value in (query, stored):
        if value in LANGS:
            return value
    return DEFAULT_LANG


def lookup(
    table: dict[str, dict[str, str]], key: str, lang: str = DEFAULT_LANG, **fmt: object
) -> str:
    """The string for `key` in `lang`, English if that language lacks it."""
    text = table[normalize_lang(lang)].get(key) or table[DEFAULT_LANG][key]
    return text.format(**fmt) if fmt else text


def isolate(text: object) -> str:
    """Wrap text whose direction is unknown (names) so it cannot reorder its line."""
    return f"{_FSI}{text}{_PDI}"


def ltr(text: object) -> str:
    """Keep a number, time or code reading left to right inside Hebrew."""
    return f"{_LRI}{text}{_PDI}"
