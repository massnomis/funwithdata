"""One Hebrew place-name normaliser for every site.

Two forms, both from here:

- ``city_form(name)``: the spaced display key supermarkets has always keyed its towns by
  (the old ``supermarkets.config.norm_city``). Output is unchanged.
- ``match_key(name)``: the folded key used to match the same town spelled two ways, such as
  Tax Authority vs mitar vs Mapping Aliyah. It replaces ``nadlan_prices.urban.normalize``,
  ``nadlan_prices.geo.normalize`` and ``mapping_aliyah.build.normalize_name``.

``TOWN_ALIASES`` is the one alias list (it was ``nadlan_prices.geo.TOWN_ALIASES``).
"""

from __future__ import annotations

import re

# Towns the Tax Authority spells differently from the Mapping Center layer. Keys are compared
# after folding, so only real differences need a line.
TOWN_ALIASES: dict[str, str] = {
    "נצרת עילית": "נוף הגליל",  # renamed in 2019
    "כוכב יאיר": "כוכב יאיר-צור יגאל",
    "מודיעין-מכבים-רע": "מודיעין-מכבים-רעות",  # the Tax Authority cuts names at 16-20 letters
    "בן שמן (מושב)": "בן שמן",
    "כסרא-סמיע": "כסרה - סמיע",
    "כעביה-טבאש-חג'אג'": "כעביה טבאש חג'אג'רה",
    "סאג'ור": "סג'ור",
    "שבלי - אום אל-גנם": "שבלי - אום אל-ר'נם",
}

# Bidi marks and the zero-width no-break space: never part of a name.
_HIDDEN = re.compile("[\u200e\u200f\u202a-\u202e\u2066-\u2069\ufeff]")
_QUOTES = re.compile("[\"'`׳״’‘]")
_SEPARATORS = re.compile(r"[\s\-–—_.,()/*\u05be]+")
_CITY_PUNCT = re.compile("[\"'`׳״]")
_CITY_SPACE = re.compile(r"[\s\-–־]+")


def city_form(name: str | None) -> str:
    """Spaced display key: quotes dropped, hyphens and spaces run together as one space."""
    text = (name or "").strip().replace("קריית", "קרית")
    text = _CITY_PUNCT.sub("", text)
    return _CITY_SPACE.sub(" ", text).strip()


def _fold(name: str) -> str:
    text = _HIDDEN.sub("", name).casefold()
    text = _QUOTES.sub("", text)
    text = _SEPARATORS.sub("", text)
    text = text.replace("קריית", "קרית")
    # Only the suffix of תל אביב-יפו, never a word inside a name; a bare יפו stays.
    if text.endswith("יפו") and len(text) > 3:
        text = text[:-3]
    return text.replace("יי", "י")


_ALIASES: dict[str, str] = {_fold(k): _fold(v) for k, v in TOWN_ALIASES.items()}


def match_key(name: str | None) -> str:
    """Folded key for matching. Empty for an empty name.

    Drops quotes, punctuation, spaces and hyphens; treats קריית and קרית alike and doubled yod
    as one; drops the suffix יפו; then applies ``TOWN_ALIASES``.
    """
    if not name:
        return ""
    key = _fold(str(name))
    return _ALIASES.get(key, key)
