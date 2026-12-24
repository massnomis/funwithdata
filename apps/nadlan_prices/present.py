"""How numbers, dates and names are shown to visitors. No Streamlit here.

- Money, counts, percentages and dates in one style each, and "–" for a missing figure.
- Hebrew names next to English text or numbers: wrapped in Unicode isolates (or <bdi> in HTML) so a
  line that starts with Hebrew does not turn right-to-left and shuffle the numbers around it.
- English names for towns, from sources/locality_names_en.json (see build_names.py), and for
  neighbourhoods, from sources/neighbourhood_names_en.json (OpenStreetMap name:en; see
  build_neighbourhood_names.py). Where there is no English, the Hebrew name alone is shown.
- The text for map tooltips.
"""

from __future__ import annotations

import json
import re
from datetime import date, datetime
from functools import lru_cache
from pathlib import Path

import pandas as pd
from urban import normalize

MISSING = "–"
NAMES_PATH = Path(__file__).resolve().parent / "sources" / "locality_names_en.json"
HOOD_NAMES_PATH = Path(__file__).resolve().parent / "sources" / "neighbourhood_names_en.json"
FSI, PDI = "\u2068", "\u2069"  # first-strong isolate, pop directional isolate
LRM = "\u200e"  # starts a label left-to-right, so a Hebrew first word cannot flip the whole line
_RTL = re.compile(r"[\u0590-\u05ff\u0600-\u06ff]")


def missing(v) -> bool:
    return v is None or (not isinstance(v, str) and bool(pd.isna(v)))


# -- numbers -------------------------------------------------------------------------------------


def money(v, rent: bool = False) -> str:
    """₪5.78M, ₪782K; rent is a monthly figure, so ₪7,500."""
    if missing(v):
        return MISSING
    if rent:
        return f"₪{v:,.0f}"
    return f"₪{v / 1e6:.2f}M" if v >= 1e6 else f"₪{v / 1e3:,.0f}K"


def full_money(v) -> str:
    return MISSING if missing(v) else f"₪{v:,.0f}"


def all_sizes_note(price, p3, share, deal_mean, deal_median) -> str:
    """Explain the published all-sizes average and, when it sits below the 3-room figure, pair it
    with the average and median of recorded resale deals."""
    small = f"{share:.0%} of sales here in the last year"
    if not missing(p3) and not missing(deal_mean) and price < p3:
        return (
            f"All sizes includes homes under 3 rooms ({small}), so the published all-sizes average "
            f"({money(price)}) can sit below the 3-room figure ({money(p3)}). Recorded resale deals "
            f"are a different measure: they average {money(deal_mean)} (median {money(deal_median)}) "
            "over the last 12 months."
        )
    return (
        f"All sizes includes homes under 3 rooms ({small}), and the mix sold changes, so this "
        "figure can move differently from each size."
    )


def count(v, unit: str = "") -> str:
    if missing(v):
        return MISSING
    return f"{v:,.0f}" + (f" {unit}" if unit else "")


def pct(v, signed: bool = True, digits: int = 1) -> str:
    if missing(v):
        return MISSING
    return f"{v:+.{digits}f}%" if signed else f"{v:.{digits}f}%"


def ratio(v) -> str:
    return MISSING if missing(v) else f"×{v:.2f}"


# -- dates ---------------------------------------------------------------------------------------


def to_date(v) -> date | None:
    """A date from a date, Timestamp, 'YYYY-MM-DD', an ISO timestamp, or the source's 'DD-MM-YYYY'."""
    if missing(v):
        return None
    if isinstance(v, datetime):
        return v.date()
    if isinstance(v, date):
        return v
    s = str(v).strip()
    m = re.fullmatch(r"(\d{2})-(\d{2})-(\d{4})", s)
    if m:
        return date(int(m[3]), int(m[2]), int(m[1]))
    try:
        return pd.Timestamp(s).date()
    except (ValueError, TypeError):
        return None


def day(v) -> str:
    """17 Sep 2026: the one date format used everywhere in the app."""
    d = to_date(v)
    return MISSING if d is None else f"{d.day} {d:%b %Y}"


def month(v) -> str:
    """'2026-03' (or a date) as Mar 2026."""
    if missing(v):
        return MISSING
    s = str(v)
    if re.fullmatch(r"\d{4}-\d{2}", s):
        s += "-01"
    d = to_date(s)
    return MISSING if d is None else f"{d:%b %Y}"


# -- names ---------------------------------------------------------------------------------------


def iso(text: str | None) -> str:
    """Hebrew (or Arabic) text wrapped in isolates, so it keeps its own direction inside English text."""
    if not isinstance(text, str) or not text:
        return ""
    return f"{FSI}{text}{PDI}" if _RTL.search(text) else text


@lru_cache(maxsize=1)
def _english_names() -> dict[str, str]:
    try:
        return json.loads(NAMES_PATH.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}


def english(name_he: str | None) -> str:
    """The English name of a town, or "" when there is none on file."""
    return (
        _english_names().get(normalize(name_he), "") if isinstance(name_he, str) and name_he else ""
    )


@lru_cache(maxsize=1)
def _english_hood_names() -> dict[str, str]:
    try:
        return json.loads(HOOD_NAMES_PATH.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}


def english_neighbourhood(name_he: str | None, town_he: str | None) -> str:
    """The OpenStreetMap English name of a neighbourhood, or "" when there is none on file."""
    if not isinstance(name_he, str) or not name_he or not isinstance(town_he, str) or not town_he:
        return ""
    return _english_hood_names().get(f"{normalize(town_he)}|{normalize(name_he)}", "")


def hebrew_town(typed: str) -> str:
    """A typed English town name as the Hebrew one the registers use; anything else unchanged."""

    def plain(text: str) -> str:
        return "".join(c for c in text.lower() if c.isascii() and c.isalnum())

    wanted = plain(typed)
    if not wanted:
        return typed
    from db import Store

    names = Store().places_table("settlement", "buy", "all")["settlement_name"].dropna()
    for test in (str.__eq__, str.startswith):
        for he in names:
            if test(plain(english(he)), wanted):
                return he
    return typed


def town(name_he: str | None) -> str:
    """'Tel Aviv - Yafo · תל אביב -יפו' (English first; Hebrew only when there is no English)."""
    if not isinstance(name_he, str) or not name_he:
        return ""
    en = english(name_he)
    return f"{en} · {iso(name_he)}" if en else f"{LRM}{iso(name_he)}"


_DISTRICT_EN = {
    "הצפון": "North",
    "חיפה": "Haifa",
    "המרכז": "Center",
    "תל אביב": "Tel Aviv",
    "ירושלים": "Jerusalem",
    "הדרום": "South",
    "אזור יהודה ושומרון": "Judea and Samaria",
    "ישראל": "Israel",
}
_DISTRICT_HE = {en: he for he, en in _DISTRICT_EN.items()}


def district(name: str | None) -> str:
    """'Haifa · חיפה'; an unknown district is returned as it is."""
    if not isinstance(name, str) or not name:
        return ""
    if name in _DISTRICT_EN:
        return f"{_DISTRICT_EN[name]} · {iso(name)}"
    he = _DISTRICT_HE.get(name)
    return f"{name} · {iso(he)}" if he else iso(name)


def neighbourhood_name(name_he: str | None, town_he: str | None) -> str:
    """'Ramat Aviv · רמת אביב': English first when OSM has one for this town, else Hebrew only."""
    en = english_neighbourhood(name_he, town_he)
    return f"{en} · {iso(name_he)}" if en else iso(name_he)


def neighbourhood(name_he: str | None, town_he: str | None) -> str:
    """'Ramat Aviv · רמת אביב, Tel Aviv - Yafo · תל אביב - יפו': the town and neighbourhood are bilingual."""
    n, t = neighbourhood_name(name_he, town_he), town(town_he)
    return f"{LRM}{n}, {t}" if n and t and name_he != town_he else f"{LRM}{n or t}"


def town_title(name_he: str | None) -> str:
    """Tooltip title for a town: same as ``town``."""
    return town(name_he)


def neighbourhood_titles(name_he: str | None, town_he: str | None) -> tuple[str, str]:
    """Tooltip title and sub-title for a neighbourhood: its name (English · Hebrew where known), then its town."""
    if not town_he or town_he == name_he:
        return neighbourhood_name(name_he, town_he), ""
    return neighbourhood_name(name_he, town_he), town(town_he)


# -- tooltips ------------------------------------------------------------------------------------

TIP_ROWS = 10


def _tip_template() -> str:
    row = "<div><span style='color:#52656f'>{{k{i}}}</span> {{v{i}}}</div>"
    return (
        "<div style='min-width:180px;max-width:250px;line-height:1.5'>"
        "<div style='font-size:14px;font-weight:600'>{title}</div>"
        "<div style='color:#52656f'>{sub}</div>"
        "<div style='margin:4px 0 3px;font-size:15px'>{hk} <b style='color:#0f6b8f'>{hv}</b></div>"
        + "".join(row.format(i=i) for i in range(TIP_ROWS))
        + "<div style='margin-top:5px;font-size:11px;color:#6c7d86'>{foot}</div></div>"
    )


TIP_HTML = _tip_template()  # one template for every map; the values are plain text set per place

# The hover box's frame. deck.gl escapes values substituted into TIP_HTML, so the template is HTML
# but every property it fills is text (like mapping_aliyah's map cards).
TOOLTIP_STYLE = {
    "backgroundColor": "#ffffff",
    "color": "#10242f",
    "fontSize": "13px",
    "border": "1px solid #c3cdd1",
    "borderRadius": "8px",
}


def tooltip(
    title: str,
    rows: list[tuple[str, str]],
    headline: tuple[str, str] | None = None,
    footer: str = "",
    sub: str = "",
) -> dict[str, str]:
    """The properties one map tooltip needs (plain text; the map fills TIP_HTML with them)."""
    props = {
        "title": title,
        "sub": sub,
        "hk": f"{headline[0]}:" if headline else "",
        "hv": headline[1] if headline else "",
        "foot": footer,
    }
    for i in range(TIP_ROWS):
        k, v = rows[i] if i < len(rows) else ("", "")
        props[f"k{i}"], props[f"v{i}"] = (f"{k}:" if k else ""), v
    return props


def rooms_text(prices: dict[str, float | None], rent: bool = False) -> str:
    """'₪1.90M / ₪2.41M / –' (3, 4 and 5 rooms) from {"3": .., "4": .., "5": ..}."""
    return " / ".join(money(prices.get(r), rent) for r in ("3", "4", "5"))


# Towns shown first in "Compare" (when they have a figure): the largest cities.
PREFERRED_TOWNS = ["תל אביב -יפו", "ירושלים", "חיפה", "באר שבע", "ראשון לציון"]


def default_picks(frame: pd.DataFrame, level: str, n: int = 3) -> list:
    """Index labels to preselect in a comparison: places that have a price, the biggest first.

    Towns: Tel Aviv, Jerusalem, Haifa ... when they have a figure, else the towns with most deals.
    Neighbourhoods: the first few (by name) of the town with the most deals.
    """
    if frame.empty or "price" not in frame:
        return []
    priced = frame[frame["price"].notna()]
    if priced.empty:
        return []
    deals = priced["deals_n"] if "deals_n" in priced else pd.Series(0.0, index=priced.index)
    if level == "settlement":
        order = {normalize(p): i for i, p in enumerate(PREFERRED_TOWNS)}
        rank = priced["name"].map(normalize).map(order)
        chosen = list(rank[rank.notna()].sort_values().index[:n])
        rest = deals.drop(chosen).sort_values(ascending=False, na_position="last")
        return chosen + list(rest.index[: n - len(chosen)])
    top_town = (
        priced.assign(_d=deals.fillna(0))
        .sort_values("_d", ascending=False)["settlement_name"]
        .iloc[0]
    )
    sub = priced[priced["settlement_name"] == top_town].sort_values("name")
    return list(sub.index[:n])


def nan_if_none(v) -> float:
    return float("nan") if v is None else float(v)
