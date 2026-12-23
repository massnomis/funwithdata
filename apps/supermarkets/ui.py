"""
Shared widgets for Supermarket Explorer: page chrome, stat tiles, maps and
the chart helpers. Charts follow one system: thin marks with rounded data
ends, recessive grid, neutral grey for single series, green<->red (gray middle)
for cheaper/pricier, text in ink colours, and a hover tooltip on every mark.
"""

from __future__ import annotations

import html
import logging
import math
import os
import re
from collections.abc import Callable
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

import altair as alt
import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st
from config import (
    API_DOCS,
    AXIS,
    BAD_TEXT,
    CACHE_DIR,
    DIV_HIGH,
    DIV_LOW,
    DIV_MID,
    EMPTY_CELL,
    GOOD_TEXT,
    GREEN_TINT,
    GRID,
    INK,
    INK_2,
    NEUTRAL,
    NO_DATA_RGB,
    PROJECT_GITHUB,
    PROJECT_SITE,
    RAISED_SURFACE,
    RED_TINT,
    RULE_GREY,
    SEQ_GREEN,
    SURFACE,
    TICK_GREY,
)

log = logging.getLogger(__name__)

FONT = "system-ui, -apple-system, 'Segoe UI', sans-serif"
ISRAEL_VIEW = dict(lat=31.45, lon=35.0, zoom=7.0)

# ===========================================================================
#  Formatting
# ===========================================================================


def esc(text: object) -> str:
    return html.escape(str(text), quote=True)


class Markup(str):
    """HTML that is safe to render: every value spliced into it went through esc()
    or is a literal from this code. Only Markup reaches the page as HTML."""


def markup(text: str) -> Markup:
    """Mark text as reviewed HTML. Escape every interpolated value with esc() first."""
    return Markup(text)


def render_html(content: Markup) -> None:
    """Render reviewed HTML. Plain strings are refused, so raw values cannot reach the page."""
    if not isinstance(content, Markup):
        raise TypeError("render_html needs ui.markup(...): escape values with ui.esc(...) first")
    st.markdown(content, unsafe_allow_html=True)


def ils(value: float | None, decimals: int = 2) -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "—"
    return f"₪{value:,.{decimals}f}"


def pct(value: float | None, decimals: int = 0, signed: bool = True) -> str:
    if value is None or not math.isfinite(value):
        return "—"
    sign = "+" if signed and value > 0 else ("−" if value < 0 else "")
    return f"{sign}{abs(value):.{decimals}f}%"


def compact(n: float) -> str:
    n = float(n)
    for div, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(n) >= div:
            return f"{n / div:.1f}".rstrip("0").rstrip(".") + suffix
    return f"{n:,.0f}"


def rtl(text: object) -> Markup:
    return markup(f"<span dir='rtl' class='rtl'>{esc(text)}</span>")


def bdi(text: object) -> Markup:
    """Hebrew (or any right-to-left text) isolated, so it cannot reorder the numbers
    and English words around it."""
    return markup(f"<bdi dir='rtl' class='he'>{esc(text)}</bdi>")


def bilingual(en: object, he: object) -> Markup:
    """'Oranges · תפוזים': English first, the Hebrew isolated. Either may be empty."""
    en, he = str(en or "").strip(), str(he or "").strip()
    if en and he and en != he:
        return markup(f"{esc(en)} · {bdi(he)}")
    return markup(esc(en) if en else (bdi(he) if he else ""))


def town(city: object, city_en: object = "") -> Markup:
    """A town as 'Dimona · דימונה' when the app has its English name."""
    return bilingual(city_en, city)


def _txt(v: object) -> str:
    return v.strip() if isinstance(v, str) else ""


def place(banner: object, store_name: object, city: object, city_en: object = "") -> Markup:
    """Where a store is: '<b>Super-Pharm</b> · Dimona · סופר-פארם דימונה'. The town is
    never said twice: when the Hebrew store name already holds it, the town is not added."""
    name, c, en = _txt(store_name), _txt(city), _txt(city_en)
    parts = [f"<b>{esc(banner)}</b>"]
    if en:
        parts.append(esc(en))
    if name and name != c:
        parts.append(str(bdi(name)))
    if c and not en and c not in name:
        parts.append(str(bdi(c)))
    return markup(" · ".join(parts))


def iso(text: object) -> str:
    """Plain-text isolation for Hebrew inside English text (widgets that cannot show HTML)."""
    t = str(text or "").strip()
    return f"\u2068{t}\u2069" if t else ""


def plain_bilingual(en: object, he: object) -> str:
    """'Dimona · דימונה' as plain text, the Hebrew isolated."""
    en, he = str(en or "").strip(), str(he or "").strip()
    if en and he and en != he:
        return f"{en} · {iso(he)}"
    return en or iso(he)


def town_text(city: object) -> str:
    """Plain-text town for tables and pickers: 'Dimona · דימונה', or just the Hebrew."""
    import data as D  # local: ui stays importable without the data layer

    return plain_bilingual(D.town_en(city), city) if isinstance(city, str) and city else ""


def plain_place(banner: object, store_name: object, city: object, city_en: object = "") -> str:
    """Plain-text version of place(): 'Super-Pharm Dimona', or the isolated Hebrew name."""
    en = _txt(city_en)
    if en:
        return f"{banner} {en}"
    name, c = _txt(store_name), _txt(city)
    text = f"{banner}, {iso(name)}" if name else str(banner)
    return text + (f", {iso(c)}" if c and c not in name else "")


def store_text(banner: object, store_name: object, city: object) -> str:
    """One store as plain text: 'Victory, Rishon LeZion' when the app has the town's
    English name, else plain_place()'s banner with the Hebrew store name isolated."""
    import data as D  # local: ui stays importable without the data layer

    en = D.town_en(city) if isinstance(city, str) and city else ""
    return f"{banner}, {en}" if en else plain_place(banner, store_name, city)


_LATIN = re.compile(r"[A-Za-z]{2,}")


def has_english(text: object) -> bool:
    return bool(_LATIN.search(str(text or "")))


# ===========================================================================
#  Page chrome
# ===========================================================================

_CSS = f"""
<style>
.block-container {{ padding-top: 3.6rem; padding-bottom: 2.5rem; max-width: 1380px; }}
h1, h2, h3 {{ letter-spacing: -0.01em; }}
.page-title {{ font-size: 2.1rem; font-weight: 650; margin: 0 0 .15rem 0; color: {INK}; }}
.page-sub {{ color: {INK_2}; font-size: 1.02rem; margin: 0 0 1.1rem 0; max-width: 62rem; line-height: 1.5; }}
.hero {{ display: block; margin: .2rem 0 .1rem 0; }}
.hero-number {{ display: block; font-size: 64px; font-weight: 650; line-height: 1; color: {INK}; }}
.hero-label {{ display: block; font-size: 1.1rem; color: {INK}; margin-top: .35rem; }}
.hero-sub {{ color: {INK_2}; font-size: .95rem; margin: .45rem 0 .9rem 0; line-height: 1.5; }}
/* Primary action: dark ink on the green accent passes contrast comfortably. */
button[kind="primary"], button[data-testid="stBaseButton-primary"] {{
  color: #07130c !important; font-weight: 700 !important; }}
button[kind="primary"] p, button[data-testid="stBaseButton-primary"] p {{ color: #07130c !important; }}
/* Search field reads as a field against the dark page. */
div[data-testid="stTextInput"] > div {{
  background: {SURFACE} !important; border: 1px solid #555 !important; }}
div[data-testid="stTextInput"] > div:focus-within {{
  border-color: #4ccb7a !important; box-shadow: 0 0 0 1px #4ccb7a !important; }}
div[data-testid="stTextInput"] input {{ color: {INK} !important; }}
.hero-sub b {{ color: {INK}; font-weight: 600; }}
.good {{ color: {GOOD_TEXT}; }}
.legend {{ display: flex; flex-wrap: wrap; gap: .35rem 1.2rem; color: {INK_2}; font-size: .86rem;
           margin: .35rem 0 .25rem 0; align-items: center; }}
.legend .title {{ color: {INK}; font-weight: 600; }}
.legend .dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 50%;
                margin-right: .4rem; vertical-align: -1px; box-shadow: 0 0 0 2px {SURFACE}; }}
.legend .ramp {{ display: inline-block; width: 140px; height: 8px; border-radius: 4px;
                 margin: 0 .45rem; vertical-align: 0; }}
.section-title {{ font-size: 1.15rem; font-weight: 600; margin: 1.5rem 0 .2rem 0; color: {INK}; }}
.section-sub {{ color: {INK_2}; font-size: .88rem; margin: 0 0 .55rem 0; line-height: 1.5; }}
.footer {{ color: {INK_2}; font-size: .82rem; border-top: 1px solid {GRID};
           padding-top: .9rem; margin-top: 2.5rem; line-height: 1.65; }}
.footer a {{ color: {INK_2}; }}
div[data-testid="stMetric"] {{ background: {SURFACE}; }}
div[data-testid="stMetricValue"] {{ font-size: 1.65rem; }}
.rtl {{ direction: rtl; unicode-bidi: isolate; }}
bdi.he {{ unicode-bidi: isolate; }}
/* Map tooltips: with this Streamlit/deck.gl the tooltip is shifted up by the map's own height
   (it lands above the map, often off screen). Anchoring it at the map's bottom edge puts it
   back beside the pointer. */
.deck-tooltip {{ top: 100% !important; left: 0 !important; margin: 14px 0 0 14px; max-width: 360px; }}

/* Product header */
.pcard {{ display: flex; gap: 1rem; align-items: center; background: {SURFACE}; border: 1px solid {GRID};
          border-radius: 14px; padding: .9rem 1.1rem; margin: .4rem 0 1rem 0; }}
.pcard .emoji {{ font-size: 2.4rem; line-height: 1; }}
.pcard .pname {{ font-size: 1.45rem; font-weight: 650; color: {INK}; line-height: 1.25; }}
.pcard .pmeta {{ color: {INK_2}; font-size: .9rem; margin-top: .2rem; }}
.pcard code {{ color: {INK}; background: {RAISED_SURFACE}; padding: 0 .35rem; border-radius: 5px; }}

/* Staple tiles */
.tile-emoji {{ font-size: 1.7rem; line-height: 1; margin-bottom: .35rem; }}
.tile-label {{ color: {INK}; font-weight: 600; font-size: .95rem; line-height: 1.3; min-height: 2.5em; }}
.tile-price {{ color: {INK}; font-size: 1.75rem; font-weight: 650; margin: .25rem 0 .05rem 0; }}
.tile-sub {{ color: {INK_2}; font-size: .82rem; line-height: 1.45; min-height: 2.9em; }}
.tile-sub b {{ color: {INK}; font-weight: 600; }}

/* Status chips (icon + label, never colour alone) */
.chip {{ display: inline-flex; align-items: center; gap: .35rem; padding: .12rem .6rem; border-radius: 999px;
         font-size: .85rem; font-weight: 600; border: 1px solid {GRID}; background: {SURFACE}; color: {INK}; }}
.chip .d {{ width: 9px; height: 9px; border-radius: 50%; }}

/* Notes and cards */
.note {{ background: {SURFACE}; border: 1px solid {GRID}; border-radius: 10px; padding: .6rem .9rem;
         margin: .2rem 0 .8rem 0; color: {INK_2}; line-height: 1.5; }}
.note b {{ color: {INK}; }}
/* Error cards: two compact columns when there is room, stacked on phones. The retry
   acknowledgement is inline, not a second box inside the card. */
.error-copy {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
               gap: .25rem 1rem; line-height: 1.45; overflow-wrap: anywhere; }}
.error-copy bdi {{ overflow-wrap: anywhere; }}
.error-copy > div {{ min-width: 0; }}
.retry-slot:empty {{ display: none; }}
.retry-ack {{ color: {INK_2}; font-size: .9rem; line-height: 1.45; margin: .35rem 0 .1rem 0; }}
.retry-ack b {{ color: {INK}; }}
.card-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(215px, 1fr)); gap: .7rem;
              margin: .4rem 0 1rem 0; }}
.card {{ background: {SURFACE}; border: 1px solid {GRID}; border-radius: 14px; padding: .75rem .9rem;
         display: flex; flex-direction: column; gap: .2rem; min-width: 0; }}
.card .top {{ display: flex; justify-content: space-between; align-items: center; gap: .5rem; }}
.card .emo {{ font-size: 1.45rem; line-height: 1; }}
.card .badge {{ font-weight: 700; border-radius: 999px; padding: .08rem .55rem; font-size: .82rem;
                white-space: nowrap; }}
.card .badge.low {{ background: {GREEN_TINT}; color: {GOOD_TEXT}; }}
.card .badge.high {{ background: {RED_TINT}; color: {BAD_TEXT}; }}
.card .badge.flat {{ background: {RAISED_SURFACE}; color: {INK_2}; }}
.card .name {{ color: {INK}; font-weight: 600; font-size: .93rem; line-height: 1.3; min-height: 2.6em;
               overflow: hidden; display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; }}
.card .name.he {{ direction: rtl; text-align: right; }}
.card .price {{ font-size: 1.55rem; font-weight: 650; color: {INK}; line-height: 1.15; }}
.card .price small {{ font-size: .8rem; color: {INK_2}; font-weight: 500; }}
.card .was {{ color: {INK_2}; font-size: .83rem; }}
.card .was s {{ color: {INK_2}; }}
.card .where {{ color: {INK_2}; font-size: .8rem; line-height: 1.4; }}
.card .where b {{ color: {INK}; font-weight: 600; }}

/* Phones */
@media (max-width: 640px) {{
  .block-container {{ padding-top: 3.2rem; }}
  .page-sub {{ display: none; }}
  .st-key-ov_pills [role="radiogroup"] {{
    flex-wrap: nowrap !important; overflow-x: auto !important; padding-bottom: .35rem;
    justify-content: flex-start !important; }}
  .st-key-ov_pills [role="radiogroup"] button {{
    flex: 0 0 auto !important; white-space: nowrap !important; }}
  .hero-number {{ font-size: 50px; }}
  .page-title {{ font-size: 1.7rem; }}
  div[data-testid="stHorizontalBlock"]:has(div[data-testid="stMetric"]) {{
    flex-direction: row !important; flex-wrap: wrap !important; gap: .6rem !important; }}
  div[data-testid="stHorizontalBlock"]:has(div[data-testid="stMetric"]) > div[data-testid="stColumn"] {{
    flex: 1 1 calc(50% - .3rem) !important; width: calc(50% - .3rem) !important;
    min-width: calc(50% - .3rem) !important; }}
  [data-testid="stMetricLabel"], [data-testid="stMetricLabel"] * {{ white-space: normal !important; overflow: visible !important; text-overflow: clip !important; }}
  div[data-testid="stMetricValue"] {{ font-size: 1.3rem; }}
  /* On phones the 11-page top nav folds into a bare ">>" icon: make it a labelled Menu button. */
  button[data-testid="stExpandSidebarButton"] {{
    width: auto !important; height: auto !important; padding: .3rem .85rem !important;
    border: 1px solid {AXIS} !important; border-radius: 999px !important;
    background: {SURFACE} !important; opacity: 1 !important; }}
  button[data-testid="stExpandSidebarButton"] > span {{ display: none !important; }}
  button[data-testid="stExpandSidebarButton"]::after {{
    content: "\\2630  Menu"; color: {INK}; font-size: .92rem; font-weight: 600; white-space: nowrap; }}
}}
</style>
"""


def inject_css() -> None:
    render_html(markup(_CSS))


def page_intro(title: str, subtitle: str | Markup) -> None:
    """Title and subtitle. A plain subtitle is escaped; pass ui.markup(...) to allow a link."""
    sub = subtitle if isinstance(subtitle, Markup) else esc(subtitle)
    render_html(
        markup(f"<div class='page-title'>{esc(title)}</div><div class='page-sub'>{sub}</div>")
    )


def section(title: str, subtitle: str | Markup | None = None) -> None:
    out = f"<div class='section-title'>{esc(title)}</div>"
    if subtitle:
        sub = subtitle if isinstance(subtitle, Markup) else esc(subtitle)
        out += f"<div class='section-sub'>{sub}</div>"
    render_html(markup(out))


def hero(number: str, label: str | Markup, sub_html: Markup | None = None) -> None:
    """Big number over a label. A plain label is escaped here; pass `sub_html` (and a
    label with Hebrew in it) as ui.markup(...)."""
    if sub_html is not None and not isinstance(sub_html, Markup):
        raise TypeError("hero sub_html needs ui.markup(...)")
    render_html(
        markup(
            f"<div class='hero'><span class='hero-number'>{esc(number)}</span>"
            f"<span class='hero-label'>{label if isinstance(label, Markup) else esc(label)}</span></div>"
            + (f"<div class='hero-sub'>{sub_html}</div>" if sub_html else "")
        )
    )


def stat_tiles(tiles: list[tuple[str, str, str | None]]) -> None:
    cols = st.columns(len(tiles))
    for col, (label, value, help_text) in zip(cols, tiles, strict=False):
        col.metric(label, value, help=help_text, border=True)


def legend(title: str, items: list[tuple[str, str]]) -> None:
    parts = [f"<span class='title'>{esc(title)}</span>"] if title else []
    parts += [
        f"<span><span class='dot' style='background:{c}'></span>{esc(lbl)}</span>"
        for lbl, c in items
    ]
    render_html(markup(f"<div class='legend'>{''.join(parts)}</div>"))


def ramp_legend(
    title: str, low: str, high: str, colors: tuple[str, ...], mid: str | None = None
) -> None:
    gradient = ", ".join(colors)
    mid_html = f"<span>· {esc(mid)}</span>" if mid else ""
    render_html(
        markup(
            f"<div class='legend'><span class='title'>{esc(title)}</span>"
            f"<span>{esc(low)}<span class='ramp' style='background:linear-gradient(90deg,{gradient})'></span>"
            f"{esc(high)}</span>{mid_html}</div>"
        )
    )


def cards(html_cards: list[Markup]) -> None:
    """A responsive grid of .card blocks, each built with ui.markup(...)."""
    if not all(isinstance(card, Markup) for card in html_cards):
        raise TypeError("cards need ui.markup(...) blocks")
    if html_cards:
        render_html(markup(f"<div class='card-grid'>{''.join(html_cards)}</div>"))


def chip(label: str, color: str) -> Markup:
    return markup(
        f"<span class='chip'><span class='d' style='background:{color}'></span>{esc(label)}</span>"
    )


def product_card(name: str, meta_html: Markup, emoji: str = "🛒", rtl_name: bool = True) -> None:
    if not isinstance(meta_html, Markup):
        raise TypeError("product_card meta needs ui.markup(...)")
    render_html(
        markup(
            f"<div class='pcard'><div class='emoji'>{esc(emoji)}</div><div>"
            f"<div class='pname' {'dir=rtl ' if rtl_name else ''}style='text-align:left'>{esc(name)}</div>"
            f"<div class='pmeta'>{meta_html}</div></div></div>"
        )
    )


# What failed, in Hebrew, keyed by the `where` text the pages pass to report_error.
_WHERE_EN = {
    "the deals scan": "deals",
    "pipeline status": "the data update status",
    "the processing timeline": "the processing history",
}
_WHERE_HE = {
    "this page": "את העמוד",
    "the store directory": "את רשימת החנויות",
    "the store list": "את רשימת החנויות",
    "the chain list": "את רשימת הרשתות",
    "the chain and store list": "את רשימת הרשתות והחנויות",
    "the search": "את תוצאות החיפוש",
    "the product search": "את תוצאות החיפוש",
    "the store search": "את תוצאות החיפוש בחנות",
    "this product's prices": "את מחירי המוצר",
    "promotions": "את המבצעים",
    "pipeline status": "את מצב עדכון הנתונים",
    "the processing timeline": "את ציר הזמן של העדכונים",
    "the staples' prices": "את מחירי מוצרי היסוד",
    "the price history": "את היסטוריית המחירים",
    "meat and cheese prices": "את מחירי הבשר והגבינות",
    "fruit and vegetable prices": "את מחירי הפירות והירקות",
    "the deals scan": "את המבצעים",
    "the product catalogue": "את קטלוג המוצרים",
    "the product catalogue and fruit and vegetable prices": (
        "את קטלוג המוצרים ומחירי הפירות והירקות"
    ),
}


# Only the file that actually failed can back the error card's freshness line. Each entry
# maps a page's failed source to its price file and the column holding the moment the store
# set the price. Do not take the newest of several files: that timestamp is from another
# source and would make a failed scan look fresher than it is. Unknown provenance omits it.
_PRICE_SOURCES: dict[str, tuple[tuple[str, str], ...]] = {
    "fruit and vegetable prices": (("produce_prices.parquet", "updated"),),
    "the deals scan": (("catalog_store_deals.parquet", "last_changed"),),
    "the product catalogue": (("catalog_store_deals.parquet", "last_changed"),),
}


def _price_data_at(where: str) -> datetime | None:
    """The newest actual price timestamp behind `where`, if the page is fed by price data.
    Unknown provenance returns None, and the card then makes no freshness claim."""
    sources = _PRICE_SOURCES.get(where)
    if not sources:
        return None
    newest: pd.Timestamp | None = None
    for name, column in sources:
        try:
            values = pd.read_parquet(os.path.join(CACHE_DIR, name), columns=[column])[column]
        except Exception:  # a missing or broken cache never breaks the error card
            continue
        stamps = pd.to_datetime(values, utc=True, errors="coerce").dropna()
        if stamps.empty:
            continue
        top = stamps.max()
        if newest is None or top > newest:
            newest = top
    return (
        newest.tz_convert(ZoneInfo("Asia/Jerusalem")).to_pydatetime()
        if newest is not None
        else None
    )


# Error-card widget keys are numbered per `where` inside one script run. app.py calls
# begin_run() at the top of every rerun, so a card's button keeps the same key (and the
# browser keeps focus on it) while two cards for the same `where` still get distinct keys.
# The counters live in session state so two visitors' reruns cannot advance each other's.
def begin_run() -> None:
    """Start a fresh widget-key sequence for this rerun. Call once at the top of the page."""
    # A card that was not on the page in the previous run is new here: forget its old
    # acknowledgement so a returning error card does not claim a retry it never started.
    seen = st.session_state.get("_error_card_seen") or set()
    for key in list(st.session_state.keys()):
        if isinstance(key, str) and key.startswith("retry-ack-") and key not in seen:
            del st.session_state[key]
    st.session_state["_error_card_seen"] = set()
    st.session_state["_error_card_slots"] = {}


def _retry_key(where: str) -> str:
    slots = st.session_state.setdefault("_error_card_slots", {})
    slot = slots.get(where, 0) + 1
    slots[where] = slot
    return f"retry-{where}" if slot == 1 else f"retry-{where}-{slot}"


def _retry_ack_key(where: str) -> str:
    """The acknowledgement belongs to one card, not to every card with the same `where`."""
    suffix = where.removeprefix("retry-")
    return f"retry-ack-{suffix}"


def _retry_clicked(ack_key: str, retry: Callable[[], object] | None) -> None:
    """Start the background job and remember which jobs it started. The acknowledgement
    lasts as long as the job is active, not for an arbitrary timer."""
    started = None
    if retry is not None:
        result = retry()
        if isinstance(result, (list, tuple)):
            started = list(result)
    st.session_state[ack_key] = started


def bilingual_alert(en: Markup, he: Markup) -> None:
    """One bilingual alert block: English left-to-right, Hebrew right-to-left, already
    escaped and isolated by the caller (every imported value goes through esc()/bdi())."""
    if not isinstance(en, Markup) or not isinstance(he, Markup):
        raise TypeError(
            "bilingual_alert needs ui.markup(...): escape values with ui.esc(...) first"
        )
    render_html(
        markup(
            "<div class='error-copy bilingual-alert' role='alert'>"
            f"<div lang='en' dir='ltr'>{en}</div>"
            f"<div lang='he' dir='rtl' style='text-align:right'>{he}</div></div>"
        )
    )


def error_card(
    where: str,
    retry: Callable[[], object] | None = None,
    retry_active: Callable[[list[str] | None], bool] | None = None,
) -> None:
    """Bilingual "this did not load" card with a Retry button. Says nothing technical.
    `retry` starts a background job and returns the job names it started; `retry_active`
    reports whether those jobs are still running. Unknown job state re-enables Retry instead
    of claiming a retry is still happening."""
    at = _price_data_at(where)
    if at:
        when = f"{at.day} {at:%b %Y, %H:%M}"
        en_msg = (
            f"Price data last updated: {when} (Israel time). Please try again in a few minutes."
        )
        he_msg = (
            f"נתוני המחירים עודכנו לאחרונה: <bdi>{at:%d.%m.%Y %H:%M}</bdi> (שעון ישראל). "
            "נסו שוב בעוד כמה דקות."
        )
    else:
        en_msg = "Please try again in a few minutes."
        he_msg = "נסו שוב בעוד כמה דקות."
    where_he = _WHERE_HE.get(where, "את הנתונים")
    where_en = _WHERE_EN.get(where, where)
    with st.container(border=True):
        render_html(
            markup(
                "<div class='error-copy' role='alert'>"
                "<div lang='en' dir='ltr'>"
                f"<b>We couldn't load {esc(where_en)} right now.</b> "
                f"{en_msg}</div>"
                "<div lang='he' dir='rtl' style='text-align:right'>"
                f"<b>לא הצלחנו לטעון {where_he} כרגע.</b> "
                f"{he_msg}</div></div>"
            )
        )
        # Errors are never cached, so the rerun asks the source again; pages fed by a
        # background job pass `retry` to restart that job. The same key is used for Retry
        # and Check again so the button keeps focus when the state changes.
        button_key = _retry_key(where)
        ack_key = _retry_ack_key(button_key)
        if retry is None:
            st.session_state.pop(ack_key, None)
        else:
            st.session_state.setdefault("_error_card_seen", set()).add(ack_key)
        ack = st.session_state.get(ack_key) if retry is not None else None
        # An empty list means a duplicate click found the worker already queued; let
        # retry_active(None) look at all retryable jobs in that case.
        jobs = ack if isinstance(ack, list) and ack else None
        active = bool(ack is not None and retry_active is not None and retry_active(jobs))
        ack_html = ""
        if ack is not None and retry_active is not None:
            if active:
                ack_html = (
                    "<div class='retry-ack error-copy' role='status'>"
                    "<div lang='en' dir='ltr'><b>Retry started in the background.</b> "
                    "It can take a few minutes.</div>"
                    "<div lang='he' dir='rtl' style='text-align:right'>"
                    "<b>הניסיון החוזר הופעל ברקע.</b> זה יכול לקחת כמה דקות.</div></div>"
                )
            else:
                ack_html = (
                    "<div class='retry-ack error-copy' role='status'>"
                    "<div lang='en' dir='ltr'><b>The last retry finished, but the data "
                    "still didn't load.</b> You can try again.</div>"
                    "<div lang='he' dir='rtl' style='text-align:right'>"
                    "<b>הניסיון החוזר האחרון הסתיים, אבל הנתונים עדיין לא נטענו.</b> "
                    "אפשר לנסות שוב.</div></div>"
                )
        # Always render the acknowledgement slot in the same position: the button below keeps
        # its element position (and browser focus) when the acknowledgement appears.
        render_html(markup(f"<div class='retry-slot'>{ack_html}</div>"))
        if active:
            st.button(
                "Check again · בדקו שוב",
                key=button_key,
                icon=":material/refresh:",
            )
        else:
            retry_kwargs = (
                {"on_click": _retry_clicked, "args": (ack_key, retry)} if retry is not None else {}
            )
            st.button(
                "Retry · נסו שוב",
                key=button_key,
                icon=":material/refresh:",
                **retry_kwargs,
            )


def report_error(err: Exception, where: str) -> None:
    """Full detail goes to the log; the visitor gets error_card."""
    log.error("could not load %s", where, exc_info=err)
    error_card(where)


def footer() -> None:
    render_html(
        markup(
            "<div class='footer'>"
            "Shelf prices, before club and coupon discounts. Data: the chains' own files, collected by "
            f"<a href='{PROJECT_SITE}' target='_blank'>Open Israeli Supermarkets</a> "
            f"(<a href='{PROJECT_GITHUB}' target='_blank'>GitHub</a>, "
            f"<a href='{API_DOCS}' target='_blank'>API</a>). "
            "Boundaries © <a href='https://www.openstreetmap.org/copyright' target='_blank'>"
            "OpenStreetMap contributors</a> (ODbL). "
            "<a href='https://ziondata.link/' target='_blank'>All projects</a>"
            "</div>"
        )
    )


# ===========================================================================
#  Colour helpers (OKLab interpolation for map fills)
# ===========================================================================


def _hex_rgb(hex_color: str) -> tuple[float, float, float]:
    h = hex_color.lstrip("#")
    return tuple(int(h[i : i + 2], 16) / 255 for i in (0, 2, 4))  # type: ignore[return-value]


def _to_lin(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _from_lin(c: float) -> float:
    c = max(0.0, min(1.0, c))
    return 12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055


def _oklab(rgb):
    r, g, b = (_to_lin(c) for c in rgb)
    l_ = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b) ** (1 / 3)
    m_ = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b) ** (1 / 3)
    s_ = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b) ** (1 / 3)
    return (
        0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
        1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
        0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_,
    )


def _from_oklab(lab):
    L, a, b = lab
    l_ = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3
    m_ = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3
    s_ = (L - 0.0894841775 * a - 1.2914855480 * b) ** 3
    r = 4.0767416621 * l_ - 3.3077115913 * m_ + 0.2309699292 * s_
    g = -1.2684380046 * l_ + 2.6097574011 * m_ - 0.3413193965 * s_
    bb = -0.0041960863 * l_ - 0.7034186147 * m_ + 1.7076147010 * s_
    return tuple(_from_lin(c) for c in (r, g, bb))


def _mix(c1: str, c2: str, t: float) -> list[int]:
    a, b = _oklab(_hex_rgb(c1)), _oklab(_hex_rgb(c2))
    lab = tuple(x + (y - x) * t for x, y in zip(a, b, strict=False))
    return [round(v * 255) for v in _from_oklab(lab)]


def diverging_rgb(value: float, limit: float) -> list[int]:
    """Green (cheaper) <- amber -> red (pricier), clamped at +-limit."""
    if value is None or not math.isfinite(value):
        return list(NO_DATA_RGB)
    t = max(-1.0, min(1.0, value / limit))
    return _mix(DIV_MID, DIV_LOW, -t) if t < 0 else _mix(DIV_MID, DIV_HIGH, t)


# One green -> amber -> red ramp for every shaded map, low to high: the same scale the
# diverging maps use (config.DIV_LOW / DIV_MID / DIV_HIGH), here with extra stops.
SEQ_GREEN_RED: tuple[str, ...] = (DIV_LOW, "#a9d66b", DIV_MID, "#ef8a4c", DIV_HIGH)


def seq_rgb(value: float, vmax: float, log: bool = True) -> list[int]:
    """Green-to-red sequential fill for a magnitude (log scale by default, since
    store counts run from 1 to a few hundred)."""
    if value is None or not math.isfinite(value) or vmax <= 0:
        return list(NO_DATA_RGB)
    t = math.log1p(max(value, 0)) / math.log1p(vmax) if log else value / vmax
    t = max(0.0, min(1.0, t))
    ramp = SEQ_GREEN_RED
    pos = t * (len(ramp) - 1)
    i = min(int(pos), len(ramp) - 2)
    return _mix(ramp[i], ramp[i + 1], pos - i)


# ===========================================================================
#  Maps
# ===========================================================================


_TIP_STYLE = {
    "backgroundColor": SURFACE,
    "color": INK,
    "border": f"1px solid {GRID}",
    "borderRadius": "8px",
    "padding": "8px 10px",
}
# deck.gl shows a field's value as text (it escapes any HTML in it), so a tooltip is a fixed
# template with slots: a title (_t), a sub-line (_s) and up to TIP_ROWS label/value rows
# (_k0/_v0 ...). Every layer of every map fills the same slots, so a map can mix area shapes
# and store dots. Hebrew in a value is wrapped in Unicode isolates (ui.iso), not <bdi>.
TIP_ROWS = 10
_TIP_BODY = "".join(
    f"<div style='display:{{_d{i}}}'><span style='color:{INK_2}'>{{_k{i}}}</span>&nbsp; {{_v{i}}}</div>"
    for i in range(TIP_ROWS)
)
MAP_TIP = {
    "html": (
        f'<div style="font-family:{FONT};font-size:13px;line-height:1.5;max-width:340px">'
        "<div style='font-weight:650;font-size:14px'>{_t}</div>"
        f"<div style='color:{INK_2};display:{{_sd}};margin-bottom:2px'>{{_s}}</div>"
        + _TIP_BODY
        + "</div>"
    ),
    "style": _TIP_STYLE,
}


def tip_fields(
    title: str, rows: list[tuple[str, str]], sub: str = "", prefix: str = "_"
) -> dict[str, str]:
    """Plain-text values for the MAP_TIP slots. Empty rows are hidden."""
    rows = [(k, v) for k, v in rows if v not in (None, "")][:TIP_ROWS]
    out = {"_t": title, "_s": sub, "_sd": "block" if sub else "none"}
    for i in range(TIP_ROWS):
        k, v = rows[i] if i < len(rows) else ("", "")
        out[f"_k{i}"], out[f"_v{i}"], out[f"_d{i}"] = k, v, "block" if v else "none"
    return out


def tooltip_html(rows: list[tuple[str, str]], title: str | None = None) -> dict:
    """An area tooltip *template* for choropleth(): `{column}` placeholders are filled from
    each area's row when the layer is built. The title "{area}" also gets the area's
    Hebrew name underneath. Values are plain text (a row's value may be "{a} · {b}")."""
    return {"rows": rows, "title": title or "", "sub": "{area_he}" if title == "{area}" else ""}


_HEBREW_FIELDS = {"area_he", "places", "cheapest_city", "cheapest_store"}


def _fill(template: str, row: dict) -> str:
    return re.sub(r"{(\w+)}", lambda m: str(row.get(m.group(1), "")), template)


def _clean(v: object) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return ""
    if isinstance(v, float) and v == int(v):
        return f"{int(v):,}"
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}"
    return str(v)


def choropleth(values: pd.DataFrame, *, tooltip: dict, fill_alpha: int = 225) -> list[pdk.Layer]:
    """Municipal areas shaded by `values["_fill"]` (an RGB list per area_id),
    over a faint outline of every other area so the country stays legible.
    Tooltip placeholders ({column}) are read from `values`."""
    import data as D  # local: ui stays importable without the data layer

    parts = D.area_parts()
    if parts.empty:
        return []
    rows_t, title_t, sub_t = tooltip["rows"], tooltip["title"], tooltip["sub"]
    texts = [title_t, sub_t] + [v for _, v in rows_t]
    fields = {f for t in texts for f in re.findall(r"{(\w+)}", t)}
    keep = ["area_id", "_fill"] + [c for c in values.columns if c in fields]
    shaded = parts.merge(values[keep].drop_duplicates("area_id"), on="area_id")
    tips = []
    for r in shaded.drop(columns=["polygon"]).to_dict("records"):
        vals = {
            c: (iso(_clean(r.get(c))) if c in _HEBREW_FIELDS else _clean(r.get(c))) for c in fields
        }
        tips.append(
            tip_fields(
                _fill(title_t, vals),
                [(k, _fill(v, vals)) for k, v in rows_t],
                _fill(sub_t, vals),
            )
        )
    shaded = pd.concat([shaded.reset_index(drop=True), pd.DataFrame(tips)], axis=1)
    shaded["_c"] = shaded["_fill"].map(lambda c: [int(x) for x in c][:3] + [fill_alpha])
    # area_id stays in, so a click can say which area it was on.
    shaded = shaded[["polygon", "_c", "area_id"] + list(tips[0])] if tips else shaded
    outline = pdk.Layer(
        "PolygonLayer",
        data=parts[["polygon"]],
        get_polygon="polygon",
        filled=True,
        get_fill_color=[255, 255, 255, 6],
        stroked=True,
        get_line_color=[110, 110, 110, 120],
        line_width_min_pixels=0.6,
        pickable=False,
    )
    layer = pdk.Layer(
        "PolygonLayer",
        id="towns",  # the id a map click reports its selection under
        data=shaded,
        get_polygon="polygon",
        get_fill_color="_c",
        stroked=True,
        get_line_color=[14, 14, 14, 235],
        line_width_min_pixels=0.8,
        pickable=True,
        auto_highlight=True,
        highlight_color=[255, 255, 255, 70],
    )
    return [outline, layer]


def hood_choropleth(
    values: pd.DataFrame, *, tooltip: dict, polygons: pd.DataFrame, carry: tuple[str, ...] = ()
) -> list[pdk.Layer]:
    """Neighbourhood polygons shaded by values["_fill"] (an RGB list per `hood`), over faint
    outlines of every neighbourhood in polygons. Clicks on a shaded one report its `hood` (and
    the `carry` columns, such as its town) under the "hoods" layer (see map_deck's on_select)."""
    fields = {
        f
        for t in [tooltip["title"], tooltip["sub"]] + [v for _, v in tooltip["rows"]]
        for f in re.findall(r"{(\w+)}", t)
    }
    keep = ["hood", "_fill"] + [c for c in values.columns if c in fields or c in carry]
    shaded = polygons.merge(values[keep].drop_duplicates("hood"), on="hood")
    if shaded.empty:
        return []
    tips = []
    for r in shaded.drop(columns=["polygon"]).to_dict("records"):
        vals = {c: _clean(r.get(c)) for c in fields}
        tips.append(
            tip_fields(
                _fill(tooltip["title"], vals),
                [(k, _fill(v, vals)) for k, v in tooltip["rows"]],
                _fill(tooltip["sub"], vals),
            )
        )
    shaded = pd.concat([shaded.reset_index(drop=True), pd.DataFrame(tips)], axis=1)
    shaded["_c"] = shaded["_fill"].map(lambda c: [int(x) for x in c][:3] + [225])
    outlines = pdk.Layer(
        "PolygonLayer",
        data=polygons[["polygon"]],
        get_polygon="polygon",
        filled=False,
        stroked=True,
        get_line_color=[110, 110, 110, 90],
        line_width_min_pixels=0.4,
        pickable=False,
    )
    carried = [c for c in carry if c in shaded.columns]
    return [
        outlines,
        pdk.Layer(
            "PolygonLayer",
            id="hoods",
            data=shaded[["polygon", "_c", "hood"] + carried + list(tips[0])],
            get_polygon="polygon",
            get_fill_color="_c",
            stroked=True,
            get_line_color=[14, 14, 14, 235],
            line_width_min_pixels=0.8,
            pickable=True,
            auto_highlight=True,
            highlight_color=[255, 255, 255, 70],
        ),
    ]


def store_tip(
    r: dict,
    *,
    price: float | None = None,
    unit: str = "",
    median: float | None = None,
    date: object = None,
    extra: list[tuple[str, str]] | None = None,
) -> dict[str, str]:
    """Everything worth knowing about one store, as tooltip slots. `r` is a row of
    D.stores_df() (or a price table joined to it); price/median/date are for price maps;
    `extra` rows (label, text) go first, for what a map is about (a discount, a basket total)."""
    import data as D  # local: ui stays importable without the data layer

    def val(k: str) -> str:
        v = r.get(k)
        return "" if v is None or (isinstance(v, float) and not math.isfinite(v)) else str(v)

    banner, brand = val("banner"), val("brand")
    he_name, city, city_en = val("store_name"), val("city"), val("city_en")
    rows: list[tuple[str, str]] = list(extra or [])
    if price is not None and math.isfinite(price):
        rows.append(("Price", f"{ils(price)}{unit}"))
        if median is not None and math.isfinite(median) and median > 0:
            rel = (price / median - 1) * 100
            rows.append(("vs. median", f"{pct(rel, 1)} (median {ils(median)}{unit})"))
        if date is not None and not pd.isna(date):
            rows.append(("Price set", pd.Timestamp(date).strftime("%-d %b %Y")))
    rows.append(("Chain", brand))
    if banner and banner != brand:
        rows.append(("Banner", banner))
    rows.append(("Town", plain_bilingual(city_en, city)))
    if val("address"):
        rows.append(("Address", iso(val("address"))))
    feed_at = r.get("feed_at")
    if feed_at is not None and not pd.isna(feed_at):
        late = " (stale feed)" if r.get("is_live", True) is False else ""
        rows.append(("Price feed", f"newest file {D.ago(pd.Timestamp(feed_at))}{late}"))
    prod = r.get("products")
    if prod is not None and not pd.isna(prod) and float(prod) > 0:
        rows.append(("On file", f"about {float(prod):,.0f} products"))
    return tip_fields(val("store_en") or banner, rows, iso(he_name))


def store_dots(
    df: pd.DataFrame,
    *,
    fill=None,
    tips: list[dict] | None = None,
    radius: float = 150,
    outline: tuple[int, int, int, int] = (14, 14, 14, 220),
) -> list[pdk.Layer]:
    """One pickable dot per store (positioned around its town centre; see
    data._spread), each with a full tooltip. `df` needs dot_lat/dot_lon; `fill` is one
    RGBA colour or a list per row; `tips` the tooltip HTML per row (default: store_tip)."""
    ok = (df["dot_lat"].notna() & df["dot_lon"].notna()).to_numpy()
    if not ok.any():
        return []
    d = df[ok]
    if tips is None:
        tips = [store_tip(r) for r in d.to_dict("records")]
    else:
        tips = [t for t, keep in zip(tips, ok, strict=False) if keep]
    col = fill if fill is not None else [235, 235, 235, 200]
    if isinstance(col, list) and col and isinstance(col[0], (list, tuple)):
        cols = [list(c)[:3] + [235] for c, keep in zip(col, ok, strict=False) if keep]
    else:
        cols = [col] * len(d)
    data = pd.concat(
        [
            pd.DataFrame(
                {
                    "lat": d["dot_lat"].astype(float).to_numpy(),
                    "lon": d["dot_lon"].astype(float).to_numpy(),
                    "_c": cols,
                }
            ),
            pd.DataFrame(tips),
        ],
        axis=1,
    )
    return [
        pdk.Layer(
            "ScatterplotLayer",
            data=data,
            get_position="[lon, lat]",
            get_fill_color="_c",
            get_radius=radius,
            radius_min_pixels=3,
            radius_max_pixels=11,
            stroked=True,
            get_line_color=list(outline),
            line_width_min_pixels=0.8,
            pickable=True,
            auto_highlight=True,
            highlight_color=[255, 255, 255, 120],
        )
    ]


def map_deck(
    layers: list[pdk.Layer],
    *,
    tooltip: dict | None = None,  # kept for old callers: every map uses MAP_TIP
    height: int = 600,
    lat: float = ISRAEL_VIEW["lat"],
    lon: float = ISRAEL_VIEW["lon"],
    zoom: float = ISRAEL_VIEW["zoom"],
    key: str | None = None,
    on_select: Callable[[], None] | None = None,
) -> Any:
    """Draw a deck. With `on_select`, a click calls it before the page reruns; the click's
    selection is then in st.session_state[key] (see the "towns" layer of choropleth)."""
    deck = pdk.Deck(
        map_provider="carto",
        map_style=pdk.map_styles.CARTO_DARK,
        initial_view_state=pdk.ViewState(
            latitude=lat, longitude=lon, zoom=zoom, pitch=0, bearing=0
        ),
        layers=layers,
        tooltip=MAP_TIP,
    )
    kwargs = {"height": height}
    if key:
        kwargs["key"] = key
    if on_select is not None:
        kwargs.update(on_select=on_select, selection_mode="single-object")
    return st.pydeck_chart(deck, **kwargs)


def fit_view(df: pd.DataFrame, height: int = 520, width: int = 480) -> dict:
    """Centre and zoom that fit the areas' bounds (or the points) in a map of
    about height x width pixels (falls back to all of Israel)."""
    if {"lat0", "lat1", "lon0", "lon1"} <= set(df.columns):
        b = df.dropna(subset=["lat0", "lat1", "lon0", "lon1"])
        if b.empty:
            return dict(ISRAEL_VIEW)
        lat0, lat1, lon0, lon1 = b["lat0"].min(), b["lat1"].max(), b["lon0"].min(), b["lon1"].max()
    else:
        pts = df.dropna(subset=["lat", "lon"])
        if pts.empty:
            return dict(ISRAEL_VIEW)
        lat0, lat1 = pts["lat"].min(), pts["lat"].max()
        lon0, lon1 = pts["lon"].min(), pts["lon"].max()
    lat_span = max(lat1 - lat0, 0.03) * 1.2 * 1.25  # Mercator stretch at ~32°N, plus margin
    lon_span = max(lon1 - lon0, 0.03) * 1.25
    # The map draws 512 * 2^zoom pixels per 360 degrees of longitude.
    zoom_h = math.log2(height / lat_span * 360 / 512)
    zoom_w = math.log2(width / lon_span * 360 / 512)
    zoom = float(np.clip(min(zoom_h, zoom_w), 5.5, 12.0))
    return dict(lat=(lat0 + lat1) / 2, lon=(lon0 + lon1) / 2, zoom=zoom)


def with_coords(df: pd.DataFrame) -> pd.DataFrame:
    """`df` (needs store_id) with the store directory's dot_lat/dot_lon/area_id (and
    tooltip fields) added where it lacks them. Stores the directory doesn't know get NaN and are skipped by the
    map layers, so a missing coordinate never raises."""
    import data as D  # local: ui stays importable without the data layer

    wanted = ("dot_lat", "dot_lon", "area_id", "city_en", "store_en", "address", "feed_at")
    need = [c for c in wanted if c not in df.columns]
    if not need or "store_id" not in df.columns:
        return df
    sd = D.stores_df()
    if "store_id" not in sd.columns:
        return df
    have = [c for c in need if c in sd.columns]
    return df.merge(sd[["store_id", *have]].drop_duplicates("store_id"), on="store_id", how="left")


def dots_map(
    stores: pd.DataFrame, *, fill: list, tips: list[dict], key: str, height: int = 520
) -> int:
    """A map of one coloured, pickable dot per store, zoomed to fit them. `stores` needs
    dot_lat/dot_lon (see with_coords); `fill` and `tips` hold one entry per row. Rows
    without coordinates are skipped. Returns how many dots were drawn (0: nothing drawn)."""
    layers = store_dots(stores, fill=fill, tips=tips, outline=(235, 235, 235, 170))
    if not layers:
        return 0
    pts = stores.dropna(subset=["dot_lat", "dot_lon"]).rename(
        columns={"dot_lat": "lat", "dot_lon": "lon"}
    )
    map_deck(layers, height=height, key=key, **fit_view(pts, height=height))
    return len(pts)


def gap_map(
    stores: pd.DataFrame,
    *,
    key: str,
    title: str,
    typical: float | None = None,
    unit: str = "",
    height: int = 560,
) -> bool:
    """Towns shaded by the typical gap to the national typical price.
    `stores`: one row per store with store_id, vs (percent against the national typical;
    negative is cheaper), the store directory's columns, and optionally price/updated
    (with `typical` and `unit`) for a per-store price. Returns False when there is nothing
    to draw (the caller can say so)."""
    import data as D  # local: ui stays importable without the data layer

    s = with_coords(stores).dropna(subset=["vs"]).drop_duplicates("store_id")
    if s.empty:
        return False
    priced = "price" in s.columns and typical is not None and math.isfinite(typical)
    agg = {"vs": ("vs", "median"), "best": ("vs", "min"), "stores": ("store_id", "nunique")}
    if priced:
        agg |= {"median": ("price", "median"), "min": ("price", "min")}
    areas = (
        s.dropna(subset=["area_id"])
        .groupby("area_id")
        .agg(**agg)
        .reset_index()
        .merge(D.area_meta(), on="area_id", how="left")
    )
    limit = 10.0
    if not areas.empty:
        limit = min(30.0, max(5.0, float(areas["vs"].abs().quantile(0.9))))
    layers: list = []
    if not areas.empty:
        areas["_fill"] = areas["vs"].map(lambda v: diverging_rgb(v, limit))
        areas["_vs"] = areas["vs"].map(lambda v: pct(v, 1))
        if priced:
            areas["_med"] = areas["median"].map(lambda v: f"{ils(v)}{unit}")
            areas["_min"] = areas["min"].map(lambda v: f"{ils(v)}{unit}")
            rows = [("Typical", "{_med}"), ("vs. national", "{_vs}"), ("Cheapest", "{_min}")]
        else:
            areas["_best"] = areas["best"].map(lambda v: pct(v, 1))
            rows = [("Typical store", "{_vs}"), ("Cheapest store", "{_best}")]
        tip = tooltip_html(rows + [("Stores", "{stores}")], title="{area}")
        layers += choropleth(areas, tooltip=tip)
    else:
        return False
    ramp_legend(
        title,
        f"cheaper ({pct(-limit)})",
        f"pricier ({pct(limit)})",
        (DIV_LOW, DIV_MID, DIV_HIGH),
        mid="unshaded = no store in a mapped town",
    )
    map_deck(layers, height=height, key=key, **fit_view(areas))
    return True


# ===========================================================================
#  Charts
# ===========================================================================


def _axis_y(**kw) -> alt.Axis:
    base = dict(
        labelColor=INK, labelLimit=320, ticks=False, domain=False, labelPadding=8, labelFontSize=12
    )
    base.update(kw)
    return alt.Axis(**base)


def _axis_x(**kw) -> alt.Axis:
    base = dict(
        labelColor=INK_2,
        titleColor=INK_2,
        titleFontWeight="normal",
        gridColor=GRID,
        domainColor=AXIS,
        tickColor=AXIS,
        labelFontSize=11,
    )
    base.update(kw)
    return alt.Axis(**base)


def _show(chart: alt.Chart | alt.LayerChart) -> None:
    chart = chart.configure(background="transparent", font=FONT).configure_view(strokeWidth=0)
    st.altair_chart(chart, theme=None, width="stretch")


def hbar_chart(
    df: pd.DataFrame,
    *,
    label: str,
    value: str,
    value_title: str,
    tooltip: list,
    fmt: str = ",.0f",
    axis_fmt: str = "~s",
    keep_order: bool = False,
    show_values: bool = True,
) -> None:
    """Ranked horizontal bars in one neutral grey, value at the bar end."""
    if df.empty:
        st.caption("Nothing to chart.")
        return
    order = (
        df[label].tolist() if keep_order else alt.EncodingSortField(field=value, order="descending")
    )
    base = alt.Chart(df).encode(
        y=alt.Y(f"{label}:N", sort=order, title=None, axis=_axis_y()),
        x=alt.X(f"{value}:Q", title=value_title, axis=_axis_x(format=axis_fmt, tickMinStep=1)),
        tooltip=tooltip,
    )
    chart = base.mark_bar(color=NEUTRAL, cornerRadiusEnd=4, size=14)
    if show_values:
        chart = chart + base.mark_text(align="left", dx=5, color=INK_2, fontSize=11).encode(
            text=alt.Text(f"{value}:Q", format=fmt)
        )
    _show(chart.properties(height=26 * len(df) + 44))


def range_chart(
    df: pd.DataFrame,
    *,
    label: str = "banner",
    low: str = "min",
    mid: str = "median",
    high: str = "max",
    tooltip: list,
    x_title: str = "Shelf price (₪)",
    reference: float | None = None,
    reference_label: str = "typical",
    color: str | None = None,
    color_domain: list | None = None,
    color_range: list | None = None,
    mid_suffix: str = "",
) -> None:
    """Per row: a hairline from cheapest to dearest store, a dot at the median,
    the median's price as a label. Optional dashed reference line."""
    if df.empty:
        st.caption("Nothing to chart.")
        return
    df = df.assign(_mid_label=df[mid].map(lambda v: ils(v) + mid_suffix))
    order = df[label].tolist()
    lo = float(df[low].min())
    hi = float(df[high].max())
    if reference is not None and math.isfinite(reference):
        lo, hi = min(lo, reference), max(hi, reference)
    pad = (hi - lo) * 0.08 or hi * 0.1 or 1
    x_scale = alt.Scale(domain=[max(0, lo - pad), hi + pad * 2.2], nice=False, zero=False)
    base = alt.Chart(df).encode(
        y=alt.Y(f"{label}:N", sort=order, title=None, axis=_axis_y()), tooltip=tooltip
    )
    rule = base.mark_rule(color=RULE_GREY, strokeWidth=2, strokeCap="round").encode(
        x=alt.X(f"{low}:Q", scale=x_scale, title=x_title, axis=_axis_x(format=",.2f")),
        x2=f"{high}:Q",
    )
    ends = base.mark_tick(color=TICK_GREY, thickness=2, size=10).encode(
        x=f"{low}:Q"
    ) + base.mark_tick(color=TICK_GREY, thickness=2, size=10).encode(x=f"{high}:Q")
    if color:
        dot = base.mark_circle(size=110, opacity=1, stroke=SURFACE, strokeWidth=2).encode(
            x=f"{mid}:Q",
            color=alt.Color(
                f"{color}:N", scale=alt.Scale(domain=color_domain, range=color_range), legend=None
            ),
        )
    else:
        dot = base.mark_circle(
            color=NEUTRAL, size=110, opacity=1, stroke=SURFACE, strokeWidth=2
        ).encode(x=f"{mid}:Q")
    text = base.mark_text(align="left", dx=8, color=INK_2, fontSize=11).encode(
        x=f"{high}:Q", text="_mid_label:N"
    )
    layers = [rule, ends, dot, text]
    if reference is not None and math.isfinite(reference):
        ref = alt.Chart(
            pd.DataFrame({"x": [reference], "t": [f"{reference_label} ₪{reference:,.2f}"]})
        )
        layers.insert(
            0, ref.mark_rule(color=INK_2, strokeDash=[4, 4], strokeWidth=1).encode(x="x:Q")
        )
        layers.append(
            ref.mark_text(
                align="left", dx=4, dy=-6, color=INK_2, fontSize=11, baseline="bottom"
            ).encode(x="x:Q", y=alt.value(0), text="t:N")
        )
    _show(alt.layer(*layers).properties(height=26 * len(df) + 50))


def diverging_bars(
    df: pd.DataFrame,
    *,
    label: str,
    value: str,
    tooltip: list,
    x_title: str,
    fmt: str = "+.1f",
    suffix: str = "%",
) -> None:
    """Deviation bars from zero: green = cheaper than typical, red = pricier."""
    if df.empty:
        st.caption("Nothing to chart.")
        return
    d = df.copy()
    d["_side"] = np.where(d[value] < 0, "Cheaper than typical", "Pricier than typical")
    d["_txt"] = d[value].map(lambda v: f"{v:{fmt}}{suffix}".replace("-", "−"))
    lim = float(d[value].abs().max()) * 1.25 or 1
    base = alt.Chart(d).encode(
        y=alt.Y(f"{label}:N", sort=d[label].tolist(), title=None, axis=_axis_y()),
        tooltip=tooltip,
    )
    bars = base.mark_bar(size=14, cornerRadiusEnd=4).encode(
        x=alt.X(
            f"{value}:Q",
            title=x_title,
            scale=alt.Scale(domain=[-lim, lim]),
            axis=_axis_x(format="+~f", tickCount=7),
        ),
        color=alt.Color(
            "_side:N",
            scale=alt.Scale(
                domain=["Cheaper than typical", "Pricier than typical"], range=[DIV_LOW, DIV_HIGH]
            ),
            legend=None,
        ),
    )
    txt_neg = (
        base.transform_filter(alt.datum[value] < 0)
        .mark_text(align="right", dx=-5, color=INK_2, fontSize=11)
        .encode(x=f"{value}:Q", text="_txt:N")
    )
    txt_pos = (
        base.transform_filter(alt.datum[value] >= 0)
        .mark_text(align="left", dx=5, color=INK_2, fontSize=11)
        .encode(x=f"{value}:Q", text="_txt:N")
    )
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=AXIS, strokeWidth=1).encode(x="x:Q")
    _show(alt.layer(zero, bars, txt_neg, txt_pos).properties(height=26 * len(d) + 44))


def heatmap(
    df: pd.DataFrame,
    *,
    x: str,
    y: str,
    value: str,
    x_order: list,
    y_order: list,
    tooltip: list,
    limit: float = 30,
    x_title: str | None = None,
) -> None:
    """Diverging cells (green cheaper, gray typical, red pricier), 2px gaps."""
    if df.empty:
        st.caption("Nothing to chart.")
        return
    chart = (
        alt.Chart(df)
        .mark_rect(cornerRadius=3, stroke=SURFACE, strokeWidth=2)
        .encode(
            x=alt.X(
                f"{x}:N",
                sort=x_order,
                title=x_title,
                axis=alt.Axis(
                    labelColor=INK,
                    labelAngle=-38,
                    labelLimit=190,
                    ticks=False,
                    domain=False,
                    orient="top",
                    labelFontSize=11,
                    titleColor=INK_2,
                ),
            ),
            y=alt.Y(f"{y}:N", sort=y_order, title=None, axis=_axis_y()),
            color=alt.Color(
                f"{value}:Q",
                scale=alt.Scale(
                    domain=[-limit, 0, limit],
                    range=[DIV_LOW, DIV_MID, DIV_HIGH],
                    clamp=True,
                    interpolate="lab",
                ),
                legend=None,
            ),
            tooltip=tooltip,
        )
        .properties(height=max(260, 27 * len(y_order) + 150))
    )
    _show(chart)


def histogram(
    values: pd.Series, *, title: str, reference: float | None = None, maxbins: int = 30
) -> None:
    d = pd.DataFrame({"v": values.astype(float)})
    bars = (
        alt.Chart(d)
        .mark_bar(
            color=NEUTRAL,
            cornerRadiusTopLeft=3,
            cornerRadiusTopRight=3,
            stroke=SURFACE,
            strokeWidth=1,
        )
        .encode(
            x=alt.X("v:Q", bin=alt.Bin(maxbins=maxbins), title=title, axis=_axis_x(format=",.2f")),
            y=alt.Y(
                "count():Q",
                title="Stores",
                axis=_axis_x(domain=False, ticks=False, format="d", tickMinStep=1),
            ),
            tooltip=[
                alt.Tooltip("v:Q", bin=alt.Bin(maxbins=maxbins), title="Price (₪)", format=",.2f"),
                alt.Tooltip("count():Q", title="Stores"),
            ],
        )
    )
    layers = [bars]
    if reference is not None and math.isfinite(reference):
        ref = alt.Chart(pd.DataFrame({"x": [reference], "t": [f"typical ₪{reference:,.2f}"]}))
        layers += [
            ref.mark_rule(color=INK, strokeDash=[4, 4]).encode(x="x:Q"),
            ref.mark_text(align="left", dx=5, dy=4, baseline="top", color=INK, fontSize=11).encode(
                x="x:Q", y=alt.value(0), text="t:N"
            ),
        ]
    _show(alt.layer(*layers).properties(height=240))


def time_heatmap(
    df: pd.DataFrame, *, x: str, y: str, value: str, tooltip: list, value_title: str
) -> None:
    """Sequential green on dark: near-zero recedes into the surface, more = brighter."""
    if df.empty:
        st.caption("Nothing to chart.")
        return
    y_order = df.groupby(y)[value].sum().sort_values(ascending=False).index.tolist()
    vmax = float(df[value].max()) or 1
    chart = (
        alt.Chart(df)
        .mark_rect(cornerRadius=2, stroke=SURFACE, strokeWidth=1.5)
        .encode(
            x=alt.X(
                f"{x}:T",
                title=None,
                axis=_axis_x(format="%a %H:%M", labelAngle=0, grid=False, tickCount=8),
            ),
            y=alt.Y(f"{y}:N", sort=y_order, title=None, axis=_axis_y(labelFontSize=11)),
            color=alt.condition(
                alt.datum[value] > 0,
                alt.Color(
                    f"{value}:Q",
                    scale=alt.Scale(
                        domain=[0, vmax], range=list(reversed(SEQ_GREEN[2:])), type="sqrt"
                    ),
                    legend=None,
                    title=value_title,
                ),
                alt.value(EMPTY_CELL),
            ),
            tooltip=tooltip,
        )
        .properties(height=18 * len(y_order) + 40)
    )
    _show(chart)


def column_chart(
    df: pd.DataFrame,
    *,
    x: str,
    y: str,
    y_title: str,
    tooltip: list,
    temporal: bool = True,
    height: int = 220,
    fmt: str = "~s",
) -> None:
    chart = (
        alt.Chart(df)
        .mark_bar(color=NEUTRAL, cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X(
                f"{x}:{'T' if temporal else 'O'}",
                title=None,
                axis=_axis_x(format="%a %H:%M", labelAngle=0, grid=False, tickCount=8)
                if temporal
                else _axis_x(labelAngle=0, grid=False),
            ),
            y=alt.Y(f"{y}:Q", title=y_title, axis=_axis_x(domain=False, ticks=False, format=fmt)),
            tooltip=tooltip,
        )
        .properties(height=height)
    )
    _show(chart)
