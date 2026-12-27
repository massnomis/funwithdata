"""
Application configuration: API endpoints, cache TTLs, places, operator names
and the colour palette.

Keep this module dependency-free so any other module can import it without
side effects.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------

API_BASE_URL: Final[str] = "https://open-bus-stride-api.hasadna.org.il"

# Per-attempt safety net. Most Stride calls answer in well under a second, but
# the service has slow spells; better to fail visibly than hang a page forever.
REQUEST_TIMEOUT_SEC: Final[int] = 12
# One logical GET (all its retries together) never waits longer than this, and
# one paged list read never waits longer than the list deadline. A slow or
# down Stride therefore gives the visitor a labelled error in seconds, not
# minutes, however the calls fan out.
REQUEST_DEADLINE_SEC: Final[float] = 20.0
LIST_DEADLINE_SEC: Final[float] = 60.0
# After this many logical GETs fail in a row, stop calling Stride for a short
# spell instead of every page retrying it at once. One trial call is let
# through after the spell; success closes the circuit again.
CIRCUIT_FAILURES: Final[int] = 3
CIRCUIT_OPEN_SEC: Final[float] = 30.0

# The Stride API rejects `limit > 15000` with HTTP 500 ("due to abuse..."), so
# list calls page at 10000.
BATCH_SIZE: Final[int] = 10_000
HARD_PAGE_LIMIT: Final[int] = 50

# ---------------------------------------------------------------------------
# Caching
# ---------------------------------------------------------------------------
# st.cache_data is shared by every visitor, so a busy page still makes at most
# one fetch (up to 4 pages) per distinct view per TTL window.

CACHE_TTL_REFERENCE_SEC: Final[int] = 60 * 60 * 12  # stops list (per day)
CACHE_TTL_ROUTES_SEC: Final[int] = 60 * 10  # re-read routes file from disk
CACHE_TTL_SHAPE_SEC: Final[int] = 60 * 60  # route shapes / timetables
CACHE_TTL_LIVE_SEC: Final[int] = 10  # live vehicle positions
# Auto-refresh cadence. Upstream load stays bounded however many visitors
# watch: every live fetch goes through st.cache_data (shared by all
# sessions), so each distinct view costs at most one fetch (up to 4 pages)
# per CACHE_TTL_LIVE_SEC window, not one per visitor per refresh. Load is
# bounded by the number of distinct views, not by visitor count.
LIVE_REFRESH_EVERY: Final[str] = "15s"

DISK_CACHE_DIR: Final[str] = "data"
DISK_CACHE_KEEP_DAYS: Final[int] = 3

# ---------------------------------------------------------------------------
# Geography (Israel)
# ---------------------------------------------------------------------------

ISRAEL_TIMEZONE: Final[str] = "Asia/Jerusalem"

# Validation envelope; GPS points outside this box are dropped as junk.
ISRAEL_LAT_RANGE: Final[tuple[float, float]] = (29.0, 34.0)
ISRAEL_LON_RANGE: Final[tuple[float, float]] = (34.0, 36.0)


@dataclass(frozen=True)
class Place:
    name: str
    lat: float
    lon: float
    zoom: float = 12.6
    radius_km: float | None = 4.0  # None = the whole country (no bounding box)
    view_lon: float | None = None  # where the map opens, if not on lon (a coastal city's sea)

    @property
    def is_country(self) -> bool:
        return self.radius_km is None


PLACES: Final[dict[str, Place]] = {
    p.name: p
    for p in (
        Place("All of Israel", 32.0, 35.0, zoom=7.15, radius_km=None),
        Place("Tel Aviv-Yafo", 32.0853, 34.7818, view_lon=34.7930),
        Place("Jerusalem", 31.7780, 35.2100),
        Place("Haifa", 32.8000, 35.0000),
        Place("Be'er Sheva", 31.2529, 34.7914),
        Place("Rishon LeZion", 31.9730, 34.7925),
        Place("Petah Tikva", 32.0840, 34.8878),
        Place("Bnei Brak", 32.0807, 34.8338),
        Place("Netanya", 32.3215, 34.8532),
        Place("Ashdod", 31.8014, 34.6435),
        Place("Eilat", 29.5577, 34.9519, zoom=13.0, radius_km=3.0),
    )
}

# Hebrew names for the areas above, shown beside the English in the area
# boxes so typing Hebrew filters them too. Values stay the English keys,
# so shared links (?area=Jerusalem) keep working.
PLACE_NAMES_HE: Final[dict[str, str]] = {
    "All of Israel": "כל ישראל",
    "Tel Aviv-Yafo": "תל אביב יפו",
    "Jerusalem": "ירושלים",
    "Haifa": "חיפה",
    "Be'er Sheva": "באר שבע",
    "Rishon LeZion": "ראשון לציון",
    "Petah Tikva": "פתח תקווה",
    "Bnei Brak": "בני ברק",
    "Netanya": "נתניה",
    "Ashdod": "אשדוד",
    "Eilat": "אילת",
}

DEFAULT_PLACE: Final[str] = "Tel Aviv-Yafo"
# The one spelling used everywhere (the feed says "Tel Aviv Yafo", "Tel Aviv-Jaffa", ...).
CITY_TEL_AVIV: Final[str] = "Tel Aviv-Yafo"
LEGACY_PLACE_NAMES: Final[dict[str, str]] = {"Tel Aviv": "Tel Aviv-Yafo"}  # old links keep working

# "Near me": the area around the visitor's own location (browser geolocation).
NEAR_ME: Final[str] = "Near me"
NEAR_ME_RADIUS_KM: Final[float] = 2.5
NEAR_ME_ZOOM: Final[float] = 14.0
NEARBY_STOPS_RADIUS_M: Final[int] = 450  # stops within a short walk
NEARBY_STOPS_MAX: Final[int] = 12
NEARBY_WINDOW_MIN: Final[int] = 45  # "next buses" look this far ahead

# GTFS route_type → what the line is. Buses (3) are split further into city,
# regional and intercity by where they start and end (see data_processor).
ROUTE_TYPE_NAMES: Final[dict[str, str]] = {
    "0": "Light rail",
    "1": "Metro",
    "2": "Train",
    "4": "Ferry",
    "5": "Cable car",
    "6": "Cable car",
    "7": "Funicular",
    "8": "Shared taxi",
    "715": "On-demand bus",
}
# Every GTFS route_type the app can show, as a "type of service", in the order the filters list
# them. Buses are route_type 3 (split into city / regional / intercity as a line kind).
SERVICE_TYPES: Final[tuple[str, ...]] = (
    "Bus",
    "On-demand bus",
    "Train",
    "Light rail",
    "Cable car",
    "Underground funicular",
    "Shared taxi",
    "Metro",
    "Funicular",
    "Ferry",
)
# Which of those the Stride live feed reports positions for (checked against the feed: it carries
# buses, on-demand buses, Israel Railways trains and the Jerusalem light rail, and nothing
# for cable cars, funiculars or shared taxis, which are timetable-only here).
LIVE_TRACKED_SERVICES: Final[frozenset[str]] = frozenset(
    {"Bus", "On-demand bus", "Train", "Light rail"}
)
# Line kinds for buses; "Night line" is a flag worked out from the timetable (a line whose
# trips mostly leave between 23:00 and 05:00).
LINE_KINDS: Final[tuple[str, ...]] = ("City bus", "Regional bus", "Intercity bus", "Night line")
NIGHT_START_MIN: Final[int] = 23 * 60
NIGHT_END_MIN: Final[int] = 5 * 60
NIGHT_SHARE: Final[float] = 0.8
# Ends this far apart (km) or more make a bus "intercity" rather than "regional".
INTERCITY_MIN_KM: Final[float] = 25.0

# How far back the live map looks. Measured on the evening of 2026-12-24, the
# feed's newest ping was 1-48 s old and a typical vehicle's latest report was
# about 1.5-2.5 min old, so the default window is 10 minutes: a longer one
# mostly adds vehicles that stopped reporting. Reports do go quiet for
# minutes at a time now and then, so when a window is empty or the newest
# report in its scope (area, line or country) is over LIVE_STALE_NEWEST_MIN
# old, the look-back widens on its own to the next choice (20, then 30) and
# the page says so, with the measured age. Only a country-wide window can
# speak for the feed as a whole; a quiet area or line proves nothing wider.
LOOKBACK_CHOICES_MIN: Final[list[int]] = [10, 20, 30]
DEFAULT_LOOKBACK_MIN: Final[int] = 10
COUNTRY_LOOKBACK_MIN: Final[int] = 10  # one newest-first page; caller warns if capped
# Headline counts cover "active" vehicles (latest report within this many
# minutes); older ones are a separate tail, and past the tail limit they are
# dropped from the live map unless the newest report in scope is stale.
LIVE_ACTIVE_MAX_AGE_MIN: Final[int] = 5
LIVE_TAIL_MAX_AGE_MIN: Final[int] = 10
LIVE_STALE_NEWEST_MIN: Final[int] = 5  # newest report in scope older than this = stale

# ---------------------------------------------------------------------------
# Operators: English names where the common one is well known; anything not
# listed keeps its Hebrew name from the feed.
# ---------------------------------------------------------------------------

OPERATOR_NAMES_EN: Final[dict[int, str]] = {
    2: "Israel Railways",
    3: "Egged",
    4: "Electra Afikim",
    5: "Dan",
    6: "SHAM",
    7: "Nesiot VeTayarut",
    8: "GB Tours",
    10: "Eilot Regional Council",
    14: "Nateev Express",
    15: "Metropoline",
    16: "Superbus",
    18: "Kavim",
    20: "Carmelit",
    21: "Kfir",
    23: "Galim",
    24: "Golan Regional Council",
    25: "Electra Afikim",
    31: "Dan South",
    32: "Dan Be'er Sheva",
    33: "Cable Express",
    34: "Tnufa",
    35: "Beit Shemesh Express",
    37: "Extra",
    38: "Extra Jerusalem",
    40: "United Tours",
    22: "Tevel",
    39: "Dan Nativim",
    42: "Jerusalem-Ramallah joint service",
    44: "Jerusalem-Abu Tor/Anata joint service",
    45: "Jerusalem-Al-Wast joint service",
    49: "Jerusalem-Issawiya/Shu'afat joint service",
    50: "Jerusalem-South joint service",
    51: "Jerusalem-Tzur Baher joint service",
    91: "Metro Taxi lines",
    135: "Derech Egged",
}

# ---------------------------------------------------------------------------
# Colour. Dark mode on the chart surface. The greens are the Supermarket Explorer
# ramp, OKLab-interpolated. Don't hand-pick replacements; re-validate instead.
# ---------------------------------------------------------------------------

SURFACE: Final[str] = "#191919"
PAGE: Final[str] = "#0b0b0b"
INK: Final[str] = "#efefef"
INK_2: Final[str] = "#9c9c9c"
GRID: Final[str] = "#303030"
AXIS: Final[str] = "#474747"

SERIES_1: Final[str] = "#4ccb7a"  # green: the one-series colour (bars, routes)
HIGHLIGHT: Final[str] = "#e76624"  # orange: the line you picked / live buses on it
MUTED: Final[str] = (
    "#6e6e6e"  # 3.5:1 on the page, 3.5:1 on cards (WCAG 1.4.11 for graphics)  # everything that isn't the highlighted line
)

# Transfer page: one colour per line you ride, in this fixed order (blue, orange, aqua:
# the first three dark-mode categorical slots). Checked with the dataviz validator on
# SURFACE with every pair compared (lines cross anywhere on a map): worst colour-blind
# ΔE 12.8, worst normal-vision ΔE 19.4, all over 3:1 contrast. A fourth hue fails that
# check, which is why the page takes at most three lines. Each line is also named in
# the legend and on its buses, so colour is never the only cue.
LEG_COLORS: Final[tuple[str, ...]] = ("#338ced", "#e76624", "#00a888")


@dataclass(frozen=True)
class SpeedBand:
    label: str
    upper_kmh: float
    color: str


# Ordinal ramp (one hue, monotone lightness): brighter = faster. Passes the dataviz
# ordinal check on the dark surface.
# Not re-run through the dataviz palette validator since the switch to green:
# re-validate before relying on the contrast of the dim end.
SPEED_BANDS: Final[tuple[SpeedBand, ...]] = (
    SpeedBand("Stopped", 3, "#1f7a43"),
    SpeedBand("Slow", 15, "#4ccb7a"),
    SpeedBand("Moving", 40, "#a8e9bd"),
    SpeedBand("Fast", math.inf, "#d4f5df"),
)

# Sequential ramp for "how many buses" (corridor map), dim → bright on dark.
VOLUME_RAMP: Final[tuple[str, ...]] = (
    "#1f7a43",
    "#438e5c",
    "#61a275",
    "#7eb68e",
    "#9acba9",
    "#b7e0c4",
    "#d4f5df",
)


# Companies with their own colour, grouped by owner. This is the Okabe-Ito colour-blind-safe
# palette (seven hues plus light grey), so the operator colours stay distinguishable for
# deuteranopia and protanopia as well as normal vision. Every line also names its company in
# the legend and tooltip, so colour is never the only cue. Other companies stay grey.
OPERATOR_FAMILIES: Final[tuple[tuple[str, tuple[str, ...], str], ...]] = (
    ("Egged", ("Egged", "Derech Egged"), "#E69F00"),
    ("Dan", ("Dan", "Dan South", "Dan Be'er Sheva", "Dan Nativim"), "#56B4E9"),
    ("Electra Afikim", ("Electra Afikim",), "#F0E442"),
    ("Israel Railways", ("Israel Railways",), "#009E73"),
    ("Metropoline", ("Metropoline",), "#0072B2"),
    ("Superbus", ("Superbus",), "#CC79A7"),
    ("Kavim", ("Kavim",), "#D55E00"),
    ("Nateev Express", ("Nateev Express",), "#BBBBBB"),
)
OPERATOR_COLORS: Final[dict[str, str]] = {
    name: color for _, names, color in OPERATOR_FAMILIES for name in names
}
OTHER_OPERATOR_COLOR: Final[str] = "#9a9a9a"  # every other company

# Dot radius in metres by speed band (same order as SPEED_BANDS): faster is bigger.
SPEED_RADIUS_M: Final[tuple[float, ...]] = (60, 90, 120, 150)


def hex_to_rgb(hex_color: str, alpha: int | None = None) -> list[int]:
    """'#4ccb7a' → [76, 203, 122] (or with alpha)."""
    h = hex_color.lstrip("#")
    rgb = [int(h[i : i + 2], 16) for i in (0, 2, 4)]
    return rgb + [alpha] if alpha is not None else rgb
