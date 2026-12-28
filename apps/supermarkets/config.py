"""
Settings for Supermarket Explorer: the API, cache times, colours, chain names
and the staples basket. Pure constants and tiny pure helpers; no Streamlit.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Final

# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------
API_BASE: Final[str] = "https://data.openisraelisupermarkets.co.il"
API_DOCS: Final[str] = "https://data.openisraelisupermarkets.co.il/docs"
PROJECT_SITE: Final[str] = "https://www.openisraelisupermarkets.co.il"
PROJECT_GITHUB: Final[str] = "https://github.com/OpenIsraeliSupermarkets"

CONNECT_TIMEOUT_SEC: Final[float] = 10.0
READ_TIMEOUT_SEC: Final[float] = 75.0
# Longest a call waits for one of the request slots, and the longest Retry-After obeyed.
GATE_WAIT_SEC: Final[float] = 45.0
RETRY_AFTER_CAP_SEC: Final[float] = 10.0
MAX_PARALLEL_REQUESTS: Final[int] = 6  # politeness cap on concurrent upstream calls
SEARCH_PAGE_SIZE: Final[int] = 100  # the API's maximum `limit`
SEARCH_PAGES: Final[int] = 3  # pages fetched in parallel per search

# ---------------------------------------------------------------------------
# Cache lifetimes (seconds). Prices are published a few times a day.
# ---------------------------------------------------------------------------
TTL_REFERENCE: Final[int] = 6 * 3600  # chains + stores
TTL_PRICES: Final[int] = 4 * 3600  # cross-chain comparison per barcode
TTL_SEARCH: Final[int] = 6 * 3600
TTL_PROMOS: Final[int] = 4 * 3600
TTL_HEALTH: Final[int] = 10 * 60  # pipeline status / freshness
TTL_TIMELINE: Final[int] = 20 * 60  # ingestion timelines

APP_DIR: Final[str] = os.path.dirname(os.path.abspath(__file__))
# Runtime data (catalogue, produce and wholesale files, locks). Defaults to ./cache in the
# app folder; set SUPERMARKETS_CACHE_DIR to keep it outside the code (the container does).
CACHE_DIR: Final[str] = os.environ.get("SUPERMARKETS_CACHE_DIR", "").strip() or os.path.join(
    APP_DIR, "cache"
)
CITY_COORDS_FILE: Final[str] = os.path.join(APP_DIR, "assets", "city_coords.json")
AREAS_FILE: Final[str] = os.path.join(APP_DIR, "assets", "areas.geojson")
TOWN_AREAS_FILE: Final[str] = os.path.join(APP_DIR, "assets", "town_areas.json")
# Mapping Aliyah's outline of each city / local council (tools/build_city_shapes.py).
CITY_SHAPES_FILE: Final[str] = os.path.join(APP_DIR, "assets", "city_shapes.json")
LOCALITIES_FILE: Final[str] = os.path.join(APP_DIR, "assets", "localities.json")
ISRAEL_TZ: Final[str] = "Asia/Jerusalem"

# ---------------------------------------------------------------------------
# Data cleaning
# ---------------------------------------------------------------------------
# A store price this far from the product's national median is almost always
# a unit mix-up (a case priced as one item, or a per-100g price), not a deal.
OUTLIER_LOW: Final[float] = 0.35
OUTLIER_HIGH: Final[float] = 3.0
PLACEHOLDER_NAMES: Final[frozenset[str]] = frozenset({"מחנות (חסר בקובץ)", "''", '""', "-", "0"})
# Feeds whose newest file is older than this are left out of the headline counts,
# the price comparisons and "cheapest at" (the Data pipeline page lists them).
LIVE_FEED_DAYS: Final[int] = 7

# ---------------------------------------------------------------------------
# Look & feel: a shop-shelf light theme. White page, shelf-label yellow for the price you
# came for, green (cheaper / good) and red (pricier / bad).
# Keep these values in step with .streamlit/config.toml.
# ---------------------------------------------------------------------------
SURFACE: Final[str] = "#f3f5f2"
INK: Final[str] = "#17201b"
INK_2: Final[str] = "#4f5a54"
GRID: Final[str] = "#dde2de"
AXIS: Final[str] = "#aab2ad"
# The yellow of a supermarket shelf label. Only ever behind a price or a best answer.
TAG: Final[str] = "#ffd43b"
# Two brand hues. Green = cheaper, good, in season. Red = pricier, bad. They differ in
# lightness too, and every use also carries a label or arrow (colour-blind safe).
GREEN: Final[str] = "#0f7a45"
RED: Final[str] = "#d63b3b"
GOOD_TEXT: Final[str] = "#0b6b3b"

# Categorical slots. Only two hues exist on this scale, so a third series
# needs a different encoding (labels or small multiples), not a third colour.
SERIES: Final[tuple[str, ...]] = (GREEN, RED)
SERIES_1: Final[str] = SERIES[0]

# Sequential green ramp (magnitude), light -> dark steps of one hue.
SEQ_GREEN: Final[tuple[str, ...]] = (
    "#0a4a2b",
    "#0f6a3d",
    "#1c8a52",
    "#3fa56e",
    "#79c29b",
    "#aedbc2",
    "#d7eee2",
)
# Canonical green -> red ramp, solid fills everywhere.
CANONICAL_RAMP: Final[tuple[str, ...]] = ("#0f7a45", "#8cc63f", "#f2c14e", "#ef8a4c", "#d63b3b")
# Counts (how many stores): few = red, many = green (reversed canonical).
SEQ_COUNT: Final[tuple[str, ...]] = tuple(reversed(CANONICAL_RAMP))
# Diverging: cheaper (green) <-> pricier (red), amber midpoint for "typical".
DIV_LOW: Final[str] = GREEN
DIV_MID: Final[str] = "#f2c14e"
DIV_HIGH: Final[str] = RED

# Status (reserved; always shipped with an icon + label).
STATUS_GOOD: Final[str] = GREEN
STATUS_WARNING: Final[str] = "#b45309"
STATUS_CRITICAL: Final[str] = RED

# Neutral marks: counts and prices are not a judgement, so they are not green.
NEUTRAL: Final[str] = "#7c8781"
MUTED_SERIES: Final[str] = "#8f9a94"
FAINT_SERIES: Final[str] = "#c3cac6"
# RED as text is 4.49:1 on the surface (below AA), so red text uses BAD_TEXT.
BAD_TEXT: Final[str] = "#b32424"
GREEN_TINT: Final[str] = "#d7eee2"  # solid pale green
RED_TINT: Final[str] = "#f6d9d9"  # solid pale red
# Chart and card neutrals that used to be literals in ui.py and the views.
RAISED_SURFACE: Final[str] = "#e7ebe8"
RULE_GREY: Final[str] = "#aab2ad"
TICK_GREY: Final[str] = "#8f9a94"
EMPTY_CELL: Final[str] = "#8a8a8a"  # solid grey: nothing/no data
NO_DATA_RGB: Final[tuple[int, int, int]] = (138, 138, 138)  # #8a8a8a solid grey

# ---------------------------------------------------------------------------
# Chain names. The feeds name chains in Hebrew (and sometimes not at all), so
# brands are keyed by their GS1 chain code, which every feed carries.
# ---------------------------------------------------------------------------
BRANDS: Final[dict[int, str]] = {
    7290027600007: "Shufersal",
    7290058140886: "Rami Levy",
    7290055700007: "Carrefour",
    7290172900007: "Super-Pharm",
    7290696200003: "Victory",
    7290873255550: "Tiv Taam",
    7290803800003: "Yohananof",
    7290103152017: "Osher Ad",
    7290644700005: "Paz Yellow",
    7290492000005: "Dor Alon",
    7290700100008: "Hazi Hinam",
    7290058160839: "Netiv HaHesed",
    7290058156016: "Super Sapir group",
    7290875100001: "Bareket",
    7290058177776: "Super Yuda",
    7290639000004: "Stop Market",
    7290000000003: "City Market",
    7290058266241: "City Market HQ",
    7290058288090: "City Market Kiryat Gat",
    7291059100008: "Politzer",
    7290876100000: "Fresh Market",
    7290785400000: "Keshet Teamim",
    7290058148776: "Shuk HaIr",
    7290058134977: "Shefa Birkat Hashem",
    7290058197699: "Good Pharm",
    7290058249350: "Wolt Market",
    7290058108879: "King Store",
    7290058159628: "Maayan 2000",
    7290058173198: "Zol VeBegadol",
    7290058289400: "K.T. Import",
    5144744100002: "Meshnat Yosef",
    7290526500006: "Salach Dabach",
}

# Chains other sources name only in Hebrew (a feed with no chain code, or over.org.il),
# by their Hebrew name with punctuation and 'בע"מ' dropped (data._chain_key).
HEBREW_CHAINS_EN: Final[dict[str, str]] = {
    "סיטי מרקט": "City Market",
    "סיטי צפריר": "City Market Kiryat Gat",
    "חצי חינם": "Hazi Hinam",
    "מחסני השוק": "Mahsanei HaShuk",
    "ח כהן": "H. Cohen",
}

# Banner (sub-chain) names in English where the brand runs several formats.
SUB_CHAINS: Final[dict[tuple[int, int], str]] = {
    (7290027600007, 1): "Sheli",
    (7290027600007, 2): "Deal",
    (7290027600007, 3): "Shaarei Revaha",
    (7290027600007, 5): "Shufersal Be",
    (7290027600007, 6): "Yesh Hesed",
    (7290027600007, 7): "Express",
    (7290027600007, 8): "Yuniverse",
    (7290027600007, 15): "Yesh BaShchuna",
    (7290027600007, 18): "Yesh Good",
    (7290027600007, 32): "Cash & Carry",
    (7290492000005, 1): "AM:PM",
    (7290492000005, 2): "Alonit Mini Super",
    (7290492000005, 3): "Super Alonit",
    (7290492000005, 4): "Kibbutz & Moshav",
    (7290492000005, 5): "HaMarket",
    (7290058160839, 2): "Bar-Kol",
    (7290058160839, 6): "Netiv",
    (7290058160839, 9): "Shira Market",
    (7290058160839, 10): "Express Mehadrin",
    (7290875100001, 1): "Bareket",
    (7290875100001, 2): "Bareket Shchunati",
    (7290058156016, 1): "Super Sapir",
    (7290058156016, 2): "Sapir BaShchuna",
    (7290058156016, 3): "Neto Hisachon",
    (7290058156016, 4): "D.M.",
    (7290058156016, 8): "Super Sapir franchise",
    (7290058156016, 9): "Sapir BaShchuna franchise",
    (7290058156016, 10): "Neto BaShchuna",
    (7290058156016, 12): "Wolt",
    (7290058156016, 15): "Kinyan franchise",
    (7290058156016, 16): "Kinyan Sapir BaShchuna",
    (7290058156016, 17): "Kinyan Super Sapir",
    (7290058156016, 18): "Sapir Plus",
    (7290058156016, 19): "Pharm Plus",
    (7290058156016, 24): "Sapir City",
    (7290644700005, 0): "Paz Yellow (old feed)",
}

# Shorter brand names used as the prefix of a banner ("Sapir · Wolt"), so labels
# fit in charts. A banner whose own name already holds the prefix stands alone.
BANNER_PREFIX: Final[dict[int, str]] = {7290058156016: "Sapir"}

# ---------------------------------------------------------------------------
# The staples basket: everyday items each carried by 600-1,700 stores in
# 35-60 chains (picked from the API's own coverage numbers, Dec 2026).
# (barcode, English label, emoji)
# ---------------------------------------------------------------------------
STAPLES: Final[tuple[tuple[int, str, str], ...]] = (
    (7290004131074, "Milk 3%, 1 L carton", "🥛"),
    (7290000041445, "Cottage cheese 5%", "🧀"),
    (7290116932033, "Tnuva butter, 200 g", "🧈"),
    (7290000052311, "Emek yellow cheese, 15%", "🧀"),
    (7290107974073, "Mana white-flour tortillas", "🫓"),
    (7290000066318, "Bamba peanut snack, 80 g", "🥜"),
    (8076800195057, "Barilla spaghetti no. 5, 500 g", "🍝"),
    (7290000211503, "Sugat white sugar, 1 kg", "🥄"),
    (7290017105895, "Yachin chickpeas, 560 g can", "🫘"),
    (7290104061417, "Achla hummus with tahini, 400 g", "🥣"),
    (8801055724284, "Nescafé Taster's Choice, 200 g", "☕"),
    (7290110115364, "Coca-Cola, 6 × 1.5 L", "🥤"),
    (7290110115043, "Prigat lemon-mint drink, 1.5 L", "🍋"),
    (7290113192478, "Pickled cucumbers in brine", "🥒"),
    (7290116530482, "Cornflakes snack-bag pack", "🥣"),
    (7290111341984, "Lily moist toilet paper, 4-pack", "🧻"),
)
STAPLE_LABELS: Final[dict[int, str]] = {bc: label for bc, label, _ in STAPLES}
STAPLE_EMOJI: Final[dict[int, str]] = {bc: emoji for bc, _, emoji in STAPLES}

# The price index only ranks banners that carry at least this many staples.
INDEX_MIN_ITEMS: Final[int] = 10

# A chain must have this many stores to be called "cheapest", on every page alike.
CHAIN_MIN_STORES: Final[int] = 5

# English words a visitor may type, searched under their Hebrew catalogue name.
ENGLISH_TERMS: Final[dict[str, str]] = {
    "milk": "חלב", "eggs": "ביצים", "bread": "לחם", "cottage": "קוטג'", "cottage cheese": "קוטג'",
    "cheese": "גבינה", "butter": "חמאה", "yogurt": "יוגורט", "coffee": "קפה", "tea": "תה",
    "sugar": "סוכר", "flour": "קמח", "rice": "אורז", "pasta": "פסטה", "spaghetti": "ספגטי",
    "oil": "שמן", "olive oil": "שמן זית", "water": "מים", "tuna": "טונה", "hummus": "חומוס",
    "bamba": "במבה", "nutella": "נוטלה", "chocolate": "שוקולד", "diapers": "חיתולים",
    "toilet paper": "נייר טואלט", "chicken": "עוף", "beef": "בקר", "tomato": "עגבניות",
    "cucumber": "מלפפון", "cornflakes": "קורנפלקס", "chips": "צ'יפס", "cola": "קולה",
    "juice": "מיץ", "beer": "בירה", "wine": "יין", "detergent": "אבקת כביסה", "shampoo": "שמפו",
    # The rest of the catalogue job's everyday words (catalog.TERMS), so an
    # English search lands on a word that is actually collected.
    "cream": "שמנת", "labneh": "לבנה", "yellow cheese": "גבינה צהובה", "pita": "פיתות",
    "challah": "חלה", "rolls": "לחמניות", "tortillas": "טורטיה", "chicken breast": "חזה עוף",
    "schnitzel": "שניצל", "sausages": "נקניקיות", "salmon": "סלמון", "ground beef": "בשר טחון",
    "pastrami": "פסטרמה", "chicken legs": "כרעיים", "sauce": "רוטב", "tahini": "טחינה",
    "ketchup": "קטשופ", "spread": "ממרח", "ptitim": "פתיתים", "honey": "דבש",
    "spices": "תבלין", "soup": "מרק", "bissli": "ביסלי", "cookies": "עוגיות",
    "snack": "חטיף", "wafers": "וופל", "pretzels": "בייגלה", "potato chips": "תפוצ'יפס",
    "crackers": "קרקר", "mineral water": "מים מינרליים", "soda": "סודה", "drink": "משקה",
    "instant coffee": "נס קפה", "coffee capsules": "קפסולות", "vodka": "וודקה", "arak": "ערק",
    "ice cream": "גלידה", "pizza": "פיצה", "frozen vegetables": "ירקות קפואים", "dough": "בצק",
    "ice pop": "שלגון", "formula": "מטרנה", "wipes": "מגבונים", "dish soap": "נוזל כלים",
    "paper towels": "מגבות נייר", "trash bags": "שקיות אשפה", "bleach": "אקונומיקה",
    "dishwasher tablets": "טבליות למדיח", "fabric softener": "מרכך כביסה",
    "toothpaste": "משחת שיניים", "deodorant": "דאודורנט", "soap": "סבון", "pads": "תחבושות",
    "conditioner": "מרכך שיער", "dairy dessert": "מעדן", "canned food": "שימורי",
}

# Suggestions shown under the search box (Hebrew queries work best).
SEARCH_SUGGESTIONS: Final[tuple[tuple[str, str], ...]] = (
    ("קוטג'", "cottage cheese"),
    ("במבה", "Bamba"),
    ("חומוס", "hummus"),
    ("נוטלה", "Nutella"),
    ("קפה עלית", "Elite coffee"),
    ("חיתולים", "diapers"),
    ("שוקולד פרה", "Para chocolate"),
    ("מים מינרליים", "mineral water"),
)

# ---------------------------------------------------------------------------
# City names: the feeds and the bus-stop list spell some cities differently
# ("קריית"/"קרית", hyphens, quotes). Both sides go through this.
# ---------------------------------------------------------------------------
_CITY_PUNCT = re.compile(r"[\"'`׳״]")
_CITY_SPACE = re.compile(r"[\s\-–־]+")
_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.append(str(_REPO))  # appended, so this folder's own modules win
try:
    from shared.names import city_form as _shared_city_form
except ImportError:  # container image: only this folder is there, so the local copy below runs
    _shared_city_form = None


def is_vat_free_city(name: str | None) -> bool:
    """Eilat shelf prices are VAT-free, about 15% under the same price elsewhere in Israel."""
    if name is None or isinstance(name, float):
        return False
    return norm_city(str(name)) == "אילת"


def norm_city(name: str | None) -> str:
    """The spaced town key. The one implementation is shared/names.py (city_form)."""
    if _shared_city_form is not None:
        return _shared_city_form(name)
    return _norm_city_local(name)


def _norm_city_local(name: str | None) -> str:
    """Same as shared/names.city_form. Kept for the Docker image, which cannot see shared/;
    shared/tests/test_names.py checks the two agree."""
    text = (name or "").strip().replace("קריית", "קרית")
    text = _CITY_PUNCT.sub("", text)
    return _CITY_SPACE.sub(" ", text).strip()
