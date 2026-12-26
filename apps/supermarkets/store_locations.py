"""
Store locations the chains' files leave out, filled in.

The store files give a town name and a street address, never coordinates, and the
maps place a store at its town's point (assets/city_coords.json). A store whose town
is blank, misspelt, abbreviated ("ת\"א"), a CBS locality number, or a village the
town list doesn't have, gets no dot and no municipal area. This worker fills those
in, from open data only, and nothing else:

1. ``town spelling``: the file's town in another spelling or form (abbreviations,
   doubled letters, old names, hyphens, English names, CBS locality codes).
2. ``town in address`` / ``town in store name``: no usable town, but the address or
   the store's name has one ("שופרסל דיל קרית גת").
3. ``geocoded``: the street address looked up on OpenStreetMap's Nominatim (no key,
   one request a second, a few dozen a run, every answer kept on disk). Off unless
   ``geocode=True``.

A store whose file gives a town the app can place is never changed. Every filled
store is written to cache/store_locations.json with how it was filled, and data.py
marks it ``location_source = "filled"`` so the pages can say so.

Run by hand (prints before and after per chain from the cached store list):

    python3.11 store_locations.py            # spelling and address steps only
    python3.11 store_locations.py --geocode  # also look up what's left
"""

from __future__ import annotations

import argparse
import difflib
import functools
import json
import logging
import math
import os
import re
import time
import unicodedata
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass

import shapes as shapes_source
from config import (
    BRANDS,
    CACHE_DIR,
    CITY_COORDS_FILE,
    LOCALITIES_FILE,
    PLACEHOLDER_NAMES,
    norm_city,
)

log = logging.getLogger(__name__)

FILLED_FILE = os.path.join(CACHE_DIR, "store_locations.json")
GEOCODE_CACHE_FILE = os.path.join(CACHE_DIR, "geocode_cache.json")
NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
USER_AGENT = "funwithdata-supermarkets/1.0 (ziondata.link store locations)"
GEOCODE_PER_RUN = 40
GEOCODE_GAP_SEC = 1.1  # Nominatim's usage policy: at most one request a second
REFRESH_EVERY_SEC = 24 * 3600
ISRAEL_BOX = (29.3, 33.5, 34.1, 35.95)  # lat0, lat1, lon0, lon1

METHOD_LABEL = {
    "spelling": "town spelling",
    "code": "CBS locality code",
    "address": "town in address",
    "name": "town in store name",
    "locality": "town from the CBS locality list",
    "geocoded": "address looked up on OpenStreetMap",
}

# Short forms and old names the chains use, by their norm_city() form.
ALIASES: dict[str, str] = {
    "תא": "תל אביב יפו",
    "תל אביב": "תל אביב יפו",
    "תא יפו": "תל אביב יפו",
    "יפו": "תל אביב יפו",
    "ראשלצ": "ראשון לציון",
    "ראשון": "ראשון לציון",
    "פת": "פתח תקווה",
    "בש": "באר שבע",
    "מודיעין": "מודיעין מכבים רעות",
    "מכבים רעות": "מודיעין מכבים רעות",
    "יהוד": "יהוד מונוסון",
    "נצרת עילית": "נוף הגליל",
    "מעלות": "מעלות תרשיחא",
    "קב": "קרית ביאליק",
    "קג": "קרית גת",
    "קש": "קרית שמונה",
    "קמ": "קרית מוצקין",
    "קא": "קרית אתא",
    "גבעת עדה": "בנימינה גבעת עדה",
    "בנימינה": "בנימינה גבעת עדה",
    "פרדס חנה": "פרדס חנה כרכור",
    "כרכור": "פרדס חנה כרכור",
    "חצור": "חצור הגלילית",
    "בועיינה": "בועיינה נוגיידאת",
    "בעינה": "בועיינה נוגיידאת",
    "נוגיידאת": "בועיינה נוגיידאת",
    "גוש חלב": "גיש",
    "גש": "גיש",
    "עופרה": "עפרה",
}

# Neighbourhoods and regions that share a name with a village somewhere else
# ("רמות" is a Jerusalem neighbourhood and a Golan moshav). In a store's town field,
# address or name they mean the city given here; None means a region with no one
# town ("קריות", "השרון"), so the store is left blank rather than placed at random.
NEIGHBOURHOODS: dict[str, str | None] = {
    # Jerusalem
    "רמות": "ירושלים",
    "רמות אלון": "ירושלים",
    "רמות אשכול": "ירושלים",
    "רמת אשכול": "ירושלים",
    "רמת שלמה": "ירושלים",
    "תלפיות": "ירושלים",
    "תלפיות מזרח": "ירושלים",
    "פסגת זאב": "ירושלים",
    "נווה יעקב": "ירושלים",
    "הר נוף": "ירושלים",
    "הר חומה": "ירושלים",
    "קרית יובל": "ירושלים",
    "קרית היובל": "ירושלים",
    "קרית משה": "ירושלים",
    "בית הכרם": "ירושלים",
    "בית וגן": "ירושלים",
    "גבעת שאול": "ירושלים",
    "גבעת מרדכי": "ירושלים",
    "ארמון הנציב": "ירושלים",
    "קטמון": "ירושלים",
    "רחביה": "ירושלים",
    "מקור ברוך": "ירושלים",
    "רוממה": "ירושלים",
    "מאה שערים": "ירושלים",
    "עיר גנים": "ירושלים",
    "ארנונה": "ירושלים",
    # Haifa
    "הדר הכרמל": "חיפה",
    "נווה שאנן": "חיפה",
    "בת גלים": "חיפה",
    "קרית חיים": "חיפה",
    "קרית שמואל": "חיפה",
    "קרית אליעזר": "חיפה",
    "רמת הדר": "חיפה",
    # Tel Aviv
    "רמת אביב": "תל אביב יפו",
    "נווה אביבים": "תל אביב יפו",
    "יד אליהו": "תל אביב יפו",
    "פלורנטין": "תל אביב יפו",
    "נווה צדק": "תל אביב יפו",
    "רמת החייל": "תל אביב יפו",
    "הצפון הישן": "תל אביב יפו",
    "יפו": "תל אביב יפו",
    # Modi'in Illit
    "קרית ספר": "מודיעין עילית",
    # Regions: no single town
    "קריות": None,
    "הקריות": None,
    "השרון": None,
    "הגליל": None,
    "הנגב": None,
    "השפלה": None,
    "המרכז": None,
    "הצפון": None,
    "הדרום": None,
    "גוש דן": None,
    "השומרון": None,
    "העמק": None,
}
# Names that are no town but read as one once spaces are ignored: "אונליין - אור ים"
# is an online store's area, and without its space it is kibbutz Urim (אורים) in the
# Negev. These match only as written, spaces included, and give no town.
NOT_TOWNS = frozenset({"אור ים"})
# Words of chain and banner names that are also villages (Super Sapir and moshav Sapir,
# Bareket, Dor Alon, Keshet Teamim): never a town when they stand alone in a store name.
BRAND_WORDS = frozenset({"ספיר", "ברקת", "דור", "קשת"})
# Everyday words and given names that are also villages ("מסעדה" is a restaurant and
# the Golan town Mas'ade; "כרמל", "תמר", "מגדל"): alone, they are no town in a store name.
COMMON_WORDS = frozenset(
    {
        "מסעדה", "ברכה", "תקומה", "שחר", "חרות", "עומר", "יבול", "אמונים", "אורה",
        "דקל", "תמר", "גפן", "כרמל", "ארבל", "מגן", "מגדל", "זמר", "דליה", "זוהר",
        "מעון", "רנן",
    }
)  # fmt: skip
NAME_SKIP = BRAND_WORDS | COMMON_WORDS
CONFLICT_KM = 3.0  # a town in the address this far from the file's town overrides it

_DIGITS = re.compile(r"^\d{1,5}$")
_PARENS = re.compile(r"\s*\([^)]*\)\s*")
_PREFIXES = (
    "עיר ",
    "עירית ",
    "עיריית ",
    "מועצה מקומית ",
    "מועצה אזורית ",
    "מ.א. ",
    "ישוב ",
    "יישוב ",
)
_SHORT_KIRYAT = re.compile(r"^ק\.?\s*(?=\S)")
_ADDRESS_SPLIT = re.compile(r"[,/|;\n]+")


def clean(text: str | None) -> str:
    """Text with invisible marks taken out (right-to-left marks, zero-width spaces) and
    no-break spaces made plain, as some chains' files carry them inside names."""
    t = (text or "").replace("\u00a0", " ")
    return "".join(ch for ch in t if unicodedata.category(ch) != "Cf").strip()


_NOT_WORD = re.compile(r"[^\w\s,/|;]+")


def _words(text: str | None) -> str:
    """A name or address for matching words in: invisible marks out, and stray marks
    like "*" or "." made into spaces ("סופר ספיר בית אל* ת." names בית אל). Commas,
    slashes, bars and semicolons stay, since they split an address into parts."""
    return " ".join(_NOT_WORD.sub(" ", norm_city(clean(text))).split())


def _spaced(text: str) -> str:
    """loose() that keeps the spaces, for NOT_TOWNS."""
    return " ".join(norm_city(text).replace("וו", "ו").replace("יי", "י").split())


def loose(text: str) -> str:
    """A key that ignores doubled vav and yod and spaces: תקוה = תקווה, הרצלייה = הרצליה."""
    t = norm_city(text).replace("וו", "ו").replace("יי", "י")
    return t.replace(" ", "")


_NOT_TOWNS = frozenset(_spaced(n) for n in NOT_TOWNS)


@dataclass(frozen=True)
class Town:
    key: str  # norm_city() form used across the app (city_coords.json key when there is one)
    name: str  # Hebrew display name
    lat: float
    lon: float
    in_app: bool  # already in city_coords.json
    listed: bool = True  # in the app or on the CBS list (not an OpenStreetMap-only place)


@dataclass
class Fill:
    store_id: str
    lat: float
    lon: float
    city_key: str
    city: str
    method: str
    matched: str
    filled_at: float

    @property
    def label(self) -> str:
        return METHOD_LABEL.get(self.method, self.method)


def _read_json(path: str, default):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def _areas_or_empty() -> dict:
    """The municipal areas GeoJSON from the shared layer or the file; empty when neither loads."""
    try:
        return shapes_source.areas_doc()
    except (OSError, ValueError):
        return {}


class Gazetteer:
    """Every town name the app can place, from the app's own town points first and the
    open CBS / OpenStreetMap locality layer second."""

    def __init__(
        self,
        coords: dict[str, tuple[float, float]],
        localities: Iterable[dict] = (),
        english: dict[str, str] | None = None,
    ):
        self.by_key: dict[str, Town] = {}
        self.by_loose: dict[str, Town] = {}
        self.by_code: dict[int, Town] = {}
        for key, (lat, lon) in coords.items():
            self._add(key, Town(key, key, float(lat), float(lon), True))
        for row in localities:
            key = norm_city(row.get("he"))
            if not key:
                continue
            town = self.by_key.get(key) or self.by_loose.get(loose(key))
            if town is None:
                town = self._near_app_town(key, float(row["lat"]), float(row["lon"]))
                if town:  # the same place spelt another way ("גרביה" / "ערביה")
                    self.by_loose.setdefault(loose(key), town)
            if town is None:
                listed = bool(row.get("code"))
                town = Town(key, row["he"], float(row["lat"]), float(row["lon"]), False, listed)
                self._add(key, town)
            if row.get("code"):
                self.by_code[int(row["code"])] = town
            if row.get("en"):
                self._alias(row["en"], town)
        for en, he in (english or {}).items():
            town = self.lookup_exact(he)
            if town:
                self._alias(en, town)
        for short, full in ALIASES.items():
            town = self.lookup_exact(full)
            if town:
                self._alias(short, town)
        # Neighbourhoods and regions: loose name -> town, or None for "no one town".
        self.hoods: dict[str, Town | None] = {}
        for hood, city in NEIGHBOURHOODS.items():
            self.hoods[loose(hood)] = self.lookup_exact(city) if city else None
        # Names looked for inside an address or a store name. OpenStreetMap-only places
        # and two- or three-letter short forms ("פת", "תא") are left out: in free text
        # they are far more often a word, a street or a place abroad than the town.
        self.free: dict[str, Town] = {}
        for k, town in self.by_key.items():
            if town.listed and len(loose(k)) >= 3:
                self.free.setdefault(loose(k), town)
        for k, town in self.by_loose.items():
            if town.listed and len(k) >= 4:
                self.free.setdefault(k, town)

    def _near_app_town(self, key: str, lat: float, lon: float) -> Town | None:
        """An app town within 2 km whose name is nearly the same."""
        k = loose(key)
        for town in self.by_key.values():
            if not town.in_app or abs(town.lat - lat) > 0.02 or abs(town.lon - lon) > 0.025:
                continue
            if difflib.SequenceMatcher(None, k, loose(town.key)).ratio() >= 0.8:
                return town
        return None

    def _add(self, key: str, town: Town) -> None:
        self.by_key.setdefault(key, town)
        self.by_loose.setdefault(loose(key), town)

    def _alias(self, name: str, town: Town) -> None:
        k = norm_city(name).lower()
        if k:
            self.by_loose.setdefault(loose(k), town)

    def lookup_exact(self, name: str) -> Town | None:
        k = norm_city(name)
        return self.by_key.get(k) or self.by_loose.get(loose(k.lower()))

    def lookup(self, raw: str) -> tuple[Town, str] | None:
        """A town for a file's town field: (town, method) or None."""
        text = clean(raw)
        if not text or text in PLACEHOLDER_NAMES:
            return None
        if _DIGITS.match(text):
            town = self.by_code.get(int(text))
            return (town, "code") if town else None
        candidates = [text, _PARENS.sub(" ", text)]
        for t in list(candidates):
            for p in _PREFIXES:
                if t.startswith(p):
                    candidates.append(t[len(p) :])
            if _SHORT_KIRYAT.match(t) and not t.startswith("קרית") and not t.startswith("קריית"):
                candidates.append("קרית " + _SHORT_KIRYAT.sub("", t))
            # "רמת גן - בורסה", "חיפה, נווה שאנן": the town comes first.
            head = re.split(r"\s[-–]\s|,", t)[0]
            if head != t:
                candidates.append(head)
        if any(_spaced(c) in _NOT_TOWNS for c in candidates):
            return None
        for c in candidates:
            if loose(c) in self.hoods:
                town = self.hoods[loose(c)]
                return (town, "spelling") if town else None
            town = self.lookup_exact(c)
            if town:
                return town, "spelling"
        k = loose(text)
        if len(k) >= 4:
            close = difflib.get_close_matches(k, list(self.by_loose), n=2, cutoff=0.88)
            if len(close) == 1 or (
                len(close) == 2 and self.by_loose[close[0]] is self.by_loose[close[1]]
            ):
                return self.by_loose[close[0]], "spelling"
        return None

    def _phrase(self, phrase: str) -> tuple[bool, Town | None]:
        """(found, town) for a phrase: a neighbourhood or region first, then a town.
        found with town None means a region: no one town."""
        if _spaced(phrase) in _NOT_TOWNS:
            return True, None
        k = loose(phrase)
        if k in self.hoods:
            return True, self.hoods[k]
        town = self.free.get(k)
        return (True, town) if town else (False, None)

    def find_in(
        self, text: str, skip: frozenset[str] = frozenset(), address: bool = True
    ) -> Town | None:
        """A town named inside a longer text (an address or a store name), by whole
        words, any spelling (דיר חנא = דייר חנא). The last part of an address is tried
        first and the last name in the text wins, since streets and chains are often
        named after towns ("שדרות ירושלים 10, יפו"). A region ("קריות") gives None."""
        text = _words(text)
        if not text:
            return None
        parts = [p.strip() for p in _ADDRESS_SPLIT.split(text) if p.strip()]
        for part in reversed(parts):
            if part in skip:
                continue
            found, town = self._phrase(part)
            if found:
                return town
        hits = self._token_hits(text, skip, address)
        if not hits:
            return None
        return max(hits, key=lambda h: (h[0], h[1]))[2]

    def towns_in(self, text: str, skip: frozenset[str] = frozenset()) -> list[Town]:
        """Every town named in a store's name ("סופר ספיר בית אל - באקה" names two)."""
        text = _words(text)
        if not text:
            return []
        out = [t for _, _, t in self._token_hits(text, skip, False) if t]
        found, town = self._phrase(text)
        if found and town:
            out.append(town)
        return out

    def _token_hits(
        self, text: str, skip: frozenset[str], address: bool
    ) -> list[tuple[int, int, Town | None]]:
        tokens = re.sub(r"[,./|;()]+", " ", text).split()
        hits: list[tuple[int, int, Town | None]] = []
        for n in (4, 3, 2, 1):
            for i in range(len(tokens) - n + 1):
                j = i + n
                if any(a <= i and j <= b for a, b, _ in hits):
                    continue  # part of a longer name already found ("ביאליק" in "קרית ביאליק")
                if n == 1 and tokens[i] in skip:
                    continue
                found, town = self._phrase(" ".join(tokens[i:j]))
                if not found:
                    continue
                if i and tokens[i - 1] in STREET_WORDS:
                    continue  # "רחוב ירושלים", "שד' הרצליה"
                if address and n == 1 and j < len(tokens) and tokens[j].isdigit():
                    continue  # "חרות 5": a street and its house number (a store's "חצור 2" is a branch)
                hits.append((i, j, town))
        return hits


STREET_WORDS = frozenset(
    {"רחוב", "רח", "שדרות", "שד", "שדרת", "דרך", "כיכר", "ככר", "סמטת", "מבוא", "שכונת", "שכ"}
)


@functools.lru_cache(maxsize=1)
def gazetteer() -> Gazetteer:
    coords = {k: tuple(v) for k, v in _read_json(CITY_COORDS_FILE, {}).items()}
    english = {}
    for feat in _areas_or_empty().get("features", []):
        p = feat.get("properties") or {}
        if p.get("name_en") and p.get("name_he") and not p.get("regional"):
            english[p["name_en"]] = p["name_he"]
    return Gazetteer(coords, _read_json(LOCALITIES_FILE, []), english)


# ---------------------------------------------------------------------------
#  Which stores need filling
# ---------------------------------------------------------------------------


def store_rows(raw_chains: list[dict]) -> list[dict]:
    """Flat store rows from the API's /chains answer (as data.py reads it)."""
    rows = []
    for entry in raw_chains:
        ch = entry.get("chain") or {}
        code = int(ch.get("chainCode") or 0)
        name = BRANDS.get(code) or ch.get("chainName") or f"Chain {code}"
        for s in entry.get("stores") or []:
            addr = s.get("address") or {}
            rows.append(
                {
                    "store_id": s.get("id"),
                    "chain": name,
                    "store_name": clean(s.get("storeName")),
                    "address": clean(addr.get("storeAddress")),
                    # kept as the file has it, so a hidden mark still counts as missing for
                    # data.py, and lookup() cleans it
                    "city": (addr.get("city") or "").strip(),
                }
            )
    return rows


def placed(city: str, coords: dict) -> bool:
    """True when the file's own town puts the store on the map."""
    key = "" if (city or "").strip() in PLACEHOLDER_NAMES else norm_city(city)
    return bool(key) and key in coords


def reason(row: dict, coords: dict) -> str:
    """Why a store has no location: '' when it has one."""
    city = row.get("city") or ""
    if placed(city, coords):
        return ""
    if not city or city in PLACEHOLDER_NAMES:
        return "no town, no address" if not row.get("address") else "no town"
    if _DIGITS.match(city):
        return "town given as a number"
    return "town not recognised"


def km(a: Town, b: Town) -> float:
    dy = (a.lat - b.lat) * 111.0
    dx = (a.lon - b.lon) * 111.0 * math.cos(math.radians((a.lat + b.lat) / 2))
    return math.hypot(dx, dy)


def fill_one(
    row: dict, gaz: Gazetteer, geocode: Callable[[str], tuple[float, float, str] | None] | None
) -> Fill | None:
    """One store's fill, or None. When the file's town and the address name two
    different places, the address wins; when only the store's name disagrees with the
    file's town, the store is left blank, since either could be wrong."""
    now = time.time()
    city, address, name = (
        row.get("city") or "",
        row.get("address") or "",
        row.get("store_name") or "",
    )
    sid = row["store_id"]
    in_address, in_name = gaz.find_in(address), gaz.find_in(name, NAME_SKIP, address=False)

    def make(town: Town, method: str, matched: str) -> Fill:
        return Fill(sid, town.lat, town.lon, town.key, town.name, method, matched, now)

    found = gaz.lookup(city)
    if found:
        town, method = found
        if method == "spelling" and not town.in_app and loose(city) == loose(town.key):
            method = "locality"  # spelt right, but a town the app had no point for
        if in_address and km(in_address, town) > CONFLICT_KM:
            return make(in_address, "address", address)
        if any(km(t, town) > CONFLICT_KM for t in gaz.towns_in(name, NAME_SKIP)):
            return None  # the store's name points somewhere else
        return make(town, method, city)
    if in_address:
        return make(in_address, "address", address)
    if in_name:
        return make(in_name, "name", name)
    if geocode and address and address not in PLACEHOLDER_NAMES:
        query = ", ".join(x for x in (address, city if city not in PLACEHOLDER_NAMES else "") if x)
        hit = geocode(query)
        if hit:
            lat, lon, place = hit
            town = gaz.lookup_exact(place) if place else None
            key = town.key if town else ""
            return Fill(sid, lat, lon, key, town.name if town else place, "geocoded", query, now)
    return None


def fill_all(
    rows: list[dict],
    gaz: Gazetteer,
    coords: dict,
    previous: dict[str, dict] | None = None,
    geocode: Callable[[str], tuple[float, float, str] | None] | None = None,
    deadline: float | None = None,
) -> dict[str, Fill]:
    """Fills for every store the file can't place. A store the file now places is
    dropped, so a chain that fixes its file wins over an old fill. Past the
    deadline (jobs.py's budget) the local fills still happen, but no new
    geocode lookup is started."""
    previous = previous or {}
    out: dict[str, Fill] = {}
    for row in rows:
        sid = row.get("store_id")
        if not sid or not reason(row, coords):
            continue
        fill = fill_one(row, gaz, None)
        if fill is None and sid in previous and previous[sid].get("method") == "geocoded":
            fill = Fill(**previous[sid])  # looked up before: keep it
        if fill is None and geocode and (deadline is None or time.monotonic() < deadline):
            fill = fill_one(row, gaz, geocode)
        if fill:
            out[sid] = fill
    return out


# ---------------------------------------------------------------------------
#  Nominatim, politely
# ---------------------------------------------------------------------------


class Nominatim:
    """One request a second, at most `limit` a run, every answer (hits and misses)
    kept in cache/geocode_cache.json so an address is only ever asked once."""

    def __init__(self, limit: int = GEOCODE_PER_RUN, session=None):
        import requests

        self.limit = limit
        self.asked = 0
        self.session = session or requests.Session()
        self.cache: dict[str, list | None] = _read_json(GEOCODE_CACHE_FILE, {})
        self._last = 0.0

    def __call__(self, query: str) -> tuple[float, float, str] | None:
        if query in self.cache:
            hit = self.cache[query]
            return tuple(hit) if hit else None  # type: ignore[return-value]
        if self.asked >= self.limit:
            return None
        wait = GEOCODE_GAP_SEC - (time.time() - self._last)
        if wait > 0:
            time.sleep(wait)
        self.asked += 1
        self._last = time.time()
        try:
            r = self.session.get(
                NOMINATIM_URL,
                params={
                    "q": query,
                    "countrycodes": "il",
                    "format": "jsonv2",
                    "addressdetails": 1,
                    "limit": 1,
                    "accept-language": "he",
                },
                headers={"User-Agent": USER_AGENT},
                timeout=(10, 30),
            )
            items = r.json() if r.status_code == 200 else None
        except Exception:  # network trouble: ask again next run
            log.warning("geocode failed for %s", query)
            return None
        if items is None:
            return None
        hit = None
        if items:
            it = items[0]
            lat, lon = float(it["lat"]), float(it["lon"])
            a = it.get("address") or {}
            place = a.get("city") or a.get("town") or a.get("village") or a.get("hamlet") or ""
            if ISRAEL_BOX[0] < lat < ISRAEL_BOX[1] and ISRAEL_BOX[2] < lon < ISRAEL_BOX[3]:
                hit = [round(lat, 6), round(lon, 6), place]
        self.cache[query] = hit
        _write_json(GEOCODE_CACHE_FILE, self.cache)
        return tuple(hit) if hit else None  # type: ignore[return-value]


def _write_json(path: str, data) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
#  Area of a point (for geocoded stores in a town the app has no point for)
# ---------------------------------------------------------------------------


def _in_ring(lon: float, lat: float, ring: list) -> bool:
    inside = False
    j = len(ring) - 1
    for i in range(len(ring)):
        xi, yi = ring[i][0], ring[i][1]
        xj, yj = ring[j][0], ring[j][1]
        if (yi > lat) != (yj > lat) and lon < (xj - xi) * (lat - yi) / ((yj - yi) or 1e-12) + xi:
            inside = not inside
        j = i
    return inside


@functools.lru_cache(maxsize=1)
def _area_polys() -> list[tuple[str, bool, list]]:
    out = []
    for feat in _areas_or_empty().get("features", []):
        g = feat.get("geometry") or {}
        p = feat.get("properties") or {}
        polys = g.get("coordinates") or []
        if g.get("type") == "Polygon":
            polys = [polys]
        out += [(p["area_id"], bool(p.get("regional")), poly) for poly in polys]
    return out


def area_of_point(lat: float, lon: float) -> str | None:
    """The municipal area holding a point. A town's own area sits inside or beside a
    regional council's outer edge in places, so a city or local council wins."""
    hits = [
        (regional, aid)
        for aid, regional, poly in _area_polys()
        if _in_ring(lon, lat, poly[0]) and not any(_in_ring(lon, lat, h) for h in poly[1:])
    ]
    return min(hits)[1] if hits else None


# ---------------------------------------------------------------------------
#  For data.py and the background job
# ---------------------------------------------------------------------------


def load() -> dict[str, dict]:
    return _read_json(FILLED_FILE, {}).get("stores", {})


def area_for(fill: dict, town_areas: dict) -> str | None:
    return town_areas.get(fill.get("city_key") or "") or area_of_point(fill["lat"], fill["lon"])


def refresh(
    geocode: bool = True, force: bool = False, deadline: float | None = None
) -> dict | None:
    """The background job: rebuild the fills once a day from the cached store list."""
    meta = _read_json(FILLED_FILE, {})
    if not force and time.time() - float(meta.get("built_at") or 0) < REFRESH_EVERY_SEC:
        return None
    import data  # late: data imports this module

    rows = store_rows(data._chains_raw())
    out = build(rows, geocode=geocode, deadline=deadline)
    data._frames_cache.clear()  # the next store list read picks the fills up
    return out


def build(rows: list[dict], geocode: bool = False, deadline: float | None = None) -> dict:
    coords = _read_json(CITY_COORDS_FILE, {})
    previous = load()
    fills = fill_all(
        rows, gazetteer(), coords, previous, Nominatim() if geocode else None, deadline=deadline
    )
    out = {
        "built_at": time.time(),
        "note": "Filled in by store_locations.py; not from the chains' files.",
        "stores": {sid: asdict(f) for sid, f in fills.items()},
    }
    _write_json(FILLED_FILE, out)
    log.info("store locations: %d stores filled", len(fills))
    return out


def report(rows: list[dict], fills: dict[str, dict], coords: dict) -> list[dict]:
    """Per chain: stores, without a location before, filled, still without."""
    by: dict[str, dict] = {}
    for row in rows:
        r = by.setdefault(
            row["chain"], {"chain": row["chain"], "stores": 0, "missing": 0, "filled": 0}
        )
        r["stores"] += 1
        if reason(row, coords):
            r["missing"] += 1
            r["filled"] += row["store_id"] in fills
    out = [dict(r, still=r["missing"] - r["filled"]) for r in by.values() if r["missing"]]
    return sorted(out, key=lambda r: -r["missing"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Fill in missing store locations")
    parser.add_argument(
        "--geocode", action="store_true", help="also look addresses up on Nominatim"
    )
    parser.add_argument("--examples", type=int, default=3, help="examples per method")
    parser.add_argument(
        "--show",
        action="append",
        default=[],
        metavar="TEXT",
        help="print every missing store whose name, town or address contains TEXT, with its fill",
    )
    args = parser.parse_args()
    raw = _read_json(os.path.join(CACHE_DIR, "chains.json"), None)
    if raw is None:
        import data

        raw = data._chains_raw()
    raw = raw.get("data", raw) if isinstance(raw, dict) else raw
    rows = store_rows(raw)
    coords = _read_json(CITY_COORDS_FILE, {})
    out = build(rows, geocode=args.geocode)
    fills = out["stores"]
    missing = [r for r in rows if reason(r, coords)]
    print(f"{len(rows)} stores, {len(missing)} without a location, {len(fills)} filled\n")
    why: dict[str, int] = {}
    for r in missing:
        why[reason(r, coords)] = why.get(reason(r, coords), 0) + 1
    print("Why:", ", ".join(f"{k} {v}" for k, v in sorted(why.items(), key=lambda kv: -kv[1])))
    print(f"\n{'Chain':40} {'stores':>6} {'before':>6} {'filled':>6} {'after':>6}")
    for r in report(rows, fills, coords):
        print(
            f"{r['chain'][:40]:40} {r['stores']:6} {r['missing']:6} {r['filled']:6} {r['still']:6}"
        )
    by_id = {r["store_id"]: r for r in rows}
    print("\nExamples:")
    for method in METHOD_LABEL:
        ex = [f for f in fills.values() if f["method"] == method][: args.examples]
        for f in ex:
            r = by_id[f["store_id"]]
            print(
                f"  [{METHOD_LABEL[method]}] {r['chain']} · {r['store_name']} · "
                f"town {r['city']!r} · address {r['address']!r} -> {f['city']} ({f['lat']}, {f['lon']})"
            )
    left = [r for r in missing if r["store_id"] not in fills][: args.examples * 3]
    for r in left:
        print(
            f"  [still missing: {reason(r, coords)}] {r['chain']} · {r['store_name']} · "
            f"town {r['city']!r} · address {r['address']!r}"
        )
    for text in args.show:
        print(f"\nStores matching {text!r}:")
        for r in missing:
            if any(text in (r[k] or "") for k in ("store_name", "city", "address")):
                f = fills.get(r["store_id"])
                to = f"{f['city']} [{METHOD_LABEL[f['method']]}]" if f else "left blank"
                print(
                    f"  {r['chain']} · {r['store_name']!r} · town {r['city']!r} · "
                    f"address {r['address']!r} -> {to}"
                )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
