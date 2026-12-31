"""
Trip planning from the day's timetable store: from A to B, direct or with one change.

Pure functions (no Streamlit, no API) so they can be tested on their own. The
Route planner page (modes/route_planner.py) feeds them the `DayTimetable` that
`gtfs_timetable` builds once a day, and the stops with English names.

The store has one row per scheduled stop visit, in trip order (see
gtfs_timetable.py), so "which trips go from here to there" is a join on the trip
number, kept to the rows after the boarding row. Times are minutes of the day.

Live part: `trip_delay` turns one live bus position into "this trip is N minutes
behind its timetable", and `live_arrival` applies delays to an option.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import math
import re
import threading
import time
import unicodedata
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import pandas as pd
from data_processor import distance_km
from gtfs_timetable import DayTimetable
from transfer import STREET_FACTOR, WALK_KM_PER_MIN

log = logging.getLogger(__name__)

MAX_WALK_KM = 0.7  # from A to the first stop and from the last stop to B
RAIL_WALK_KM = 1.2  # people walk further to (and from) a train station
RAIL_ROUTE_TYPE = "2"  # GTFS route_type of Israel Railways
MAX_CHANGE_WALK_KM = 0.3  # between two stops of a change
NEAR_STOPS = 60  # stops tried around each end (a big station has dozens, one per bay)
WAIT_MAX_MIN = 90  # the first bus leaves at most this long after you are ready
CHANGE_WAIT_MAX_MIN = 45  # the second bus leaves at most this long after you arrive
MIN_CHANGE_SLACK_MIN = 2  # a change needs the walk plus this long to spare
MIN_PER_KM_BEST = 0.4  # fastest anything gets to B (150 km/h train), to prune searches
MAX_OPTIONS = 6
_CELL = 0.004  # degrees (~440 m): grid for finding stops to change between


def walk_min_exact(km: float) -> int:
    """Minutes on foot over `km` (crow flies) at 5 km/h on streets a third longer; 0 for 0."""
    if km is None or not math.isfinite(km) or km <= 0:
        return 0
    return math.ceil(km * STREET_FACTOR / WALK_KM_PER_MIN)


def clock(minute: float) -> str:
    """Minutes of the day as HH:MM (past 24:00 wraps, 1440 → 00:00)."""
    m = int(round(minute)) % 1440
    return f"{m // 60:02d}:{m % 60:02d}"


# ---------------------------------------------------------------------------
# Finding places and stops
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Place:
    """A point on the map the trip starts or ends at.

    `label` is the English name (what share links carry); `label_he` is the
    Hebrew name when the timetable has one, shown beside it and searchable.
    `code` is the stop code when the place is one stop, so the suggestion
    list can show which stop it means ("" when it is a town or a custom point).
    """

    label: str
    lat: float
    lon: float
    label_he: str = ""
    code: str = ""


# ---------------------------------------------------------------------------
# Matching typed place names (English, Hebrew, typos)
# ---------------------------------------------------------------------------

_FINAL_LETTERS = str.maketrans("ךםןףץ", "כמנפצ")  # final -> ordinary form
_NON_WORD = re.compile(r"[^0-9a-z\u0590-\u05ff]+")


@lru_cache(maxsize=65536)
def _norm(text: str) -> str:
    """A name as typed search sees it: case, accents and niqqud gone,
    punctuation as spaces, Hebrew final letters folded to their ordinary
    form (so ירושלימ typed with a plain מ still finds ירושלים). Cached:
    town and street names repeat across thousands of stops."""
    if text.isascii():
        return _NON_WORD.sub(" ", text.casefold()).strip()
    t = unicodedata.normalize("NFKD", text)
    t = "".join(c for c in t if unicodedata.category(c) != "Mn")
    return _NON_WORD.sub(" ", t.casefold().translate(_FINAL_LETTERS)).strip()


# Spellings people type for a town that neither its English nor its Hebrew
# timetable name contains. Keyed by the normalised English town name.
_TOWN_ALIASES: dict[str, tuple[str, ...]] = {
    "jerusalem": ("yerushalayim", "al quds"),
    "tel aviv yafo": ("tel aviv jaffa", "tel aviv yaffa", "tel aviv"),
    "be er sheva": ("beer sheva", "beersheba"),
    "petah tikva": ("petach tikva", "petah tiqwa"),
    "bnei brak": ("bene beraq", "bnei beraq"),
    "rishon lezion": ("rishon le tzion", "rishon leziyon"),
    "haifa": ("hefa",),
    "akko": ("acco", "acre", "akka"),
    "tzfat": ("safed", "zfat", "tsfat"),
    "tiberias": ("tveria", "tverya"),
    "nazareth": ("natzrat", "nazaret"),
    "eilat": ("elat",),
    "ashkelon": ("ashqelon",),
    "herzliya": ("herzeliya", "herzlia"),
    "ra anana": ("raanana", "ranana"),
    "modi in": ("modiin",),
    "kfar saba": ("kefar saba",),
    "beit shemesh": ("bet shemesh",),
    "ma ale adumim": ("maale adumim", "maaleh adumim"),
    "kiryat shmona": ("qiryat shemona", "kiryat shemona"),
    "netanya": ("netania",),
    "ramla": ("ramle",),
    "lod": ("lydda",),
    "holon": ("hulon",),
}


def _edit(a: str, b: str, cap: int) -> int:
    """Levenshtein distance, giving up above `cap` (returns cap + 1)."""
    if abs(len(a) - len(b)) > cap:
        return cap + 1
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        nxt = [i]
        for j, cb in enumerate(b, 1):
            nxt.append(min(row[j] + 1, nxt[j - 1] + 1, row[j - 1] + (ca != cb)))
        if min(nxt) > cap:
            return cap + 1
        row = nxt
    return row[-1]


def _token_score(q_tokens: list[str], s_tokens: list[str]) -> float | None:
    """How well every typed word matches a word of the name, or None.

    A typed word may be a prefix of a name word (partial typing, any word
    order) or a near miss of one (a typo: one edit from four letters, two
    from eight). Lower is better."""
    total = 0.0
    for qt in q_tokens:
        best: float | None = None
        cap = 2 if len(qt) >= 8 else 1 if len(qt) >= 4 else 0
        for st_ in s_tokens:
            if st_.startswith(qt):
                best = 0.0
                break
            if cap and abs(len(st_) - len(qt)) <= cap:
                d = _edit(qt, st_, cap)
                if d <= cap and (best is None or d < best):
                    best = float(d)
        if best is None:
            return None
        total += best
    return total


def _match_score(q: str, q_tokens: list[str],
                 names: list[tuple[str, list[str]]]) -> float | None:
    """Best score of the query against a place's normalised names (English,
    Hebrew, aliases), or None for no match. Tiers: exact, starts-with,
    contains, every-word-prefix, typo-tolerant; lower is better."""
    best: float | None = None
    q_flat = q.replace(" ", "")
    for s, s_tokens in names:
        if s == q:
            score = 0.0
        elif s.startswith(q):
            score = 1.0
        elif q in s or q_flat in s.replace(" ", ""):
            score = 2.0
        else:
            token = _token_score(q_tokens, s_tokens)
            if token is None:
                continue
            score = 3.0 + min(token, 2.0) / 10.0
        if best is None or score < best:
            best = score
            if best == 0.0:
                break
    if best is None:
        # Mixed-language typing ("center תל"): words may come from the
        # English name and the Hebrew name of the same place.
        union = sorted({t for _name, toks in names for t in toks})
        token = _token_score(q_tokens, union)
        if token is not None:
            best = 3.5 + min(token, 2.0) / 10.0
    return best


def _towns(stops: pd.DataFrame) -> list[tuple[Place, int]]:
    """Every town in the stop list as a place at the centre of its stops,
    with its stop count, biggest first."""
    named = stops[stops["city_en"].fillna("") != ""]
    if named.empty:
        return []
    grouped = (
        named.groupby("city_en")
        .agg(lat=("lat", "median"), lon=("lon", "median"),
             city_he=("city", "first"), n=("lat", "size"))
        .reset_index()
        .sort_values(["n", "city_en"], ascending=[False, True])
    )
    return [
        (Place(f"{r.city_en} (town centre)", float(r.lat), float(r.lon),
               str(r.city_he or "")), int(r.n))
        for r in grouped.itertuples()
    ]


def _grouped_stops(stops: pd.DataFrame) -> pd.DataFrame:
    """Stops sharing a name and town as one row (their centre, bay count)."""
    return (
        stops.groupby(["name_en", "city_en"], dropna=False)
        .agg(lat=("lat", "mean"), lon=("lon", "mean"),
             name_he=("name", "first"), city_he=("city", "first"), n=("lat", "size"),
             # A grouped suggestion spans several bays: show a stop code
             # only when every bay shares it, else it names the wrong bay.
             code=("code", lambda s: s.iloc[0] if s.nunique(dropna=True) == 1 else ""))
        .reset_index()
    )


def _stop_place(name_en: str, city_en: str, name_he: object,
                lat: float, lon: float, code: object = "") -> Place:
    city = f", {city_en}" if city_en else ""
    if code is None or pd.isna(code):
        shown = ""
    elif isinstance(code, float) and code.is_integer():
        shown = str(int(code))
    else:
        shown = str(code).strip()
    return Place(f"{name_en}{city}", float(lat), float(lon), str(name_he or ""), shown)


def _norm_names(names: list[str]) -> list[tuple[str, list[str]]]:
    out = []
    for name in names:
        t = _norm(name)
        if t:
            out.append((t, t.split()))
    return out


# One search index per stops frame: grouped towns/stops with normalised
# names, so a typed query is a scan of plain tuples, not a re-grouping of
# thirty thousand rows. Keyed by identity: the planner's stops come from a
# shared cache_resource and are treated as immutable, as elsewhere.
_INDEX_LOCK = threading.Lock()
_INDEX_CACHE: list[tuple[pd.DataFrame, list]] = []


def _candidates(stops: pd.DataFrame) -> list[tuple[Place, int, float, list]]:
    """(place, town-before-stop, tiebreak, normalised names) for every town
    and distinct stop."""
    with _INDEX_LOCK:
        for frame, cached in _INDEX_CACHE:
            if frame is stops:
                return cached[0]
    out: list[tuple[Place, int, float, list]] = []
    for place, n in _towns(stops):
        town_en = place.label.removesuffix(" (town centre)")
        names = [town_en, place.label_he, *_TOWN_ALIASES.get(_norm(town_en), ())]
        out.append((place, 0, -float(n), _norm_names(names)))
    for r in _grouped_stops(stops).itertuples():
        place = _stop_place(str(r.name_en or ""), str(r.city_en or ""),
                            r.name_he, r.lat, r.lon, r.code)
        names = [str(r.name_en or ""), str(r.name_he or ""),
                 f"{r.name_en} {r.city_en}", f"{r.name_he} {r.city_he}"]
        out.append((place, 1, float(len(place.label)), _norm_names(names)))
    tokens: dict[str, list[int]] = {}
    for i, (_place, _kind, _tie, names) in enumerate(out):
        for token in {t for _name, toks in names for t in toks}:
            tokens.setdefault(token, []).append(i)
    token_index = [(token, tuple(idxs)) for token, idxs in tokens.items()]
    with _INDEX_LOCK:
        _INDEX_CACHE[:] = [(stops, (out, token_index)), *_INDEX_CACHE][:2]
    return out


def _token_index(stops: pd.DataFrame) -> list[tuple[str, tuple[int, ...]]]:
    _candidates(stops)
    with _INDEX_LOCK:
        for frame, cached in _INDEX_CACHE:
            if frame is stops:
                return cached[1]
    return []


def search_places(stops: pd.DataFrame, text: str, limit: int = 8) -> list[Place]:
    """Stops and towns matching `text`, best first.

    `stops` has name_en, city_en, name, city, code, lat, lon (the planner's
    stop list). Stops sharing a name and town are one place (at their
    centre); a town name also gives the town itself (at the centre of its
    stops). A stop code matches exactly, then by prefix. English and Hebrew
    both work, partial words and any word order work, Hebrew final letters
    may be typed in either form, and a typo or two still finds the place.
    Empty or one-letter text gives nothing."""
    q = _norm(str(text or ""))
    if len(q.replace(" ", "")) < 2 or stops.empty:
        return []
    q_tokens = q.split()
    out: list[tuple[float, int, float, Place]] = []

    if q.isdigit():
        codes = stops["code"].astype(str)
        for exact, mask in ((True, codes == q), (False, codes.str.startswith(q))):
            for r in stops[mask].head(3).itertuples():
                out.append((0.0 if exact else 0.5, 1, 0.0, Place(
                    f"Stop {r.code}: {r.name_en}, {r.city_en}", float(r.lat), float(r.lon),
                    str(r.name or ""), str(r.code))))
            if exact and out:
                break

    candidates = _candidates(stops)
    # Every typed word must match some word of the place (prefix, inside the
    # word, or a typo away). Scanning the unique words once per typed word
    # keeps this fast however many stops share them.
    per_token: list[dict[int, float]] = []
    for qt in q_tokens:
        cap = 2 if len(qt) >= 8 else 1 if len(qt) >= 4 else 0
        best: dict[int, float] = {}
        for token, idxs in _token_index(stops):
            if token.startswith(qt):
                quality = 0.0
            elif len(qt) >= 3 and qt in token:
                quality = 0.5
            elif cap and abs(len(token) - len(qt)) <= cap and _edit(qt, token, cap) <= cap:
                quality = float(_edit(qt, token, cap))
            else:
                continue
            for i in idxs:
                if i not in best or quality < best[i]:
                    best[i] = quality
        per_token.append(best)
    common = set(per_token[0]).intersection(*per_token[1:]) if per_token else set()
    for i in common:
        place, kind, tiebreak, names = candidates[i]
        score = _match_score(q, q_tokens, names)
        if score is not None:
            out.append((score, kind, tiebreak, place))

    out.sort(key=lambda t: (t[0], t[1], t[2], t[3].label))
    seen: set[str] = set()
    places: list[Place] = []
    for _, _, _, place in out:
        if place.label not in seen:
            seen.add(place.label)
            places.append(place)
    return places[:limit]


# Stops worth offering before the visitor types anything specific: the big
# interchanges people name as a start or destination.
_LANDMARK_WORDS = ("central bus station", "central station", "railway station",
                   "train station", "bus terminal", "terminal")
LANDMARK_LIMIT = 250


def nearby_places(stops: pd.DataFrame, lat: float, lon: float,
                  max_km: float = 1.0, limit: int = 8) -> list[Place]:
    """Distinct stops nearest a known location, nearest first."""
    near = stops_near(stops, lat, lon, max_km=max_km, limit=60)
    out: list[Place] = []
    by_label: dict[str, Place] = {}
    for r in near.itertuples():
        s = stops.loc[int(r.stop)]
        place = _stop_place(str(s["name_en"] or ""), str(s["city_en"] or ""),
                            s["name"], float(s["lat"]), float(s["lon"]), s["code"])
        kept = by_label.get(place.label)
        if kept is None:
            by_label[place.label] = place
            out.append(place)
        elif kept.code and place.code and kept.code != place.code:
            # Same name, different bays: one bay's code must not label both.
            cleared = Place(kept.label, kept.lat, kept.lon, kept.label_he, "")
            out[out.index(kept)] = cleared
            by_label[place.label] = cleared
        if len(out) >= limit and kept is None:
            break
    return out


def place_options(stops: pd.DataFrame, recent: list[Place] | tuple[Place, ...] = (),
                  here: tuple[float, float] | None = None) -> list[Place]:
    """The suggestions a location box offers as the visitor types.

    Recent places first, then stops near a known location, then every town
    (biggest first) and the landmark stops (central stations, terminals).
    That bounded list is what the browser filters on each keystroke; any
    other stop is still reachable by typing its name and pressing Enter,
    which `search_places` resolves. Every option carries its Hebrew name
    so typing Hebrew filters the same list."""
    out: list[Place] = []
    seen: set[str] = set()

    def add(place: Place) -> None:
        if place.label and place.label not in seen \
                and not place.label.startswith("My location"):
            seen.add(place.label)
            out.append(place)

    for place in recent:
        add(place)
    if here is not None and not stops.empty:
        for place in nearby_places(stops, here[0], here[1]):
            add(place)
    if stops.empty:
        return out
    candidates = _candidates(stops)
    for place, kind, _tie, _names in candidates:
        if kind == 0:
            add(place)
    landmarks = [place for place, kind, _tie, names in candidates if kind == 1
                 and any(word in names[0][0] for word in _LANDMARK_WORDS)]
    for place in landmarks[:LANDMARK_LIMIT]:
        add(place)
    return out


def stops_near(
    stops: pd.DataFrame,
    lat: float,
    lon: float,
    max_km: float = MAX_WALK_KM,
    limit: int = NEAR_STOPS,
    served: np.ndarray | None = None,
) -> pd.DataFrame:
    """The nearest stops to a point within `max_km`: stop index (the store's), dist_km.

    `served` is a per-stop mask of stops with a bus today; the others are skipped."""
    box = max_km / 111.0
    box_lon = box / math.cos(math.radians(lat))
    near = stops[
        stops["lat"].between(lat - box, lat + box)
        & stops["lon"].between(lon - box_lon, lon + box_lon)
    ]
    if served is not None:
        near = near[served[near.index.to_numpy()]]
    if near.empty:
        return pd.DataFrame(columns=["stop", "dist_km"])
    d = distance_km(lat, lon, near["lat"].to_numpy(), near["lon"].to_numpy())
    out = pd.DataFrame({"stop": near.index.to_numpy(), "dist_km": d})
    return out[out["dist_km"] <= max_km].nsmallest(limit, "dist_km").reset_index(drop=True)


# ---------------------------------------------------------------------------
# The index over a day's rows
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StopIndex:
    """Row numbers of the store grouped by stop and by trip, so lookups need no scan."""

    order: np.ndarray  # row numbers sorted by stop
    offsets: np.ndarray  # stop s has rows order[offsets[s]:offsets[s+1]]
    bounds: np.ndarray  # trip i has rows bounds[i]:bounds[i+1]
    rail: np.ndarray  # per stop: a train calls there today

    def rows_at(self, stop: int) -> np.ndarray:
        return self.order[self.offsets[stop] : self.offsets[stop + 1]]


def build_index(table: DayTimetable) -> StopIndex:
    """Group the day's rows by stop and by trip (about a second for the whole country)."""
    stop = np.asarray(table.stop)
    inst = np.asarray(table.inst)
    order = np.argsort(stop, kind="stable")
    offsets = np.r_[0, np.cumsum(np.bincount(stop, minlength=len(table.stops)))]
    bounds = np.r_[0, np.flatnonzero(inst[1:] != inst[:-1]) + 1, len(inst)]
    rail = np.zeros(len(table.stops), dtype=bool)
    if "route_type" in table.routes:
        is_train = table.routes["route_type"].astype(str).to_numpy() == RAIL_ROUTE_TYPE
        rail[stop[is_train[np.asarray(table.inst_route)[inst]]]] = True
    return StopIndex(order=order, offsets=offsets, bounds=bounds, rail=rail)


def access_stops(stops: pd.DataFrame, index: StopIndex, lat: float, lon: float) -> pd.DataFrame:
    """The stops you might walk to from a point: the nearest ones, plus train stations
    a bit further away (which dozens of nearer bus stops would otherwise hide)."""
    served = np.diff(index.offsets) > 0
    near = stops_near(stops, lat, lon, served=served)
    rail = stops_near(stops, lat, lon, max_km=RAIL_WALK_KM, served=served & index.rail)
    parts = [p for p in (near, rail) if not p.empty]
    if not parts:
        return near
    return pd.concat(parts, ignore_index=True).drop_duplicates("stop").reset_index(drop=True)


def walk_targets(near: pd.DataFrame, index: StopIndex, limit: int = 12) -> list[int]:
    """The stops of `near` worth a street-route lookup: the closest ones and every station."""
    return [int(s) for n, s in enumerate(near["stop"]) if n < limit or index.rail[int(s)]]


# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Leg:
    """One bus ride: on at `board_row`, off at `alight_row` (rows of the store)."""

    route: int  # row of table.routes
    trip: int  # trip number in the store
    board_row: int
    alight_row: int
    board_stop: int  # stop indexes (rows of table.stops)
    alight_stop: int
    board_min: int  # scheduled, minutes of the day
    alight_min: int


@dataclass(frozen=True)
class Option:
    """A way from A to B: one or two rides, with the walks around them."""

    legs: tuple[Leg, ...]
    leave_min: int  # when you set off from A to catch the first bus
    arrive_min: int  # at B, after the last walk
    walk_start_km: float
    walk_end_km: float
    walk_change_km: float = 0.0
    key: str = field(default="")

    @property
    def transfers(self) -> int:
        return len(self.legs) - 1

    @property
    def walk_km(self) -> float:
        return self.walk_start_km + self.walk_change_km + self.walk_end_km

    @property
    def travel_min(self) -> int:
        return self.arrive_min - self.leave_min

    @property
    def board_min(self) -> int:
        return self.legs[0].board_min


WHEELCHAIR_YES = 1  # GTFS wheelchair_accessible: the bus can take a wheelchair
WHEELCHAIR_NO = 2
NO_TIME = -30_000  # a minute no search window reaches (the store keeps minutes as int16)


def accessible_only(table: DayTimetable) -> DayTimetable:
    """The same timetable with only the trips a wheelchair can take.

    The other trips get a minute no search window reaches, so every search skips them
    without any change to its logic. Trips whose accessibility is not known are skipped too."""
    wc = np.asarray(table.inst_wheelchair)[np.asarray(table.inst)]
    minute = np.where(wc == WHEELCHAIR_YES, np.asarray(table.minute), NO_TIME).astype(np.int16)
    return dataclasses.replace(table, minute=minute)


def leg_wheelchair(table: DayTimetable, leg: Leg) -> int:
    """1 accessible, 2 not, 0 not known, for the bus of this leg."""
    return int(np.asarray(table.inst_wheelchair)[leg.trip])


def _first_rows_after(
    table: DayTimetable,
    index: StopIndex,
    stop: int,
    ready_min: float,
    until_min: float,
) -> pd.DataFrame:
    """Scheduled visits at `stop` between two times: row, trip, route, minute (earliest first)."""
    rows = index.rows_at(stop)
    mins = np.asarray(table.minute)[rows]
    keep = (mins >= ready_min) & (mins <= until_min)
    rows, mins = rows[keep], mins[keep]
    trip = np.asarray(table.inst)[rows]
    return pd.DataFrame(
        {
            "row": rows,
            "trip": trip,
            "route": np.asarray(table.inst_route)[trip],
            "minute": mins.astype(np.int64),
            "stop": stop,
        }
    )


def _board_candidates(
    table: DayTimetable,
    index: StopIndex,
    near: pd.DataFrame,
    depart_min: int,
    stop_walk: Callable[[int], tuple[float, int]] | None = None,
) -> pd.DataFrame:
    """The first bus of each route from each stop near A that you can catch after the walk."""
    parts = []
    for r in near.itertuples():
        km, minutes = (
            stop_walk(int(r.stop)) if stop_walk else (float(r.dist_km), walk_min_exact(r.dist_km))
        )
        ready = depart_min + minutes
        v = _first_rows_after(table, index, int(r.stop), ready, ready + WAIT_MAX_MIN)
        if v.empty:
            continue
        v = v.sort_values("minute").drop_duplicates("route", keep="first")
        v["walk_km"] = km
        v["walk_min"] = minutes
        parts.append(v)
    if not parts:
        return pd.DataFrame(
            columns=["row", "trip", "route", "minute", "stop", "walk_km", "walk_min"]
        )
    return pd.concat(parts, ignore_index=True)


def _later_rows(table: DayTimetable, index: StopIndex, boards: pd.DataFrame) -> pd.DataFrame:
    """Every stop each boarded trip visits after the boarding row: board index, row, stop, minute."""
    if boards.empty:
        return pd.DataFrame(columns=["b", "row", "stop", "minute"])
    ends = index.bounds[boards["trip"].to_numpy() + 1]
    starts = boards["row"].to_numpy() + 1
    lens = np.maximum(ends - starts, 0)
    b = np.repeat(np.arange(len(boards)), lens)
    base = np.repeat(starts, lens)
    within = np.arange(lens.sum()) - np.repeat(np.cumsum(lens) - lens, lens)
    rows = base + within
    return pd.DataFrame(
        {
            "b": b,
            "row": rows,
            "stop": np.asarray(table.stop)[rows],
            "minute": np.asarray(table.minute)[rows].astype(np.int64),
        }
    )


def _earlier_rows(table: DayTimetable, index: StopIndex, dest_hits: pd.DataFrame) -> pd.DataFrame:
    """Every stop each trip visits before its arrival row at B: hit index, row, stop, minute."""
    starts = index.bounds[dest_hits["trip"].to_numpy()]
    ends = dest_hits["row"].to_numpy()
    lens = np.maximum(ends - starts, 0)
    h = np.repeat(np.arange(len(dest_hits)), lens)
    base = np.repeat(starts, lens)
    within = np.arange(lens.sum()) - np.repeat(np.cumsum(lens) - lens, lens)
    rows = base + within
    return pd.DataFrame(
        {
            "h": h,
            "row": rows,
            "stop": np.asarray(table.stop)[rows],
            "minute": np.asarray(table.minute)[rows].astype(np.int64),
        }
    )


def _dest_hits(
    table: DayTimetable,
    index: StopIndex,
    near_b: pd.DataFrame,
    from_min: float,
    until_min: float,
    stop_walk: Callable[[int], tuple[float, int]] | None = None,
) -> pd.DataFrame:
    """Scheduled visits at the stops near B in a time window, with the walk on to B."""
    parts = []
    for r in near_b.itertuples():
        v = _first_rows_after(table, index, int(r.stop), from_min, until_min)
        if not v.empty:
            km, minutes = (
                stop_walk(int(r.stop))
                if stop_walk
                else (float(r.dist_km), walk_min_exact(r.dist_km))
            )
            v["walk_km"] = km
            v["walk_min"] = minutes
            parts.append(v)
    if not parts:
        return pd.DataFrame(
            columns=["row", "trip", "route", "minute", "stop", "walk_km", "walk_min"]
        )
    return pd.concat(parts, ignore_index=True)


def _direct(
    table: DayTimetable,
    index: StopIndex,
    boards: pd.DataFrame,
    near_b: pd.DataFrame,
    depart_min: int,
    stop_walk_b: Callable[[int], tuple[float, int]] | None = None,
) -> list[Option]:
    """Rides that reach a stop near B without a change."""
    if boards.empty or near_b.empty:
        return []
    hits = _dest_hits(table, index, near_b, depart_min, depart_min + 24 * 60, stop_walk_b)
    if hits.empty:
        return []
    j = boards.merge(hits, on="trip", suffixes=("", "_b"))
    j = j[j["row_b"] > j["row"]]
    if j.empty:
        return []
    j = j.assign(arrive=j["minute_b"] + j["walk_min_b"])
    j = j.sort_values("arrive").drop_duplicates("route", keep="first")
    out = []
    for r in j.itertuples():
        leg = Leg(
            route=int(r.route),
            trip=int(r.trip),
            board_row=int(r.row),
            alight_row=int(r.row_b),
            board_stop=int(r.stop),
            alight_stop=int(r.stop_b),
            board_min=int(r.minute),
            alight_min=int(r.minute_b),
        )
        out.append(
            Option(
                legs=(leg,),
                leave_min=int(r.minute) - int(r.walk_min),
                arrive_min=int(r.arrive),
                walk_start_km=float(r.walk_km),
                walk_end_km=float(r.walk_km_b),
                key=f"d{r.route}-{r.trip}",
            )
        )
    return out


def _change_pairs(stops: pd.DataFrame, a: np.ndarray, b: np.ndarray) -> pd.DataFrame:
    """Pairs (stop in `a`, stop in `b`) within MAX_CHANGE_WALK_KM, same stop included."""
    lat, lon = stops["lat"].to_numpy(), stops["lon"].to_numpy()

    def cells(ids: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "s": ids,
                "ci": np.floor(lat[ids] / _CELL).astype(np.int64),
                "cj": np.floor(lon[ids] / _CELL).astype(np.int64),
            }
        )

    ca, cb = cells(a), cells(b)
    parts = []
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            m = ca.assign(ci=ca["ci"] + di, cj=ca["cj"] + dj).merge(
                cb, on=["ci", "cj"], suffixes=("_a", "_b")
            )
            parts.append(m[["s_a", "s_b"]])
    pairs = pd.concat(parts, ignore_index=True).drop_duplicates()
    pairs["km"] = distance_km(
        lat[pairs["s_a"].to_numpy()],
        lon[pairs["s_a"].to_numpy()],
        lat[pairs["s_b"].to_numpy()],
        lon[pairs["s_b"].to_numpy()],
    )
    same = pairs["s_a"] == pairs["s_b"]
    pairs.loc[same, "km"] = 0.0
    return pairs[pairs["km"] <= MAX_CHANGE_WALK_KM].reset_index(drop=True)


def _with_change(
    table: DayTimetable,
    stops: pd.DataFrame,
    index: StopIndex,
    boards: pd.DataFrame,
    near_b: pd.DataFrame,
    depart_min: int,
    stop_walk_b: Callable[[int], tuple[float, int]] | None = None,
) -> list[Option]:
    """Two rides: off the first at a stop, walk a little, on to a second that reaches B."""
    if boards.empty or near_b.empty:
        return []
    horizon = depart_min + WAIT_MAX_MIN + 4 * 60
    hits = _dest_hits(table, index, near_b, depart_min, horizon, stop_walk_b)
    if hits.empty:
        return []
    second = _earlier_rows(table, index, hits)
    second = second.join(
        hits[["trip", "route", "row", "minute", "stop", "walk_km", "walk_min"]].add_suffix("_b"),
        on="h",
    )
    first = _later_rows(table, index, boards)
    if second.empty or first.empty:
        return []
    pairs = _change_pairs(stops, first["stop"].unique(), second["stop"].unique())
    if pairs.empty:
        return []

    board_cols = boards[["trip", "route", "row", "minute", "stop", "walk_km", "walk_min"]]
    first = first.join(board_cols.add_suffix("_a"), on="b")
    j = first.merge(pairs, left_on="stop", right_on="s_a").merge(
        second, left_on="s_b", right_on="stop", suffixes=("_1", "_2")
    )
    if j.empty:
        return []
    need = j["minute_1"] + [walk_min_exact(k) for k in j["km"]] + MIN_CHANGE_SLACK_MIN
    j = j[
        (j["minute_2"] >= need)
        & (j["minute_2"] <= j["minute_1"] + CHANGE_WAIT_MAX_MIN)
        & (j["route_a"] != j["route_b"])
        & (j["trip_a"] != j["trip_b"])
    ]
    if j.empty:
        return []
    j = j.assign(arrive=j["minute_b"] + j["walk_min_b"])
    j = j.sort_values(["arrive", "km"]).drop_duplicates(["route_a", "route_b"], keep="first")
    out = []
    for r in j.itertuples():
        first_leg = Leg(
            route=int(r.route_a),
            trip=int(r.trip_a),
            board_row=int(r.row_a),
            alight_row=int(r.row_1),
            board_stop=int(r.stop_a),
            alight_stop=int(r.stop_1),
            board_min=int(r.minute_a),
            alight_min=int(r.minute_1),
        )
        second_leg = Leg(
            route=int(r.route_b),
            trip=int(r.trip_b),
            board_row=int(r.row_2),
            alight_row=int(r.row_b),
            board_stop=int(r.stop_2),
            alight_stop=int(r.stop_b),
            board_min=int(r.minute_2),
            alight_min=int(r.minute_b),
        )
        out.append(
            Option(
                legs=(first_leg, second_leg),
                leave_min=int(r.minute_a) - int(r.walk_min_a),
                arrive_min=int(r.arrive),
                walk_start_km=float(r.walk_km_a),
                walk_end_km=float(r.walk_km_b),
                walk_change_km=float(r.km),
                key=f"t{r.route_a}-{r.trip_a}-{r.route_b}-{r.trip_b}",
            )
        )
    return out


def _dominated(x: Option, others: list[Option]) -> bool:
    """True when another option is no worse on setting off late, arriving, changes and walking."""
    for y in others:
        if y is x:
            continue
        no_worse = (
            y.leave_min >= x.leave_min
            and y.arrive_min <= x.arrive_min
            and y.transfers <= x.transfers
            and y.walk_km <= x.walk_km + 1e-9
        )
        better = (
            y.leave_min > x.leave_min
            or y.arrive_min < x.arrive_min
            or y.transfers < x.transfers
            or y.walk_km < x.walk_km - 1e-9
        )
        if no_worse and better:
            return True
    return False


def _stop_neighbours(stops: pd.DataFrame):
    """Cached lookup: for a stop, others within MAX_CHANGE_WALK_KM with walking minutes."""
    lat, lon = stops["lat"].to_numpy(), stops["lon"].to_numpy()
    cell = 0.003  # about 330 m: enough to look in the 3×3 block around a stop
    bins: dict[tuple[int, int], list[int]] = {}
    for i in range(len(stops)):
        bins.setdefault((int(np.floor(lat[i] / cell)), int(np.floor(lon[i] / cell))), []).append(i)
    cache: dict[int, list[tuple[int, float, int]]] = {}

    def neighbours(stop: int) -> list[tuple[int, float, int]]:
        got = cache.get(stop)
        if got is not None:
            return got
        ci = int(np.floor(lat[stop] / cell))
        cj = int(np.floor(lon[stop] / cell))
        cand = []
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                cand.extend(bins.get((ci + di, cj + dj), ()))
        cand_arr = np.asarray(cand, dtype=np.int64)
        if len(cand_arr) == 0:
            cache[stop] = [(stop, 0.0, 0)]
            return cache[stop]
        keep = cand_arr != stop
        cand_arr = cand_arr[keep]
        if len(cand_arr):
            km = distance_km(lat[stop], lon[stop], lat[cand_arr], lon[cand_arr])
            ok = km <= MAX_CHANGE_WALK_KM
            arr = [(stop, 0.0, 0)] + [
                (int(s), float(k), int(walk_min_exact(k)))
                for s, k in zip(cand_arr[ok], km[ok], strict=False)
            ]
        else:
            arr = [(stop, 0.0, 0)]
        cache[stop] = arr
        return arr

    return neighbours


def _search_multi(
    table: DayTimetable,
    stops: pd.DataFrame,
    index: StopIndex,
    boards: pd.DataFrame,
    near_b: pd.DataFrame,
    destination: Place,
    depart_min: int,
    best_arrive: int,
    stop_walk_b: Callable[[int], tuple[float, int]] | None = None,
) -> list[Option]:
    """Three rides (two changes) by a label-setting search over trip rounds.

    Round 1 expands the first catchable buses from A to every stop they reach;
    round 2 walks at most MAX_CHANGE_WALK_KM to a neighbouring stop and boards the
    first onward bus; round 3 does the same and keeps only rides that reach a stop
    near B. Labels at a stop are pruned by earliest arrival and by how late they
    could possibly get to B, so the search stays small."""
    if boards.empty or near_b.empty:
        return []
    neighbours = _stop_neighbours(stops)
    lat, lon = stops["lat"].to_numpy(), stops["lon"].to_numpy()
    bounded = best_arrive + 12

    def remaining_ok(stop_ids: np.ndarray, minute_vals: np.ndarray) -> np.ndarray:
        rem = MIN_PER_KM_BEST * distance_km(
            lat[stop_ids], lon[stop_ids], destination.lat, destination.lon
        )
        return minute_vals + rem <= bounded

    # Round 1: one ride from A; best arrival per (stop, route).
    later = _later_rows(table, index, boards)
    if later.empty:
        return []
    board_cols = boards[["trip", "route", "row", "minute", "stop", "walk_km", "walk_min"]]
    first = later.join(board_cols.add_suffix("_a"), on="b")
    first = first[first["row"] > first["row_a"]].reset_index(drop=True)
    if first.empty:
        return []
    keep = remaining_ok(first["stop"].to_numpy(), first["minute"].to_numpy(float))
    first = first[keep]
    if first.empty:
        return []
    first = first.sort_values("minute").drop_duplicates(["stop", "route_a"], keep="first")
    # Keep the search bounded: the best-potential stops, and at most 3 routes each.
    first = first.assign(
        _potential=first["minute"].astype(float)
        + 2.0
        * distance_km(
            lat[first["stop"].to_numpy()],
            lon[first["stop"].to_numpy()],
            destination.lat,
            destination.lon,
        )
    )
    first = first.sort_values("_potential").groupby("stop", sort=False).head(3)
    # Most promising first, and every train station reached: a long ride is not a worse one.
    first = first[(np.arange(len(first)) < 150) | index.rail[first["stop"].to_numpy()]]
    first = first.sort_values("minute")
    labels1 = []
    for r in first.itertuples():
        leg = Leg(
            route=int(r.route_a),
            trip=int(r.trip_a),
            board_row=int(r.row_a),
            alight_row=int(r.row),
            board_stop=int(r.stop_a),
            alight_stop=int(r.stop),
            board_min=int(r.minute_a),
            alight_min=int(r.minute),
        )
        labels1.append(
            {
                "stop": int(r.stop),
                "time": int(r.minute),
                "route": int(r.route_a),
                "legs": (leg,),
                "leave_min": int(r.minute_a) - int(r.walk_min_a),
                "walk_start_km": float(r.walk_km_a),
                "walk_change_km": 0.0,
            }
        )

    # Round 2: walk to a neighbouring stop, board first onward buses, expand them.
    boards2 = []
    for i, lab in enumerate(labels1):
        for n, km, mins in neighbours(lab["stop"]):
            ready = lab["time"] + mins + MIN_CHANGE_SLACK_MIN
            v = _first_rows_after(table, index, n, ready, ready + WAIT_MAX_MIN)
            if v.empty:
                continue
            if ready > bounded:
                continue
            v = v[v["route"] != lab["route"]]
            if v.empty:
                continue
            v = v.sort_values("minute").drop_duplicates("route", keep="first")
            v = v.reset_index(drop=True)
            v["lab"] = i
            v["walk_km"] = km
            v["walk_min"] = mins
            boards2.append(v)
    if not boards2:
        return []
    b2 = pd.concat(boards2, ignore_index=True)
    later2 = _later_rows(table, index, b2[["trip", "row", "stop", "minute"]])
    if later2.empty:
        return []
    cols = b2[["route", "trip", "row", "stop", "minute", "lab", "walk_km", "walk_min"]]
    sec = later2.join(cols.add_suffix("_b"), on="b")
    sec = sec[sec["row"] > sec["row_b"]].reset_index(drop=True)
    if sec.empty:
        return []
    sec = sec[remaining_ok(sec["stop"].to_numpy(), sec["minute"].to_numpy(float))]
    if sec.empty:
        return []
    sec = sec.sort_values("minute").drop_duplicates(["stop", "route_b"], keep="first")
    sec = sec.sort_values("minute").groupby("stop", sort=False).head(2)
    if len(sec) > 300:
        sec = (
            sec.assign(
                _potential=sec["minute"].astype(float)
                + 2.0
                * distance_km(
                    lat[sec["stop"].to_numpy()],
                    lon[sec["stop"].to_numpy()],
                    destination.lat,
                    destination.lon,
                )
            )
        ).sort_values("_potential")
        sec = sec[(np.arange(len(sec)) < 300) | index.rail[sec["stop"].to_numpy()]]
        sec = sec.sort_values("minute")
    labels2 = []
    for r in sec.itertuples():
        parent = labels1[int(r.lab_b)]
        leg2 = Leg(
            route=int(r.route_b),
            trip=int(r.trip_b),
            board_row=int(r.row_b),
            alight_row=int(r.row),
            board_stop=int(r.stop_b),
            alight_stop=int(r.stop),
            board_min=int(r.minute_b),
            alight_min=int(r.minute),
        )
        labels2.append(
            {
                "stop": int(r.stop),
                "time": int(r.minute),
                "route": int(r.route_b),
                "legs": parent["legs"] + (leg2,),
                "leave_min": parent["leave_min"],
                "walk_start_km": parent["walk_start_km"],
                "walk_change_km": parent["walk_change_km"] + float(r.walk_km_b),
            }
        )

    # Round 3: third ride must reach a stop near B.
    hits = _dest_hits(table, index, near_b, depart_min, bounded + 6 * 60, stop_walk_b)
    if hits.empty:
        return []
    boards3 = []
    for i, lab in enumerate(labels2):
        for n, km, mins in neighbours(lab["stop"]):
            ready = lab["time"] + mins + MIN_CHANGE_SLACK_MIN
            if ready > bounded:
                continue
            v = _first_rows_after(table, index, n, ready, ready + CHANGE_WAIT_MAX_MIN)
            if v.empty:
                continue
            v = v[v["route"] != lab["route"]]
            if v.empty:
                continue
            v = v.sort_values("minute").drop_duplicates("route", keep="first")
            v = v.reset_index(drop=True)
            v["lab2"] = i
            v["walk_km2"] = km
            boards3.append(v)
    if not boards3:
        return []
    b3 = pd.concat(boards3, ignore_index=True)
    hits = hits.rename(
        columns={
            "row": "row_h",
            "route": "route_h",
            "minute": "minute_h",
            "stop": "stop_h",
            "walk_km": "walk_km_h",
            "walk_min": "walk_min_h",
        }
    )
    j = b3.merge(hits, on="trip")
    j = j[j["row_h"] > j["row"]]
    if j.empty:
        return []
    j = j.assign(arrive=j["minute_h"] + j["walk_min_h"])
    j = j.sort_values("arrive")
    out: list[Option] = []
    seen: set[tuple] = set()
    for r in j.itertuples():
        parent = labels2[int(r.lab2)]
        leg3 = Leg(
            route=int(r.route),
            trip=int(r.trip),
            board_row=int(r.row),
            alight_row=int(r.row_h),
            board_stop=int(r.stop),
            alight_stop=int(r.stop_h),
            board_min=int(r.minute),
            alight_min=int(r.minute_h),
        )
        legs = parent["legs"] + (leg3,)
        sig = tuple((lg.route, lg.board_stop, lg.alight_stop) for lg in legs)
        if sig in seen:
            continue
        seen.add(sig)
        leave = parent["leave_min"]
        arrive = int(r.arrive)
        change_km = parent["walk_change_km"] + float(r.walk_km2)
        out.append(
            Option(
                legs=legs,
                leave_min=leave,
                arrive_min=arrive,
                walk_start_km=parent["walk_start_km"],
                walk_end_km=float(r.walk_km_h),
                walk_change_km=change_km,
                key=f"m{legs[0].route}-{legs[0].trip}-{legs[1].route}-{legs[1].trip}-"
                f"{legs[2].route}-{legs[2].trip}",
            )
        )
    return out


def plan_trips(
    table: DayTimetable,
    stops: pd.DataFrame,
    index: StopIndex,
    origin: Place,
    destination: Place,
    depart_min: int,
    *,
    limit: int = MAX_OPTIONS,
    walk: Callable[[float, float, float, float], tuple[float, int]] | None = None,
    street_walk_stops: int = 12,
    max_changes: int = 1,
) -> list[Option]:
    """Ways from `origin` to `destination` leaving after `depart_min`, best first.

    Direct rides and rides with one change, each on its first catchable bus. An
    option another beats on every count (leaving later, arriving earlier, fewer
    changes, less walking) is dropped. Sorted by arrival, then fewer changes."""
    near_a = access_stops(stops, index, origin.lat, origin.lon)
    near_b = access_stops(stops, index, destination.lat, destination.lon)
    if near_a.empty or near_b.empty:
        return []

    def walker(place: Place, near: pd.DataFrame):
        """(km, minutes) from `place` to a stop; street-routed for the nearest few."""
        cache: dict[int, tuple[float, int]] = {}
        nearest = set(walk_targets(near, index, street_walk_stops))

        def f(stop: int) -> tuple[float, int]:
            if stop in cache:
                return cache[stop]
            row = stops.loc[stop]
            crow = float(distance_km(place.lat, place.lon, row["lat"], row["lon"]))
            if walk is not None and stop in nearest and crow > 0.02:
                km, minutes = walk(place.lat, place.lon, float(row["lat"]), float(row["lon"]))
            else:
                km, minutes = crow, walk_min_exact(crow)
            cache[stop] = (float(km), int(minutes))
            return cache[stop]

        return f

    walk_a = walker(origin, near_a)
    walk_b = walker(destination, near_b)
    boards = _board_candidates(table, index, near_a, depart_min, walk_a)
    options = _direct(table, index, boards, near_b, depart_min, walk_b)
    options += _with_change(table, stops, index, boards, near_b, depart_min, walk_b)
    # Nothing with one change (town to town by train often needs bus, train, bus): try two.
    if not options:
        max_changes = 2
    if max_changes >= 2:
        best_arrive = min((o.arrive_min for o in options), default=depart_min + 24 * 60)
        options += _search_multi(
            table,
            stops,
            index,
            boards,
            near_b,
            destination,
            depart_min,
            best_arrive,
            walk_b,
        )
    seen: set[tuple] = set()
    unique = []
    for o in sorted(options, key=lambda o: (o.arrive_min, o.transfers, o.leave_min)):
        sig = tuple((leg.route, leg.board_stop, leg.alight_stop) for leg in o.legs)
        if sig not in seen:
            seen.add(sig)
            unique.append(o)
    direct_routes = {o.legs[0].route for o in unique if not o.transfers}
    # Riding a line that goes to B anyway, then changing, is never what you want.
    unique = [o for o in unique if not o.transfers or o.legs[0].route not in direct_routes]
    kept = [o for o in unique if not _dominated(o, unique)]
    if max_changes < 2:
        return kept[:limit]
    # With multiple hops offered, keep some room for them alongside the simpler ways.
    simpler = [o for o in kept if o.transfers < 2][: limit - 2]
    hoppy = [o for o in kept if o.transfers >= 2][:2]
    return sorted(simpler + hoppy, key=lambda o: (o.arrive_min, o.transfers, o.leave_min))[:limit]


# ---------------------------------------------------------------------------
# Drawing a ride along the streets
# ---------------------------------------------------------------------------


def leg_segments(
    table: DayTimetable, stops: pd.DataFrame, leg: Leg
) -> list[tuple[list[list[float]], str]]:
    """Per stretch: ([lon, lat] path, geometry), in riding direction.

    geometry is 'gtfs_shape' only where the store cut the stretch from a
    GTFS street shape (the busiest line there). Where it has none the
    geometry is 'missing' and the path is just the two stop ends — a
    schematic straight that callers must draw dashed and labelled as
    geometry missing, never as a normal street route.
    """
    lat, lon = stops["lat"].to_numpy(), stops["lon"].to_numpy()
    pair = np.asarray(table.pair)
    stop = np.asarray(table.stop)
    segments: list[tuple[list[list[float]], str]] = []
    for r in range(leg.board_row, leg.alight_row):
        s_from, s_to = int(stop[r]), int(stop[r + 1])
        p = int(pair[r])
        geometry = table.pair_geometry(p) if p >= 0 else "missing"
        if geometry == "gtfs_shape":
            seg = table.pair_path(p)
            if len(seg) >= 2:
                # Stored in the direction of the line it was cut from: flip
                # it when we ride the other way.
                first = (seg[0][0] - lon[s_from]) ** 2 + (seg[0][1] - lat[s_from]) ** 2
                last = (seg[-1][0] - lon[s_from]) ** 2 + (seg[-1][1] - lat[s_from]) ** 2
                if last < first:
                    seg = seg[::-1]
            else:  # a shaped flag with no usable coords is not geometry
                geometry = "missing"
                seg = [[float(lon[s_from]), float(lat[s_from])],
                       [float(lon[s_to]), float(lat[s_to])]]
        else:
            seg = [[float(lon[s_from]), float(lat[s_from])],
                   [float(lon[s_to]), float(lat[s_to])]]
        segments.append((seg, geometry))
    return segments


def leg_path(table: DayTimetable, stops: pd.DataFrame, leg: Leg) -> list[list[float]]:
    """[lon, lat] points of the ride, stretches joined (see leg_segments).

    For lengths and fitting only: missing-geometry stretches contribute
    their straight stop ends, so this must not be drawn as one normal
    route line — draw leg_segments, dashed where geometry is missing."""
    path: list[list[float]] = []
    for seg, _geometry in leg_segments(table, stops, leg):
        path.extend(seg if not path else seg[1:])
    return path


# ---------------------------------------------------------------------------
# Live: delays from buses on the road
# ---------------------------------------------------------------------------


def trip_delay(
    stop_lat: np.ndarray,
    stop_lon: np.ndarray,
    stop_min: np.ndarray,
    bus_lat: float,
    bus_lon: float,
    bus_min: float,
    max_off_km: float = 0.6,
) -> float | None:
    """Minutes a bus is behind the timetable of its trip, from where it is now.

    `stop_*` are the trip's stops in order with their scheduled minutes. The bus is placed on
    the stretch between two consecutive stops it is closest to; its scheduled time there is
    read by how far along the stretch it is. The delay is the time of its last report minus
    that (negative is early). None when the bus is further than `max_off_km` from every
    stretch (off its route, or a road that bends far from the straight line between stops)."""
    if len(stop_min) < 2:
        return None
    # Metres east/north of the bus, flat-earth: fine over a few kilometres.
    kx = 111.32 * float(np.cos(np.radians(bus_lat)))
    x = (np.asarray(stop_lon, dtype=float) - bus_lon) * kx
    y = (np.asarray(stop_lat, dtype=float) - bus_lat) * 110.57
    dx, dy = np.diff(x), np.diff(y)
    seg2 = dx * dx + dy * dy
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(seg2 > 0, -(x[:-1] * dx + y[:-1] * dy) / seg2, 0.0)
    t = np.clip(t, 0.0, 1.0)
    dist = np.hypot(x[:-1] + t * dx, y[:-1] + t * dy)
    k = int(np.argmin(dist))
    if dist[k] > max_off_km:
        return None
    stop_min = np.asarray(stop_min, dtype=float)
    scheduled = stop_min[k] + t[k] * (stop_min[k + 1] - stop_min[k])
    return float(bus_min - scheduled)


def bus_delays(
    table: DayTimetable, index: StopIndex, route: int, pings: pd.DataFrame, tz: str
) -> pd.DataFrame:
    """How late each live bus on a route is: one row per bus that can be matched to a trip.

    `pings` is the latest ping of each vehicle on this route (lat, lon, recorded_at_time in
    UTC, siri_ride__scheduled_start_time). A bus is matched to the route's trip that
    starts at the time the ride was scheduled to; its delay comes from `trip_delay`.
    Columns: vehicle, trip, delay_min, lat, lon, recorded_at_time, plus the
    vehicle_* detail fields when the ping carries them. Delays beyond two hours
    late or half an hour early are left out as bad data."""
    vehicle_cols = [
        "vehicle_plate", "vehicle_year", "vehicle_country", "vehicle_flag",
        "vehicle_propulsion", "vehicle_seats", "vehicle_accessible", "vehicle_urban",
    ]
    cols = ["vehicle", "trip", "delay_min", "lat", "lon", "recorded_at_time", *vehicle_cols]
    need = {"lat", "lon", "recorded_at_time", "siri_ride__scheduled_start_time"}
    if pings.empty or not need.issubset(pings.columns):
        return pd.DataFrame(columns=cols)
    trips = np.flatnonzero(np.asarray(table.inst_route) == route)
    starts = np.asarray(table.minute)[index.bounds[trips]]
    by_start: dict[int, int] = {}
    for t, m in zip(trips, starts, strict=False):
        by_start.setdefault(int(m), int(t))
    stop_lat, stop_lon = table.stops["lat"].to_numpy(), table.stops["lon"].to_numpy()
    out = []
    for r in pings.itertuples():
        sched = pd.to_datetime(r.siri_ride__scheduled_start_time, utc=True, errors="coerce")
        if pd.isna(sched):
            continue
        sched = sched.tz_convert(tz)
        trip = by_start.get(sched.hour * 60 + sched.minute)
        if trip is None:
            continue
        lo, hi = int(index.bounds[trip]), int(index.bounds[trip + 1])
        ids = np.asarray(table.stop)[lo:hi]
        seen = r.recorded_at_time.tz_convert(tz)
        delay = trip_delay(
            stop_lat[ids],
            stop_lon[ids],
            np.asarray(table.minute)[lo:hi].astype(float),
            float(r.lat),
            float(r.lon),
            seen.hour * 60 + seen.minute + seen.second / 60,
        )
        if delay is not None and -30 <= delay <= 120:
            out.append(
                {
                    "vehicle": getattr(r, "vehicle", ""),
                    "trip": trip,
                    "delay_min": delay,
                    "lat": float(r.lat),
                    "lon": float(r.lon),
                    "recorded_at_time": r.recorded_at_time,
                    **{c: getattr(r, c, None) for c in vehicle_cols},
                }
            )
    return pd.DataFrame(out, columns=cols)


def leg_delay(leg: Leg, buses: pd.DataFrame) -> tuple[float, str]:
    """(minutes late, basis) to apply to a ride, from the live buses on its line.

    The bus on this very trip when it is on the road; else the median of the line's other
    buses (the line is running late or on time); else nothing is known."""
    if not buses.empty:
        mine = buses[buses["trip"] == leg.trip]
        if not mine.empty:
            return float(mine["delay_min"].iloc[0]), "this bus"
        return float(buses["delay_min"].median()), "buses on this line"
    return 0.0, "timetable only"


@dataclass(frozen=True)
class LegLive:
    """One ride's live-adjusted times and what they rest on."""

    board_min: float
    alight_min: float
    delay_min: float  # applied (never below zero)
    basis: str  # 'this bus' | 'buses on this line' | 'timetable only'
    missed: bool = False  # the change was missed on the live times: this is the next bus


@dataclass(frozen=True)
class LiveArrival:
    """The option with live delays applied."""

    legs: tuple[LegLive, ...]
    arrive_min: float
    scheduled_arrive_min: int

    @property
    def delta_min(self) -> float:
        return self.arrive_min - self.scheduled_arrive_min


def next_ride(
    table: DayTimetable,
    index: StopIndex,
    route: int,
    board_stop: int,
    alight_stop: int,
    after_min: float,
) -> Leg | None:
    """The first trip of `route` from `board_stop` to `alight_stop` leaving at or after `after_min`."""
    rows = index.rows_at(board_stop)
    trips = np.asarray(table.inst)[rows]
    mins = np.asarray(table.minute)[rows]
    ok = (np.asarray(table.inst_route)[trips] == route) & (mins >= after_min)
    for r, t, m in sorted(zip(rows[ok], trips[ok], mins[ok], strict=False), key=lambda x: x[2]):
        hi = int(index.bounds[t + 1])
        later = np.flatnonzero(np.asarray(table.stop)[r + 1 : hi] == alight_stop)
        if len(later):
            off = int(r) + 1 + int(later[0])
            return Leg(
                route=route,
                trip=int(t),
                board_row=int(r),
                alight_row=off,
                board_stop=board_stop,
                alight_stop=alight_stop,
                board_min=int(m),
                alight_min=int(np.asarray(table.minute)[off]),
            )
    return None


def live_arrival(
    table: DayTimetable,
    index: StopIndex,
    option: Option,
    delays: list[tuple[float, str]],
    stops: pd.DataFrame,
    *,
    walk_end_min: int | None = None,
    walk_change_min: list[int] | None = None,
) -> LiveArrival:
    """Apply a delay to each ride of `option` and work out when you get to B.

    `delays` has one (minutes late, basis) per ride; early buses count as on time
    (you can't board a bus that already left). A ride's delay carries to the stop where
    you get off. On a change, if the first bus gets in too late to walk to the second,
    the second ride becomes the next trip of that line (by timetable plus its delay).

    `walk_end_min` and `walk_change_min` (one per change) are street-route walking minutes
    when known; otherwise the crow-flies estimate is used."""
    live: list[LegLive] = []
    ready: float | None = None  # when you are at the stop of the next ride
    last_alight = float(option.legs[0].board_min)
    leg_out: list[Leg] = []
    for n, (leg, (delay, basis)) in enumerate(zip(option.legs, delays, strict=False)):
        delay = max(0.0, float(delay))
        used, missed = leg, False
        if n > 0 and ready is not None and leg.board_min + delay < ready:
            nxt = next_ride(table, index, leg.route, leg.board_stop, leg.alight_stop, ready - delay)
            if nxt is not None:
                used, missed = nxt, True
        board = used.board_min + delay
        alight = used.alight_min + delay
        live.append(LegLive(board, alight, delay, basis, missed))
        leg_out.append(used)
        last_alight = alight
        if n + 1 < len(option.legs):
            nxt_leg = option.legs[n + 1]
            km = float(
                distance_km(
                    stops["lat"].iat[used.alight_stop],
                    stops["lon"].iat[used.alight_stop],
                    stops["lat"].iat[nxt_leg.board_stop],
                    stops["lon"].iat[nxt_leg.board_stop],
                )
            )
            walk = (
                walk_change_min[n]
                if walk_change_min and n < len(walk_change_min)
                else walk_min_exact(km)
            )
            ready = alight + walk + MIN_CHANGE_SLACK_MIN
    end_walk = walk_end_min if walk_end_min is not None else walk_min_exact(option.walk_end_km)
    arrive = last_alight + end_walk
    return LiveArrival(legs=tuple(live), arrive_min=arrive, scheduled_arrive_min=option.arrive_min)


# ---------------------------------------------------------------------------
# Walking legs: street routes where we can get them, a labelled estimate where not
# ---------------------------------------------------------------------------

LOCAL_WALK_ROUTER = (
    "http://127.0.0.1:5000/route/v1/foot/{lon1},{lat1};{lon2},{lat2}"  # not localhost: AirPlay
)
LOCAL_WALK_TIMEOUT_S = 3.5  # short, so a local failure falls through quickly
LOCAL_WALK_TABLE_ROUTER = "http://127.0.0.1:5000/table/v1/foot/{coords}"
WALK_ROUTER = (
    "https://routing.openstreetmap.de/routed-foot/route/v1/foot/{lon1},{lat1};{lon2},{lat2}"
)
WALK_TABLE_ROUTER = "https://routing.openstreetmap.de/routed-foot/table/v1/foot/{coords}"
WALK_MIN_INTERVAL_S = 1.05  # the public router allows one request a second
WALK_TIMEOUT_S = 12.0  # the public server is sometimes this slow
WALK_RETRY_AFTER_S = 120  # a failed lookup isn't repeated sooner than this
_NO_LOOKUP_KM = 0.02  # under 20 m crow-flies: nothing to route
COORD_PLACES = 4  # ~11 m: the finest a walk end point gets in a router call or cache


def _coarse(lat: float, lon: float) -> tuple[float, float]:
    """Round a point to ≈11 m for router calls and cache keys. A visitor's own
    location arrives already rounded to ≈100 m (see ui_components), so this
    bound costs it nothing; it keeps any other precise point — an old share
    link, say — out of the public router and the process caches."""
    return round(float(lat), COORD_PLACES), round(float(lon), COORD_PLACES)


@dataclass(frozen=True)
class WalkLeg:
    """One walk: how far, how long, and the path to draw ([lon, lat] points)."""

    km: float
    minutes: int
    path: tuple[tuple[float, float], ...]
    source: str  # 'street' (a walking route over OpenStreetMap streets) | 'adjacent' | 'estimate'

    @property
    def is_estimate(self) -> bool:
        return self.source == "estimate"

    @property
    def label(self) -> str:
        return {
            "street": "street route",
            "adjacent": "within a few metres",
        }.get(self.source, "estimate: straight line × 1.3")


def estimate_walk(lat1: float, lon1: float, lat2: float, lon2: float) -> WalkLeg:
    """Fallback walk: the straight line, with distance and time scaled by STREET_FACTOR."""
    crow = float(distance_km(lat1, lon1, lat2, lon2))
    return WalkLeg(
        km=crow * STREET_FACTOR,
        minutes=walk_min_exact(crow),
        path=((lon1, lat1), (lon2, lat2)),
        source="estimate",
    )


_local_router_lock = threading.Lock()  # one local request at a time, with no rate limit
_router_lock = threading.Lock()
_router_last = 0.0
_router_down_until = 0.0
WALK_DOWN_PAUSE_S = 30  # after two failures in a row, don't keep the page waiting


def _router_json(url: str) -> dict:
    """GET from the public router, one request at a time and no faster than it allows."""
    global _router_last, _router_down_until
    req = urllib.request.Request(url, headers={"User-Agent": "stride-explorer-route-planner"})
    with _router_lock:
        if time.monotonic() < _router_down_until:
            raise OSError("walking router unavailable")
        for attempt in (0, 1):
            time.sleep(max(0.0, _router_last + WALK_MIN_INTERVAL_S - time.monotonic()))
            try:
                with urllib.request.urlopen(req, timeout=WALK_TIMEOUT_S) as r:  # noqa: S310 (fixed https URL)
                    return json.load(r)
            except OSError:  # busy (429) or a dropped connection: once more, a bit later
                if attempt:
                    _router_down_until = time.monotonic() + WALK_DOWN_PAUSE_S
                    raise
                time.sleep(2 * WALK_MIN_INTERVAL_S)
            finally:
                _router_last = time.monotonic()
    raise AssertionError("unreachable")


def _local_json(url: str) -> dict:
    """GET from the local OSRM foot router."""
    with _local_router_lock, urllib.request.urlopen(url, timeout=LOCAL_WALK_TIMEOUT_S) as r:  # noqa: S310 (fixed loopback URL)
        return json.load(r)


_table_cache: dict[tuple, float] = {}


def street_distances(
    place: tuple[float, float], points: list[tuple[float, float]], *, towards: bool = False
) -> list[float | None]:
    """Street km between `place` and each (lat, lon) of `points` in one router request
    (`towards`: from the points to the place), from the local OSRM foot router, else the
    public one. None where there is no answer. Points are rounded before
    any router call or cache key (see `_coarse`)."""
    place = _coarse(*place)
    points = [_coarse(a, b) for a, b in points]
    keys = [(*place, *point, towards) for point in points]
    todo = [(k, p) for k, p in zip(keys, points, strict=True) if k not in _table_cache]
    if todo:
        coords = ";".join(f"{lon},{lat}" for lat, lon in [place, *(p for _, p in todo)])
        others = ";".join(str(i) for i in range(1, len(todo) + 1))
        ends = f"sources={others}&destinations=0" if towards else f"sources=0&destinations={others}"
        try:
            query = f"?annotations=distance&{ends}"
            try:
                data = _local_json(LOCAL_WALK_TABLE_ROUTER.format(coords=coords) + query)
            except Exception as e:  # not running, slow or refused (e.g. too many points)
                log.info("Local walking router unavailable, asking the public one: %r", e)
                data = _router_json(WALK_TABLE_ROUTER.format(coords=coords) + query)
            rows = data["distances"]
            metres = [r[0] for r in rows] if towards else rows[0]
            if len(_table_cache) > 20000:
                _table_cache.clear()
            _table_cache.update(
                {k: m / 1000 for (k, _), m in zip(todo, metres, strict=True) if m is not None}
            )
        except Exception as e:  # fall back to the estimate
            log.warning("Walking distances unavailable: %r", e)
    return [_table_cache.get(k) for k in keys]


def _osrm_fetch(
    lat1: float, lon1: float, lat2: float, lon2: float
) -> tuple[float, list[list[float]]]:
    """(metres, [[lon, lat], …]) of the walking route: the local OSRM foot router, else the public one."""
    ends = {"lat1": lat1, "lon1": lon1, "lat2": lat2, "lon2": lon2}
    query = "?overview=full&geometries=geojson"
    try:
        url = LOCAL_WALK_ROUTER.format(**ends) + query
        route = _local_json(url)["routes"][0]
    except Exception as e:  # not running, slow or no route there
        log.info("Local walking router unavailable, asking the public one: %r", e)
        route = _router_json(WALK_ROUTER.format(**ends) + query)["routes"][0]
    return float(route["distance"]), route["geometry"]["coordinates"]


_walk_cache: dict[tuple, tuple[float, WalkLeg]] = {}
_walk_lock = threading.Lock()


def street_walk(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
    *,
    fetch: Callable[..., tuple[float, list[list[float]]]] | None = None,
    use_streets: bool = True,
) -> WalkLeg:
    """The walk between two points over real streets, else a labelled estimate.

    Distance is the route's length; minutes are that at 5 km/h. The estimate (straight
    line × 1.3, shown as such) is used when `use_streets` is off, the points are
    under 20 m apart, the router is unreachable or answers nonsense (a route over four
    times the estimate, plus 500 m, is treated as nonsense; highways force long detours). Successful lookups are kept for the process;
    failures are retried after two minutes. Only the two points' coordinates are
    sent, rounded first (see `_coarse`), so a precise location reaches
    neither router nor the cache."""
    exact = estimate_walk(lat1, lon1, lat2, lon2)
    lat1, lon1 = _coarse(lat1, lon1)
    lat2, lon2 = _coarse(lat2, lon2)
    est = estimate_walk(lat1, lon1, lat2, lon2)
    if not use_streets:
        return exact  # shown to this visitor only; never sent or cached
    if (
        exact.km <= _NO_LOOKUP_KM * STREET_FACTOR
    ):  # the same spot: nothing to route, nothing estimated
        return dataclasses.replace(exact, source="adjacent")
    key = (lat1, lon1, lat2, lon2, fetch is None)
    now = time.monotonic()
    with _walk_lock:
        hit = _walk_cache.get(key)
    if hit and (hit[1].source == "street" or now - hit[0] < WALK_RETRY_AFTER_S):
        return hit[1]
    try:
        metres, coords = (fetch or _osrm_fetch)(lat1, lon1, lat2, lon2)
        km = metres / 1000
        if not (len(coords) >= 2 and math.isfinite(km) and km > 0) or km > 4 * est.km + 0.5:
            raise ValueError("implausible route")
        leg = WalkLeg(
            km=km,
            minutes=max(1, math.ceil(km / WALK_KM_PER_MIN)),
            path=tuple((float(c[0]), float(c[1])) for c in coords),
            source="street",
        )
    except Exception as e:  # network, bad JSON, no route: fall back, labelled
        log.warning("Walking route unavailable, using a straight-line estimate: %r", e)
        leg = est
    with _walk_lock:
        if len(_walk_cache) > 4000:
            _walk_cache.clear()
        _walk_cache[key] = (now, leg)
    return leg


def prefetch_walks(pairs: list[tuple[float, float, float, float]]) -> None:
    """Look up many walks at once (in threads) so the page doesn't wait for them in turn."""
    todo = list(dict.fromkeys(pairs))
    if len(todo) < 2:
        return
    with ThreadPoolExecutor(max_workers=min(8, len(todo))) as pool:
        list(pool.map(lambda p: street_walk(*p), todo))


def dashed(path, dash_m: float = 14.0, gap_m: float = 10.0) -> list[list[list[float]]]:
    """Cut a [lon, lat] path into short dashes (a list of small paths), to draw a walk dotted."""
    pts = [list(p) for p in path]
    if len(pts) < 2:
        return []
    out: list[list[list[float]]] = []
    cur: list[list[float]] = [pts[0]]
    drawing, left = True, dash_m
    for a, b in zip(pts, pts[1:], strict=False):
        seg_m = float(distance_km(a[1], a[0], b[1], b[0])) * 1000
        if seg_m <= 0:
            continue
        done = 0.0
        while seg_m - done > left:
            done += left
            f = done / seg_m
            p = [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f]
            if drawing:
                cur.append(p)
                out.append(cur)
                cur = []
            else:
                cur = [p]
            drawing = not drawing
            left = dash_m if drawing else gap_m
        left -= seg_m - done
        if drawing:
            cur.append(b)
    if drawing and len(cur) >= 2:
        out.append(cur)
    return out


# ---------------------------------------------------------------------------
# Itineraries: an option plus its walks, total time and how far to trust it
# ---------------------------------------------------------------------------

SORT_MODES = {
    "best": "Best overall",
    "fastest": "Fastest / earliest arrival",
    "transfers": "Fewest transfers",
    "confidence": "Highest confidence",
}
HIGH_AT, MEDIUM_AT = 75, 50  # confidence score → level
TRANSFER_PENALTY_MIN = 8  # "best overall": a change costs about this many minutes of comfort
LOW_CONFIDENCE_PENALTY = 0.2  # …and each missing confidence point about this many minutes


@dataclass(frozen=True)
class LegBasis:
    """What is known live about one ride: 'this bus' | 'buses on this line' | 'timetable only',
    and how old the freshest bus report behind it is (minutes; None when there is none)."""

    basis: str = "timetable only"
    age_min: float | None = None


@dataclass(frozen=True)
class Confidence:
    """How far to trust an option's times: a 0-100 score, its level, and the reasons."""

    score: int
    reasons: tuple[str, ...]

    @property
    def level(self) -> str:
        return "High" if self.score >= HIGH_AT else "Medium" if self.score >= MEDIUM_AT else "Low"

    @property
    def icon(self) -> str:
        return {"High": "🟢", "Medium": "🟡", "Low": "🔴"}[self.level]


def confidence_score(
    bases: list[LegBasis],
    change_slack_min: list[float],
    *,
    walk_estimated: bool = False,
    catchable: bool = True,
) -> Confidence:
    """Score (0-100) for how likely an option's times hold. Starts at 100, then takes off:

    * per ride, by what live data backs it: the very bus -0, other buses on the line -10,
      timetable only -25; its freshest report older than 5 min -5 more, older than 15 -15;
    * per change, by the time to spare after the walk: under 2 min -35 (you'd likely miss it),
      under 5 min -20, under 10 min -8;
    * walking by an estimate rather than a street route -5;
    * the first bus can't be caught after the street walk -30.

    High is 75 and over, Medium 50 and over, otherwise Low."""
    score, why = 100, []
    for n, b in enumerate(bases, 1):
        ride = f"ride {n}" if len(bases) > 1 else "the ride"
        if b.basis == "this bus":
            why.append(f"{ride}: live position of the very vehicle")
        elif b.basis == "buses on this line":
            score -= 10
            why.append(f"{ride}: only other vehicles on the line are live (-10)")
        else:
            score -= 25
            why.append(f"{ride}: timetable only, no live vehicle (-25)")
        if b.basis != "timetable only" and b.age_min is not None:
            if b.age_min > 15:
                score -= 15
                why.append(f"{ride}: vehicle report {b.age_min:.0f} min old (-15)")
            elif b.age_min > 5:
                score -= 5
                why.append(f"{ride}: vehicle report {b.age_min:.0f} min old (-5)")
    for slack in change_slack_min:
        if slack < 2:
            score -= 35
            why.append(f"change: {max(slack, 0):.0f} min to spare, likely missed (-35)")
        elif slack < 5:
            score -= 20
            why.append(f"change: only {slack:.0f} min to spare (-20)")
        elif slack < 10:
            score -= 8
            why.append(f"change: {slack:.0f} min to spare (-8)")
        else:
            why.append(f"change: {slack:.0f} min to spare")
    if walk_estimated:
        score -= 5
        why.append("walking is an estimate, not a street route (-5)")
    if not catchable:
        score -= 30
        why.append(
            "the street walk to the first stop is longer than the time before the vehicle (-30)"
        )
    return Confidence(max(0, min(100, score)), tuple(why))


@dataclass(frozen=True)
class Itinerary:
    """An `Option` with its walks worked out (start, one per change, end), the door-to-door
    times they give, and a confidence."""

    option: Option
    walks: tuple[WalkLeg, ...]
    leave_min: int
    arrive_min: int
    confidence: Confidence

    @property
    def start_walk(self) -> WalkLeg:
        return self.walks[0]

    @property
    def end_walk(self) -> WalkLeg:
        return self.walks[-1]

    @property
    def change_walks(self) -> tuple[WalkLeg, ...]:
        return self.walks[1:-1]

    @property
    def transfers(self) -> int:
        return self.option.transfers

    @property
    def travel_min(self) -> int:
        """Door to door, walking included."""
        return self.arrive_min - self.leave_min

    @property
    def walk_km(self) -> float:
        return sum(w.km for w in self.walks)

    @property
    def walk_min(self) -> int:
        return sum(w.minutes for w in self.walks)

    @property
    def walk_estimated(self) -> bool:
        return any(w.is_estimate for w in self.walks)

    @property
    def signature(self) -> str:
        return "|".join(
            f"{leg.route}:{leg.board_stop}>{leg.alight_stop}@{leg.board_min}"
            for leg in self.option.legs
        )


def build_itinerary(
    stops: pd.DataFrame,
    option: Option,
    origin: Place,
    destination: Place,
    depart_min: int,
    walker: Callable[[float, float, float, float], WalkLeg] = street_walk,
    bases: list[LegBasis] | None = None,
) -> Itinerary:
    """Work out the walks of `option` with `walker`, then the door-to-door times and confidence."""
    lat, lon = stops["lat"].to_numpy(), stops["lon"].to_numpy()

    def xy(s: int) -> tuple[float, float]:
        return float(lat[s]), float(lon[s])

    legs = option.legs
    walks = [walker(origin.lat, origin.lon, *xy(legs[0].board_stop))]
    slacks = []
    for a, b in zip(legs, legs[1:], strict=False):
        w = walker(*xy(a.alight_stop), *xy(b.board_stop))
        walks.append(w)
        slacks.append(b.board_min - a.alight_min - w.minutes)
    walks.append(walker(*xy(legs[-1].alight_stop), destination.lat, destination.lon))
    leave = legs[0].board_min - walks[0].minutes
    arrive = legs[-1].alight_min + walks[-1].minutes
    conf = confidence_score(
        bases or [LegBasis() for _ in legs],
        slacks,
        walk_estimated=any(w.is_estimate for w in walks),
        catchable=leave >= depart_min,
    )
    return Itinerary(option, tuple(walks), int(leave), int(arrive), conf)



# ---------------------------------------------------------------------------
# Start route: the chosen itinerary as follow-along steps
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ActiveStep:
    """One follow-along step of a started route.

    kind: 'walk' (to a boarding stop, or the final walk), 'wait' (at the
    boarding stop), 'ride' (on the vehicle), 'arrive'. Times are scheduled
    minutes of the day; live delays are applied by the caller, never baked
    in here, so a step never claims a live position it does not have.
    """

    kind: str
    title: str
    detail: str
    start_min: int
    end_min: int
    leg_index: int = -1  # ride/wait steps: which leg of the option
    advance_label: str = "Next step"


def active_steps(
    it: "Itinerary",
    origin_label: str,
    destination_label: str,
    stop_name,
    ride_name,
    walk_text,
) -> list[ActiveStep]:
    """The itinerary as Start-route steps: walk, wait, ride, (change walk,
    wait, ride), final walk, arrive. `stop_name(stop_index)`,
    `ride_name(route_index)` and `walk_text(WalkLeg)` supply display text,
    so this stays free of table/UI knowledge and is unit-testable."""
    legs = it.option.legs
    steps: list[ActiveStep] = []
    first = legs[0]
    steps.append(ActiveStep(
        "walk",
        f"Walk to {stop_name(first.board_stop)}",
        f"{walk_text(it.start_walk)} from {origin_label}. "
        f"Leave by {clock(it.leave_min)} for the {clock(first.board_min)} departure.",
        it.leave_min, first.board_min, 0, "I'm at the stop",
    ))
    for n, leg in enumerate(legs):
        n_stops = leg.alight_row - leg.board_row
        steps.append(ActiveStep(
            "wait",
            f"Wait for {ride_name(leg.route)} at {stop_name(leg.board_stop)}",
            f"Scheduled {clock(leg.board_min)}. Get off at "
            f"{stop_name(leg.alight_stop)} ({n_stops} stop{'s' if n_stops != 1 else ''}).",
            leg.board_min, leg.board_min, n, "I'm on the bus",
        ))
        steps.append(ActiveStep(
            "ride",
            f"Ride {ride_name(leg.route)} to {stop_name(leg.alight_stop)}",
            f"{n_stops} stop{'s' if n_stops != 1 else ''}, scheduled off at "
            f"{clock(leg.alight_min)}. We warn you one stop before.",
            leg.board_min, leg.alight_min, n, "I got off",
        ))
        if n + 1 < len(legs):
            nxt = legs[n + 1]
            cw = it.change_walks[n]
            steps.append(ActiveStep(
                "walk",
                f"Change: walk to {stop_name(nxt.board_stop)}",
                f"{walk_text(cw)}. Next departure {clock(nxt.board_min)} "
                f"({nxt.board_min - leg.alight_min - cw.minutes} min to spare).",
                leg.alight_min, nxt.board_min, n + 1, "I'm at the stop",
            ))
    last = legs[-1]
    steps.append(ActiveStep(
        "walk",
        f"Walk to {destination_label}",
        f"{walk_text(it.end_walk)}, arriving about {clock(it.arrive_min)}.",
        last.alight_min, it.arrive_min, -1, "I'm here",
    ))
    steps.append(ActiveStep(
        "arrive", f"You've arrived at {destination_label}",
        f"Scheduled arrival {clock(it.arrive_min)}.", it.arrive_min, it.arrive_min,
        -1, "Done",
    ))
    return steps


def scheduled_step_index(steps: list[ActiveStep], now_min: float) -> int:
    """Where the timetable alone says you should be (an estimate, labelled
    as such in the UI; manual advance stays authoritative)."""
    idx = 0
    for i, step in enumerate(steps):
        if now_min >= step.start_min:
            idx = i
    return idx


def ride_progress(stop_minutes: list[int], now_min: float) -> tuple[int, int]:
    """(stops remaining incl. the alighting stop, index of next stop) by
    scheduled stop minutes. Before boarding every stop remains; at/after
    the alighting minute, zero remain and the index points at alighting."""
    if not stop_minutes:
        return 0, 0
    nxt = next((i for i, m in enumerate(stop_minutes) if m > now_min), len(stop_minutes) - 1)
    if now_min >= stop_minutes[-1]:
        return 0, len(stop_minutes) - 1
    return len(stop_minutes) - 1 - nxt + 1 if nxt else len(stop_minutes) - 1, nxt


def sort_itineraries(items: list[Itinerary], mode: str = "best") -> list[Itinerary]:
    """Rank itineraries (best first), ties broken by the next criteria below.

    best        arrival + 8 min per change + 0.2 min per missing confidence point
    fastest     earliest arrival, then shortest door-to-door, then fewer changes
    transfers   fewest changes, then earliest arrival
    confidence  highest score, then earliest arrival"""
    keys = {
        "fastest": lambda i: (i.arrive_min, i.travel_min, i.transfers),
        "transfers": lambda i: (i.transfers, i.arrive_min, -i.confidence.score),
        "confidence": lambda i: (-i.confidence.score, i.arrive_min, i.transfers),
        "best": lambda i: (
            i.arrive_min
            + TRANSFER_PENALTY_MIN * i.transfers
            + LOW_CONFIDENCE_PENALTY * (100 - i.confidence.score),
            i.arrive_min,
        ),
    }
    return sorted(items, key=keys.get(mode, keys["best"]))


def describe_place(stops: pd.DataFrame, lat: float, lon: float, max_km: float = MAX_WALK_KM) -> str:
    """What a point resolves to: 'near <stop>, <town> (120 m)', or that no stop is close."""
    near = stops_near(stops, lat, lon, max_km=max_km, limit=1)
    if near.empty:
        return f"no stop within {int(max_km * 1000)} m"
    r = stops.loc[int(near["stop"].iat[0])]
    city = f", {r['city_en']}" if r["city_en"] else ""
    return f"near {r['name_en']}{city} ({int(round(float(near['dist_km'].iat[0]) * 1000, -1))} m)"
