"""Shared weather logic for weather.ziondata.link (server.py) and its Streamlit twin.

Standard library only. Every outbound call goes through `Upstream`: a cache that
remembers when each answer was fetched, a hard stop on HTTP 429, and a daily
budget for Open-Meteo's free tier. A missing value stays None; nothing is
estimated, filled in or invented.

Sources: Open-Meteo (forecast and marine, CC BY 4.0, "Weather data by
Open-Meteo.com"), RainViewer (radar frames), Hebcal (Shabbat times). Town
boundaries are the repo's OpenStreetMap municipal areas (ODbL), read from
apps/supermarkets/assets/areas.geojson.
"""

from __future__ import annotations

import http.client
import json
import logging
import math
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent
AREAS_FILE = Path(
    os.environ.get(
        "WEATHER_AREAS_FILE", ROOT.parent / "supermarkets" / "assets" / "areas.geojson"
    )
)

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
MARINE_URL = "https://marine-api.open-meteo.com/v1/marine"
RADAR_URL = "https://api.rainviewer.com/public/weather-maps.json"
RADAR_TILE_HOST = "https://tilecache.rainviewer.com"
HEBCAL_URL = "https://www.hebcal.com/shabbat"
USER_AGENT = "ziondata-weather/1.0 (+https://weather.ziondata.link)"
TIMEZONE = "Asia/Jerusalem"

UPSTREAM_TIMEOUT_S = 15.0
MAX_UPSTREAM_BYTES = 4_000_000
BACKOFF_429_S = 900.0
RETRY_AFTER_FAILURE_S = 60.0
# Open-Meteo's free tier allows 10,000 calls a day and counts every location in
# a multi-location request; stop short of it. The two weather units are separate
# processes, so each gets its share through WEATHER_DAILY_BUDGET.
DAILY_BUDGET = int(os.environ.get("WEATHER_DAILY_BUDGET", "9000"))
CHUNK = 100

FORECAST_TTL_S, FORECAST_MAX_STALE_S = 1800, 6 * 3600
OVERVIEW_TTL_S, OVERVIEW_MAX_STALE_S = 3600, 6 * 3600
SEA_TTL_S, SEA_MAX_STALE_S = 3600, 12 * 3600
RADAR_TTL_S, RADAR_MAX_STALE_S = 300, 1800
SHABBAT_TTL_S, SHABBAT_MAX_STALE_S = 3600, 24 * 3600
STATUS_TTL_S = 900
STATUS_STALE_AFTER_S = 3600

# Candle lighting, minutes before sunset, where local custom differs from 18.
CANDLE_MINUTES = {"Jerusalem": 40, "Haifa": 30, "Zikhron Yaakov": 30}
DEFAULT_CANDLE_MINUTES = 18

# Points just offshore, so the marine model answers for the sea, not the land.
COAST = (
    {"id": "nahariya", "en": "Nahariya", "he": "נהריה", "lat": 33.01, "lon": 35.06},
    {"id": "haifa", "en": "Haifa", "he": "חיפה", "lat": 32.83, "lon": 34.94},
    {"id": "hadera", "en": "Hadera", "he": "חדרה", "lat": 32.45, "lon": 34.85},
    {"id": "netanya", "en": "Netanya", "he": "נתניה", "lat": 32.33, "lon": 34.82},
    {"id": "herzliya", "en": "Herzliya", "he": "הרצליה", "lat": 32.17, "lon": 34.77},
    {"id": "telaviv", "en": "Tel Aviv-Yafo", "he": "תל אביב-יפו", "lat": 32.08, "lon": 34.74},
    {"id": "ashdod", "en": "Ashdod", "he": "אשדוד", "lat": 31.81, "lon": 34.61},
    {"id": "ashkelon", "en": "Ashkelon", "he": "אשקלון", "lat": 31.67, "lon": 34.52},
    {"id": "eilat", "en": "Eilat (Red Sea)", "he": "אילת (ים סוף)", "lat": 29.53, "lon": 34.95},
)

ATTRIBUTION = {
    "weather": "Weather data by Open-Meteo.com",
    "radar": "Radar: RainViewer",
    "shabbat": "Shabbat times: Hebcal.com (approximate)",
    "boundaries": "Town boundaries © OpenStreetMap contributors",
}

log = logging.getLogger("weather")


class UpstreamError(Exception):
    """No usable answer. `code` is upstream, backoff or budget."""

    def __init__(self, message: str, code: str = "upstream", retry_after_s: float = 60):
        super().__init__(message)
        self.code = code
        self.retry_after_s = max(1, int(retry_after_s))


class UnknownTown(Exception):
    pass


@dataclass(frozen=True)
class Result:
    data: object
    fetched_at: float
    stale: bool


def iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, UTC).isoformat(timespec="seconds")


# ---------------------------------------------------------------- upstream


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _provider(url: str) -> str:
    host = urllib.parse.urlsplit(url).hostname or ""
    return "open-meteo" if host.endswith("open-meteo.com") else host


class Upstream:
    def __init__(self, opener=None, clock=time.time, budget: int = DAILY_BUDGET):
        self._opener = opener or urllib.request.build_opener(_NoRedirect).open
        self._clock = clock
        self.budget = budget
        self._lock = threading.Lock()
        self._url_locks: dict[str, threading.Lock] = {}
        self._cache: dict[str, tuple[object, float]] = {}
        self._failed_until: dict[str, float] = {}
        self._backoff_until: dict[str, float] = {}
        self._day = ""
        self.used_today = 0

    def get(self, url: str, ttl_s: float, max_stale_s: float, parse, cost: int = 1) -> Result:
        """Cached GET. `parse(json)` returns the data to keep or raises
        UpstreamError; a rejected answer is never cached. A failure serves the
        last good answer, marked stale, for at most `max_stale_s`."""
        with self._lock:
            url_lock = self._url_locks.setdefault(url, threading.Lock())
        with url_lock:
            now = self._clock()
            hit = self._cache.get(url)
            if hit and now - hit[1] < ttl_s:
                return Result(hit[0], hit[1], False)
            try:
                data = self._fetch(url, parse, cost)
            except UpstreamError:
                if hit and self._clock() - hit[1] <= max_stale_s:
                    return Result(hit[0], hit[1], True)
                raise
            fetched_at = self._clock()
            with self._lock:
                if url not in self._cache and len(self._cache) >= 600:
                    del self._cache[min(self._cache, key=lambda k: self._cache[k][1])]
                self._cache[url] = (data, fetched_at)
            return Result(data, fetched_at, False)

    def _fetch(self, url: str, parse, cost: int):
        provider = _provider(url)
        with self._lock:
            now = self._clock()
            wait = self._backoff_until.get(provider, 0) - now
            if wait > 0:
                raise UpstreamError("The data source asked us to stop for a while.", "backoff", wait)
            wait = self._failed_until.get(url, 0) - now
            if wait > 0:
                raise UpstreamError("The data source did not answer.", "upstream", wait)
            if provider == "open-meteo":
                day = datetime.fromtimestamp(now, UTC).date().isoformat()
                if day != self._day:
                    self._day, self.used_today = day, 0
                if self.used_today + cost > self.budget:
                    raise UpstreamError("Today's free data allowance is used up.", "budget", 3600)
                self.used_today += cost
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with self._opener(req, timeout=UPSTREAM_TIMEOUT_S) as resp:
                body = resp.read(MAX_UPSTREAM_BYTES + 1)
        except urllib.error.HTTPError as err:
            if err.code == 429:
                wait = self._stop_after_429(provider, err)
                raise UpstreamError(
                    "The data source rate-limited us.", "backoff", wait
                ) from err
            raise self._failure(url, f"The data source answered HTTP {err.code}.") from err
        except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as err:
            raise self._failure(url, "The data source did not answer.") from err
        if len(body) > MAX_UPSTREAM_BYTES:
            raise self._failure(url, "The data source answer was too large.")
        try:
            return parse(json.loads(body.decode("utf-8")))
        except (ValueError, KeyError, TypeError, AttributeError, IndexError) as err:
            raise self._failure(url, "The data source sent an unreadable answer.") from err
        except UpstreamError as err:
            raise self._failure(url, str(err)) from err

    def _failure(self, url: str, message: str) -> UpstreamError:
        with self._lock:
            self._failed_until[url] = self._clock() + RETRY_AFTER_FAILURE_S
        return UpstreamError(message, "upstream", RETRY_AFTER_FAILURE_S)

    def _stop_after_429(self, provider: str, err: urllib.error.HTTPError) -> float:
        wait = BACKOFF_429_S
        try:
            wait = max(wait, float((err.headers or {}).get("Retry-After", "")))
        except (TypeError, ValueError):
            pass
        try:
            daily = b"daily" in err.read(2000).lower()
        except (OSError, AttributeError, KeyError):
            daily = False
        now = self._clock()
        if daily:  # nothing will work again before the next UTC day
            today = datetime.fromtimestamp(now, UTC).replace(
                hour=0, minute=0, second=0, microsecond=0
            )
            wait = max(wait, (today + timedelta(days=1)).timestamp() - now)
        with self._lock:
            self._backoff_until[provider] = now + wait
        log.warning("429 from %s; no calls for %ds", provider, wait)
        return wait


UPSTREAM = Upstream()


# ---------------------------------------------------------------- towns


@lru_cache(maxsize=1)
def areas_bytes() -> bytes:
    return AREAS_FILE.read_bytes()


@lru_cache(maxsize=1)
def towns() -> tuple[dict, ...]:
    out = []
    for feature in json.loads(areas_bytes().decode("utf-8"))["features"]:
        p = feature["properties"]
        out.append(
            {
                "id": p["area_id"],
                "he": p["name_he"],
                "en": p.get("name_en") or p["name_he"],
                "regional": bool(p.get("regional")),
                "lat": float(p["lat"]),
                "lon": float(p["lon"]),
            }
        )
    return tuple(sorted(out, key=lambda t: t["id"]))


@lru_cache(maxsize=1)
def _towns_by_id() -> dict[str, dict]:
    return {t["id"]: t for t in towns()}


def town(town_id: str) -> dict:
    try:
        return _towns_by_id()[town_id]
    except KeyError:
        raise UnknownTown(town_id) from None


def default_town() -> dict:
    return next((t for t in towns() if t["en"] == "Jerusalem"), towns()[0])


def search(query: str, limit: int = 8) -> list[dict]:
    """Towns whose Hebrew or English name contains `query`, prefixes first."""

    def norm(text: str) -> str:
        # Apostrophes join (Be’er = Beer); hyphens and the maqaf separate.
        text = re.sub(r"['\"’׳״]", "", text)
        return " ".join(re.sub(r"[-\u2010-\u2015\u05be]", " ", text).casefold().split())

    q = norm(query or "")
    if not q:
        return []
    hits = []
    for t in towns():
        names = (norm(t["en"]), norm(t["he"]))
        if any(q in n for n in names):
            hits.append((not any(n.startswith(q) for n in names), t["regional"], t["en"], t))
    return [h[3] for h in sorted(hits, key=lambda h: h[:3])][:limit]


# ---------------------------------------------------------------- parsing


def num(value):
    """A finite number, or None. Never a guess."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value if math.isfinite(value) else None


def _rows(block: dict | None, fields: tuple[str, ...]) -> list[dict]:
    """Open-Meteo's column arrays as one dict per time step."""
    if not isinstance(block, dict) or not isinstance(block.get("time"), list):
        raise UpstreamError("The forecast answer had no time series.")
    rows = []
    for i, when in enumerate(block["time"]):
        row = {"time": when}
        for field in fields:
            column = block.get(field)
            value = column[i] if isinstance(column, list) and i < len(column) else None
            row[field] = value if field in ("sunrise", "sunset") else num(value)
        rows.append(row)
    return rows


CURRENT = (
    "temperature_2m",
    "apparent_temperature",
    "relative_humidity_2m",
    "weather_code",
    "wind_speed_10m",
    "wind_direction_10m",
    "precipitation",
    "is_day",
)
HOURLY = ("temperature_2m", "weather_code", "precipitation_probability")
DAILY = (
    "weather_code",
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_probability_max",
    "precipitation_sum",
    "wind_speed_10m_max",
    "uv_index_max",
    "sunrise",
    "sunset",
)


def _parse_forecast(doc: dict) -> dict:
    current = doc.get("current")
    if not isinstance(current, dict) or num(current.get("temperature_2m")) is None:
        raise UpstreamError("The forecast answer had no current temperature.")
    return {
        "current": {"time": current.get("time"), **{f: num(current.get(f)) for f in CURRENT}},
        "hourly": _rows(doc.get("hourly"), HOURLY),
        "daily": _rows(doc.get("daily"), DAILY),
        "utc_offset_s": num(doc.get("utc_offset_seconds")) or 0,
    }


def forecast(town_id: str, upstream: Upstream | None = None) -> dict:
    """Current, the next 24 hours and 7 days for one town."""
    up = upstream or UPSTREAM
    t = town(town_id)
    url = FORECAST_URL + "?" + urllib.parse.urlencode(
        {
            "latitude": f"{t['lat']:.3f}",
            "longitude": f"{t['lon']:.3f}",
            "current": ",".join(CURRENT),
            "hourly": ",".join(HOURLY),
            "daily": ",".join(DAILY),
            "forecast_days": 7,
            "timezone": TIMEZONE,
        }
    )
    res = up.get(url, FORECAST_TTL_S, FORECAST_MAX_STALE_S, _parse_forecast, cost=2)
    data = res.data
    # A cached answer must not list hours or days that are already over.
    local = datetime.fromtimestamp(up._clock() + data["utc_offset_s"], UTC)
    this_hour, today = local.strftime("%Y-%m-%dT%H:00"), local.strftime("%Y-%m-%d")
    return {
        "town": t,
        "current": data["current"],
        "hourly": [h for h in data["hourly"] if h["time"] >= this_hour][:24],
        "daily": [d for d in data["daily"] if d["time"] >= today],
        "fetched_at": iso(res.fetched_at),
        "stale": res.stale,
        "attribution": ATTRIBUTION["weather"],
    }


def _locations(doc, expected: int) -> list[dict]:
    """A multi-location answer is a list; a single location is a bare object."""
    items = doc if isinstance(doc, list) else [doc]
    if len(items) != expected or not all(isinstance(i, dict) for i in items):
        raise UpstreamError("The data source answered for the wrong number of places.")
    return items


def _parse_overview(doc, expected: int) -> list[dict]:
    out = []
    for item in _locations(doc, expected):
        current = item.get("current") or {}
        daily = item.get("daily") or {}

        def first(field, daily=daily):
            column = daily.get(field)
            return num(column[0]) if isinstance(column, list) and column else None

        day = daily.get("time")
        out.append(
            {
                "t": num(current.get("temperature_2m")),
                "feels": num(current.get("apparent_temperature")),
                "code": num(current.get("weather_code")),
                "tmax": first("temperature_2m_max"),
                "tmin": first("temperature_2m_min"),
                "date": day[0] if isinstance(day, list) and day else None,
            }
        )
    if all(row["t"] is None for row in out):
        raise UpstreamError("The forecast answer had no temperatures.")
    return out


def _cells() -> dict[tuple[float, float], list[dict]]:
    """Towns sharing a ~11 km cell share one forecast point (the first town's),
    which keeps the free daily allowance comfortable."""
    cells: dict[tuple[float, float], list[dict]] = {}
    for t in towns():
        cells.setdefault((round(t["lat"], 1), round(t["lon"], 1)), []).append(t)
    return cells


def overview(upstream: Upstream | None = None) -> dict:
    """Temperature now and today's high/low for every town, plus extremes."""
    up = upstream or UPSTREAM
    groups = list(_cells().values())
    values: dict[str, dict] = {}
    extremes_pool: list[dict] = []
    fetched: list[float] = []
    stale = False
    error: UpstreamError | None = None
    for start in range(0, len(groups), CHUNK):
        chunk = groups[start : start + CHUNK]
        url = FORECAST_URL + "?" + urllib.parse.urlencode(
            {
                "latitude": ",".join(f"{g[0]['lat']:.3f}" for g in chunk),
                "longitude": ",".join(f"{g[0]['lon']:.3f}" for g in chunk),
                "current": "temperature_2m,apparent_temperature,weather_code",
                "daily": "temperature_2m_max,temperature_2m_min",
                "forecast_days": 1,
                "timezone": TIMEZONE,
            },
            safe=",",
        )
        try:
            res = up.get(
                url,
                OVERVIEW_TTL_S,
                OVERVIEW_MAX_STALE_S,
                lambda doc, n=len(chunk): _parse_overview(doc, n),
                cost=len(chunk),
            )
        except UpstreamError as err:
            error = err
            continue
        fetched.append(res.fetched_at)
        stale = stale or res.stale
        for group, row in zip(chunk, res.data, strict=True):
            for t in group:
                values[t["id"]] = row
            extremes_pool.append({"id": group[0]["id"], **row})
    if not values:
        raise error or UpstreamError("No temperatures are available.")

    def top(field: str, hottest: bool) -> list[dict]:
        rows = [r for r in extremes_pool if r[field] is not None]
        rows.sort(key=lambda r: r[field], reverse=hottest)
        return [{"id": r["id"], "value": r[field]} for r in rows[:5]]

    return {
        "towns": values,
        "hottest": top("tmax", True),
        "coldest": top("tmin", False),
        "missing": len(towns()) - len(values),
        "fetched_at": iso(min(fetched)),
        "stale": stale,
        "attribution": ATTRIBUTION["weather"],
    }


SEA_FIELDS = ("wave_height", "wave_period", "wave_direction", "sea_surface_temperature")


def _parse_sea(doc) -> list[dict]:
    out = []
    for item in _locations(doc, len(COAST)):
        current = item.get("current") or {}
        column = (item.get("daily") or {}).get("wave_height_max")
        row = {f: num(current.get(f)) for f in SEA_FIELDS}
        row["wave_height_max"] = num(column[0]) if isinstance(column, list) and column else None
        out.append(row)
    if all(row["wave_height"] is None and row["sea_surface_temperature"] is None for row in out):
        raise UpstreamError("The sea answer had no readings.")
    return out


def sea(upstream: Upstream | None = None) -> dict:
    up = upstream or UPSTREAM
    url = MARINE_URL + "?" + urllib.parse.urlencode(
        {
            "latitude": ",".join(str(c["lat"]) for c in COAST),
            "longitude": ",".join(str(c["lon"]) for c in COAST),
            "current": ",".join(SEA_FIELDS),
            "daily": "wave_height_max",
            "forecast_days": 1,
            "timezone": TIMEZONE,
            "cell_selection": "sea",
        },
        safe=",",
    )
    res = up.get(url, SEA_TTL_S, SEA_MAX_STALE_S, _parse_sea, cost=len(COAST))
    return {
        "places": [{**c, **row} for c, row in zip(COAST, res.data, strict=True)],
        "fetched_at": iso(res.fetched_at),
        "stale": res.stale,
        "attribution": ATTRIBUTION["weather"],
    }


# ---------------------------------------------------------------- shabbat, radar


def candle_minutes(t: dict) -> int:
    return CANDLE_MINUTES.get(t["en"], DEFAULT_CANDLE_MINUTES)


def _parse_shabbat(doc: dict) -> list[dict]:
    items = []
    for item in doc["items"]:
        if item.get("category") not in ("candles", "havdalah", "parashat", "holiday"):
            continue
        items.append(
            {
                "category": item["category"],
                "date": str(item["date"]),
                "en": str(item.get("title", "")),
                "he": str(item.get("hebrew", "")),
            }
        )
    if not any(i["category"] in ("candles", "havdalah") for i in items):
        raise UpstreamError("Hebcal sent no candle-lighting or havdalah time.")
    return items


def shabbat(town_id: str, upstream: Upstream | None = None) -> dict:
    up = upstream or UPSTREAM
    t = town(town_id)
    minutes = candle_minutes(t)
    url = HEBCAL_URL + "?" + urllib.parse.urlencode(
        {
            "cfg": "json",
            "geo": "pos",
            "latitude": f"{t['lat']:.2f}",
            "longitude": f"{t['lon']:.2f}",
            "tzid": TIMEZONE,
            "b": minutes,
            "M": "on",
            "lg": "s",
        }
    )
    res = up.get(url, SHABBAT_TTL_S, SHABBAT_MAX_STALE_S, _parse_shabbat)
    return {
        "town": t,
        "items": res.data,
        "candle_minutes": minutes,
        "approximate": True,
        "fetched_at": iso(res.fetched_at),
        "stale": res.stale,
        "attribution": ATTRIBUTION["shabbat"],
    }


_RADAR_PATH = re.compile(r"/v2/radar/[0-9A-Za-z_]+")


def _parse_radar(doc: dict) -> list[dict]:
    if doc["host"] != RADAR_TILE_HOST:
        raise UpstreamError("The radar answer named an unexpected tile host.")
    frames = [
        {"time": int(f["time"]), "path": f["path"]}
        for f in doc["radar"]["past"]
        if _RADAR_PATH.fullmatch(str(f.get("path", ""))) and num(f.get("time")) is not None
    ]
    if not frames:
        raise UpstreamError("The radar answer had no frames.")
    return sorted(frames, key=lambda f: f["time"])[-13:]


def radar(upstream: Upstream | None = None) -> dict:
    res = (upstream or UPSTREAM).get(RADAR_URL, RADAR_TTL_S, RADAR_MAX_STALE_S, _parse_radar)
    return {
        "host": RADAR_TILE_HOST,
        "frames": res.data,
        "fetched_at": iso(res.fetched_at),
        "stale": res.stale,
        "attribution": ATTRIBUTION["radar"],
    }


# ---------------------------------------------------------------- status


class Status:
    """One cheap forecast probe, so health polling does not spend the allowance.
    `at` is when the source last answered, never the time of the check."""

    def __init__(self, upstream: Upstream | None = None):
        self._upstream = upstream
        self._last_ok_at: float | None = None

    def document(self) -> dict:
        up = self._upstream or UPSTREAM
        url = FORECAST_URL + "?latitude=31.78&longitude=35.22&current=temperature_2m"
        ok = False
        try:
            res = up.get(url, STATUS_TTL_S, STATUS_STALE_AFTER_S, _status_probe)
            ok = not res.stale
            self._last_ok_at = res.fetched_at
        except UpstreamError as err:
            log.info("status probe: %s", err)
        now = up._clock()
        at = self._last_ok_at or (now - STATUS_STALE_AFTER_S - 1)
        return {
            "ok": ok,
            "at": iso(at),
            "stale_after_s": STATUS_STALE_AFTER_S,
            "note": "Open-Meteo answering" if ok else "Open-Meteo not answering",
            "checked_at": iso(now),
            "calls_today": up.used_today,
            "daily_budget": up.budget,
            "attribution": ATTRIBUTION["weather"],
        }


def _status_probe(doc: dict) -> float:
    value = num(doc["current"]["temperature_2m"])
    if value is None:
        raise UpstreamError("The probe had no temperature.")
    return value
