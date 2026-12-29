"""GovMap Explorer: Israel's open cadastral map layers on 127.0.0.1:8820.

Standard library only, no Streamlit. What is live here is the *open* GovMap
GeoServer: both its WMS raster tiles and its WFS are proxied by this server
(neither sends a CORS header the browser can use; see OPEN_WMS below). The
official GovMap REST services, basemap tiles and JS SDK need a domain-bound
apiToken that has not been registered yet; this server never spoofs an
Origin/Referer to get around that. See README.md for the service table and
the token registration steps.
"""

from __future__ import annotations

import argparse
import base64
import http.client
import json
import logging
import math
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HOST = os.environ.get("GOVMAP_HOST", "127.0.0.1")
PORT = int(os.environ.get("GOVMAP_PORT", "8820"))

# The old open.govmap.gov.il/geoserver/opendata/{wms,wfs} URLs now answer
# 301 to these www.govmap.gov.il endpoints (checked 2026-12-28), and the
# redirect target sends no Access-Control-Allow-Origin, so browser-direct
# tiles fail with CORS errors. Point at the canonical endpoints directly
# (the opener still refuses redirects) and proxy both services.
OPEN_WMS = "https://www.govmap.gov.il/api/data/mapi/wms"
OPEN_WFS = "https://www.govmap.gov.il/api/data/mapi/wfs"
NOMINATIM = "https://nominatim.openstreetmap.org/search"
USER_AGENT = "ziondata-govmap/1.0 (+https://govmap.ziondata.link)"
UPSTREAM_TIMEOUT_S = 15.0
MAX_UPSTREAM_BYTES = 4_000_000
WFS_CACHE_TTL_S = 600.0
WMS_CACHE_TTL_S = 1800.0
SEARCH_CACHE_TTL_S = 3600.0
STATUS_TTL_S = 300.0
STATUS_PROBE_TIMEOUT_S = 5.0
# Nominatim allows 1 req/s; queue only briefly, then shed load with a 503
# instead of piling up sleeping threads behind a long queue.
MAX_NOMINATIM_WAIT_S = 3.0
STATUS_STALE_AFTER_S = 900
RATE_LIMIT_BACKOFF_S = 300.0  # a 429 from upstream is a hard stop, not a retry cue
MAX_FEATURES = 200
DEFAULT_FEATURES = 50
# Parcel lookups are local; a huge box is either a mistake or scraping.
MAX_BBOX_SPAN_DEG = 0.5
ISRAEL_BOUNDS = (33.0, 28.5, 37.0, 34.5)  # min_lon, min_lat, max_lon, max_lat, generous
# Same generous box in EPSG:3857 metres, for WMS tile bboxes, plus a span
# cap: the widest real tile (lowest layer min_zoom, zoom 7) spans
# ~313 km, so 400 km leaves headroom while refusing whole-region renders.
ISRAEL_BOUNDS_3857 = (3_600_000.0, 3_250_000.0, 4_200_000.0, 4_170_000.0)
MAX_TILE_SPAN_M = 400_000.0
MAX_TILE_PX = 512

log = logging.getLogger("govmap")

# The 15 layers the open GeoServer publishes (WFS/WMS GetCapabilities,
# checked 2026-12-28). Bare lowercase names: "opendata:PARCEL_ALL" 404s.
# Hebrew titles are the service's own; English is ours.
LAYERS = [
    {"name": "parcel_all", "en": "Parcels", "he": "חלקות", "min_zoom": 12, "default": True},
    {"name": "sub_gush_all", "en": "Blocks (gushim)", "he": "גושים", "min_zoom": 11},
    {
        "name": "layer_237294",
        "en": "Unregistered parcels",
        "he": "חלקות לא מוסדרות",
        "min_zoom": 12,
    },
    {"name": "sheet_k_new", "en": "Unregistered blocks", "he": "גושים לא מוסדרים", "min_zoom": 11},
    {"name": "add_parcel_3d", "en": "3D parcel levies", "he": "היטלי חלקות 3d", "min_zoom": 13},
    {"name": "cadaster_notes", "en": "Cadastre notes", "he": "הערות קדסטר", "min_zoom": 13},
    {
        "name": "regional_authorities",
        "en": "Local authorities",
        "he": "רשויות מקומיות",
        "min_zoom": 7,
    },
    {"name": "water_flow", "en": "Streams", "he": "נחלים", "min_zoom": 9},
    {"name": "tazars", "en": "TAZAR plans", "he": 'תצ"ר', "min_zoom": 12},
    {
        "name": "layer_240014",
        "en": "Parcel boundary points",
        "he": "נקודות גבול חלקה",
        "min_zoom": 14,
    },
    {
        "name": "layer_240040",
        "en": "Cadastre process boundaries",
        "he": "גבולות תהליכי קדסטר",
        "min_zoom": 12,
    },
    {"name": "layer_243011", "en": 'KMK (קמ"ק)', "he": 'קמ"ק', "min_zoom": 12},
    {"name": "layer_243012", "en": 'TT"G (תת"ג)', "he": 'תת"ג', "min_zoom": 12},
    {
        "name": "layer_272440",
        "en": "2D parcels in process",
        "he": "חלקות דו-ממדיות בתהליך",
        "min_zoom": 12,
    },
    {
        "name": "layer_272445",
        "en": "Boundary points in process",
        "he": "נקודות גבול בתהליך",
        "min_zoom": 14,
    },
]
LAYER_NAMES = {layer["name"] for layer in LAYERS}

# Internal identifiers the WFS attaches to features; not shown to visitors.
# Matched case-insensitively: a casing change upstream must not leak them.
DROP_PROPERTIES = {"globalid", "blockuniqueid", "blockid", "owner", "objectid"}
# Area fields the parcel card shows in m². Only a finite positive number
# is an area; anything else (negative, zero, text, bool) is dropped so
# the card shows "—" instead of an impossible figure as fact.
AREA_PROPERTIES = {"legal_area", "shape_area"}

CSP = (
    "default-src 'self'; "
    "script-src 'self' 'unsafe-inline' https://unpkg.com; "
    "style-src 'self' 'unsafe-inline' https://unpkg.com; "
    "img-src 'self' data: blob: https://tiles.openfreemap.org; "
    "connect-src 'self' https://tiles.openfreemap.org; "
    "font-src 'self' data: https://tiles.openfreemap.org; "
    "worker-src 'self' blob:; "
    "frame-ancestors https://ziondata.link https://www.ziondata.link; "
    "base-uri 'self'; "
    "form-action 'self'; "
    "object-src 'none'"
)
FAVICON_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAABAAAAAQCAYAAAAf8/9hAAAARklEQVR42mNg51djoAQz0NSAZ4ez"
    "/oMwWQbANBMyhCjN+AwhWjMuQ0jSjM0QkjWjG0I9Ayj2AlUCkSrRSJWERJWkTLfcCADq4ypIuziSIgAA"
    "AABJRU5ErkJggg=="
)


class UpstreamError(Exception):
    """An upstream call failed; `status` is what we tell the visitor."""

    def __init__(self, message: str, status: int = 502, retry_after_s: float | None = None):
        super().__init__(message)
        self.status = status
        self.retry_after_s = retry_after_s


class BadRequest(Exception):
    pass


# ---------------------------------------------------------------- upstream


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Upstream URLs are fixed constants; a redirect is never followed, so
    a compromised or moved upstream cannot bounce us somewhere else."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _default_opener():
    return urllib.request.build_opener(_NoRedirect).open


class Upstream:
    """One gate for every outbound call: cache, 429 hard-stop backoff, and
    Nominatim's one-request-per-second rule."""

    def __init__(self, opener=None):
        self._opener = opener or _default_opener()
        self._lock = threading.Lock()
        self._cache: dict[str, tuple[float, bytes, float]] = {}
        self._backoff_until = 0.0
        self._last_nominatim_at = 0.0

    def _backoff_error(self, now: float) -> UpstreamError:
        return UpstreamError(
            "The upstream map service asked us to slow down; try again shortly.",
            status=503,
            retry_after_s=max(1, round(self._backoff_until - now)),
        )

    def fetch(
        self,
        url: str,
        cache_ttl_s: float = 0.0,
        timeout_s: float = UPSTREAM_TIMEOUT_S,
        validate=None,
    ) -> tuple[bytes, bool]:
        """GET `url`; returns (body, from_cache). Raises UpstreamError.

        `validate(body)`, when given, runs on a fresh body before it is
        cached (see fetch_with_age)."""
        body, from_cache, _fetched_at = self.fetch_with_age(
            url, cache_ttl_s=cache_ttl_s, timeout_s=timeout_s, validate=validate
        )
        return body, from_cache

    def fetch_with_age(
        self,
        url: str,
        cache_ttl_s: float = 0.0,
        timeout_s: float = UPSTREAM_TIMEOUT_S,
        validate=None,
    ) -> tuple[bytes, bool, float]:
        """GET `url`; returns (body, from_cache, fetched_at_epoch).

        fetched_at is when the answer was fetched from upstream (the
        cache-store time on a hit), never the layer's update date --
        GovMap publishes none. `validate(body)`, when given, runs on a
        fresh body before it is cached and raises UpstreamError for an
        unusable answer (a malformed HTTP-200, say), so an unusable
        answer is never cached: the visitor's retry reaches upstream
        again instead of replaying the same bad body for the whole
        cache TTL. Cached bodies passed validation when they were
        stored, so hits are not re-validated. Raises UpstreamError."""
        now = time.time()
        with self._lock:
            hit = self._cache.get(url)
            if hit and hit[0] > now:
                return hit[1], True, hit[2]
            if now < self._backoff_until:
                raise self._backoff_error(now)
            if url.startswith(NOMINATIM):
                wait = self._last_nominatim_at + 1.1 - now
                if wait > MAX_NOMINATIM_WAIT_S:
                    # Queue is full: shed load now rather than parking this
                    # thread (and every later one) in an unbounded sleep.
                    raise UpstreamError(
                        "Place search is busy; try again in a few seconds.",
                        status=503,
                        retry_after_s=max(1, round(wait)),
                    )
                self._last_nominatim_at = now + max(wait, 0.0)
            else:
                wait = 0.0
        if wait > 0:
            time.sleep(wait)
            # A 429 may have landed while we slept (or another thread may
            # have cached this exact answer): recheck before calling out.
            now = time.time()
            with self._lock:
                hit = self._cache.get(url)
                if hit and hit[0] > now:
                    return hit[1], True, hit[2]
                if now < self._backoff_until:
                    raise self._backoff_error(now)
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with self._opener(req, timeout=timeout_s) as resp:
                body = resp.read(MAX_UPSTREAM_BYTES + 1)
        except urllib.error.HTTPError as err:
            if err.code == 429:
                with self._lock:
                    self._backoff_until = time.time() + RATE_LIMIT_BACKOFF_S
                log.warning("upstream 429 for %s; backing off %ds", url, RATE_LIMIT_BACKOFF_S)
                raise UpstreamError(
                    "The upstream map service rate-limited us; try again in a few minutes.",
                    status=503,
                    retry_after_s=RATE_LIMIT_BACKOFF_S,
                ) from err
            raise UpstreamError(f"The upstream map service answered HTTP {err.code}.") from err
        except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as err:
            raise UpstreamError("The upstream map service did not answer.") from err
        if len(body) > MAX_UPSTREAM_BYTES:
            raise UpstreamError("The upstream answer was too large to show.")
        if validate is not None:
            validate(body)
        fetched_at = time.time()
        # Cache only modest bodies: 128 x 512 KB stays well inside the
        # unit's 256M cap even if every entry is a large WFS answer.
        if cache_ttl_s > 0 and len(body) <= 512_000:
            with self._lock:
                if len(self._cache) >= 128:
                    oldest = min(self._cache, key=lambda k: self._cache[k][0])
                    del self._cache[oldest]
                self._cache[url] = (fetched_at + cache_ttl_s, body, fetched_at)
        return body, False, fetched_at


UPSTREAM = Upstream()


# ---------------------------------------------------------------- WFS proxy


def _reject_duplicates(params: dict[str, list[str]]) -> None:
    """A repeated parameter is ambiguous (?layer=a&layer=b): refuse it
    instead of silently taking the first value."""
    for key, values in params.items():
        if len(values) > 1:
            raise BadRequest(f"duplicate parameter: {key}")


def parse_wfs_query(params: dict[str, list[str]]) -> tuple[str, dict[str, str], int]:
    """Validate /api/wfs parameters; returns (layer, upstream params, limit).

    Exactly one selector: bbox=min_lon,min_lat,max_lon,max_lat, or gush (and
    optionally parcel) on parcel_all. Nothing user-supplied reaches the
    upstream URL except validated numbers and an allowlisted layer name.
    Unknown parameters are refused, as on /api/wms, rather than silently
    ignored.
    """
    _reject_duplicates(params)
    unknown = set(params) - {"layer", "limit", "bbox", "gush", "parcel"}
    if unknown:
        raise BadRequest(f"unsupported parameter: {sorted(unknown)[0]}")

    def one(key: str) -> str | None:
        values = params.get(key)
        return values[0] if values else None

    layer = one("layer") or "parcel_all"
    if layer not in LAYER_NAMES:
        raise BadRequest(f"unknown layer: {layer!r} (see /api/layers)")
    try:
        limit = int(one("limit") or DEFAULT_FEATURES)
    except ValueError:
        raise BadRequest("limit must be a whole number") from None
    limit = max(1, min(limit, MAX_FEATURES))

    bbox_raw, gush_raw, parcel_raw = one("bbox"), one("gush"), one("parcel")
    if bool(bbox_raw) == bool(gush_raw):
        raise BadRequest("give exactly one of bbox= or gush=")
    if parcel_raw and not gush_raw:
        raise BadRequest("parcel= needs gush= as well")
    upstream = {
        "service": "WFS",
        "version": "2.0.0",
        "request": "GetFeature",
        "typeNames": layer,
        "outputFormat": "application/json",
        "srsName": "EPSG:4326",
        "count": str(limit),
    }
    if bbox_raw:
        try:
            bbox = [float(part) for part in bbox_raw.split(",")]
        except ValueError:
            raise BadRequest("bbox must be min_lon,min_lat,max_lon,max_lat") from None
        if len(bbox) != 4:
            raise BadRequest("bbox must be min_lon,min_lat,max_lon,max_lat")
        min_lon, min_lat, max_lon, max_lat = bbox
        lo_lon, lo_lat, hi_lon, hi_lat = ISRAEL_BOUNDS
        if not (lo_lon <= min_lon < max_lon <= hi_lon and lo_lat <= min_lat < max_lat <= hi_lat):
            raise BadRequest("bbox is outside the map area or inverted")
        if max_lon - min_lon > MAX_BBOX_SPAN_DEG or max_lat - min_lat > MAX_BBOX_SPAN_DEG:
            raise BadRequest("bbox is too large; zoom in and try a smaller area")
        upstream["bbox"] = ",".join(f"{v:.7f}" for v in bbox) + ",EPSG:4326"
    else:
        if layer != "parcel_all":
            raise BadRequest("gush/parcel search only works on the parcel_all layer")
        try:
            gush = int(gush_raw)  # type: ignore[arg-type]
            parcel = int(parcel_raw) if parcel_raw else None
        except ValueError:
            raise BadRequest("gush and parcel must be whole numbers") from None
        if not (1 <= gush <= 999999) or (parcel is not None and not (1 <= parcel <= 999999)):
            raise BadRequest("gush and parcel must be between 1 and 999999")
        # The upstream WAF 404s any CQL containing AND (verified 2026-12-28),
        # so gush+parcel goes through the name field: "parcel/gush/suffix".
        if parcel is not None:
            upstream["CQL_FILTER"] = f"name LIKE '{parcel}/{gush}/%'"
        else:
            upstream["CQL_FILTER"] = f"gush_num={gush}"
    return layer, upstream, limit


def _num_eq(value: object, wanted: int) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return value == wanted
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip()) == wanted
    return False


def clean_geojson(
    body: bytes, gush: int | None = None, parcel: int | None = None
) -> bytes:
    """Parse the WFS answer and drop internal identifier properties.

    When gush (and optionally parcel) were requested, post-filter to
    them: the upstream CQL name filter does not always narrow (a
    6904/106 search returned parcel 1 first, 2026-12-29), and serving
    a different parcel than asked for is worse than serving none.
    The bbox/tap path passes neither and is untouched.

    The answer served to the browser must be strict JSON: Python's json
    module otherwise accepts (and re-emits) NaN/Infinity, which the
    browser's JSON.parse refuses, breaking the whole lookup.
    """

    def reject_constant(constant: str):
        raise ValueError(f"non-strict JSON constant {constant}")

    try:
        doc = json.loads(body.decode("utf-8"), parse_constant=reject_constant)
    except (ValueError, UnicodeDecodeError) as err:
        raise UpstreamError("The upstream map service sent an unreadable answer.") from err
    if not isinstance(doc, dict) or doc.get("type") != "FeatureCollection":
        raise UpstreamError("The upstream map service sent an unexpected answer.")
    features = doc.get("features")
    if not isinstance(features, list) or not all(isinstance(f, dict) for f in features):
        raise UpstreamError("The upstream map service sent an unexpected answer.")
    if gush is not None:
        features = [
            f for f in features
            if isinstance(f.get("properties"), dict)
            and _num_eq(f["properties"].get("gush_num"), gush)
            and (parcel is None or _num_eq(f["properties"].get("parcel"), parcel))
        ]
        doc["features"] = features
        for key in ("totalFeatures", "numberReturned"):
            if key in doc:
                doc[key] = len(features)
    for feature in features:
        props = feature.get("properties")
        if isinstance(props, dict):
            for key in list(props):
                if key.lower() in DROP_PROPERTIES:
                    del props[key]
                elif key in AREA_PROPERTIES and not (
                    isinstance(props[key], (int, float))
                    and not isinstance(props[key], bool)
                    and math.isfinite(props[key])
                    and props[key] > 0
                ):
                    del props[key]
    try:
        # allow_nan=False is the backstop for values like 1e999, which
        # parse to inf without hitting parse_constant.
        return json.dumps(doc, ensure_ascii=False, allow_nan=False).encode("utf-8")
    except ValueError as err:
        raise UpstreamError("The upstream map service sent an unreadable answer.") from err


def wfs_query(params: dict[str, list[str]], upstream: Upstream = UPSTREAM) -> tuple[bytes, bool]:
    body, from_cache, _fetched_at = wfs_query_with_age(params, upstream)
    return body, from_cache


def wfs_query_with_age(
    params: dict[str, list[str]], upstream: Upstream = UPSTREAM
) -> tuple[bytes, bool, float]:
    """As wfs_query, plus when the answer was fetched from upstream
    (cache-store time on a hit) so the page can label retrieval time
    honestly instead of implying a fresh fetch."""
    _layer, upstream_params, _limit = parse_wfs_query(params)
    # Selector already validated as whole numbers by parse_wfs_query.
    gush = int(params["gush"][0]) if params.get("gush") else None
    parcel = int(params["parcel"][0]) if params.get("parcel") else None
    url = OPEN_WFS + "?" + urllib.parse.urlencode(upstream_params)
    # Validate before caching (clean_geojson runs again to produce the
    # served body; answers are small and correctness beats the re-parse).
    body, from_cache, fetched_at = upstream.fetch_with_age(
        url, cache_ttl_s=WFS_CACHE_TTL_S,
        validate=lambda b: clean_geojson(b, gush, parcel),
    )
    return clean_geojson(body, gush, parcel), from_cache, fetched_at


# ---------------------------------------------------------------- WMS proxy


def parse_wms_query(params: dict[str, list[str]]) -> dict[str, str]:
    """Validate /api/wms tile parameters; returns upstream WMS params.

    The browser sends only layers=<one allowlisted layer>, bbox in
    EPSG:3857 metres, and width/height. Everything else upstream is a
    fixed constant here, so nothing user-supplied can widen the request
    (no other WMS operation, format, style or layer stack).
    """
    _reject_duplicates(params)
    unknown = set(params) - {"layers", "bbox", "width", "height"}
    if unknown:
        raise BadRequest(f"unsupported parameter: {sorted(unknown)[0]}")

    def one(key: str) -> str | None:
        values = params.get(key)
        return values[0] if values else None

    layer = one("layers") or ""
    if layer not in LAYER_NAMES:
        raise BadRequest(f"unknown layer: {layer!r} (see /api/layers)")
    try:
        bbox = [float(part) for part in (one("bbox") or "").split(",")]
    except ValueError:
        raise BadRequest("bbox must be min_x,min_y,max_x,max_y in EPSG:3857 metres") from None
    if len(bbox) != 4 or not all(v == v and abs(v) != float("inf") for v in bbox):
        raise BadRequest("bbox must be min_x,min_y,max_x,max_y in EPSG:3857 metres")
    min_x, min_y, max_x, max_y = bbox
    lo_x, lo_y, hi_x, hi_y = ISRAEL_BOUNDS_3857
    if not (lo_x <= min_x < max_x <= hi_x and lo_y <= min_y < max_y <= hi_y):
        raise BadRequest("bbox is outside the map area or inverted")
    if max_x - min_x > MAX_TILE_SPAN_M or max_y - min_y > MAX_TILE_SPAN_M:
        raise BadRequest("bbox is too large; zoom in and try a smaller area")
    try:
        width = int(one("width") or 256)
        height = int(one("height") or 256)
    except ValueError:
        raise BadRequest("width and height must be whole numbers") from None
    if not (1 <= width <= MAX_TILE_PX and 1 <= height <= MAX_TILE_PX):
        raise BadRequest(f"width and height must be between 1 and {MAX_TILE_PX}")
    return {
        "service": "WMS",
        "version": "1.1.1",
        "request": "GetMap",
        "layers": layer,
        "styles": "",
        "srs": "EPSG:3857",
        "bbox": ",".join(f"{v:.2f}" for v in bbox),
        "width": str(width),
        "height": str(height),
        "format": "image/png",
        "transparent": "true",
    }


def _require_png(body: bytes) -> None:
    # GeoServer reports some failures as an XML exception with HTTP 200;
    # never pass that to the browser labelled as a tile, and (via the
    # fetch validate hook) never cache it as one either.
    if not body.startswith(b"\x89PNG"):
        raise UpstreamError("The upstream map service did not return a map tile.")


def wms_tile(params: dict[str, list[str]], upstream: Upstream = UPSTREAM) -> tuple[bytes, bool]:
    url = OPEN_WMS + "?" + urllib.parse.urlencode(parse_wms_query(params))
    body, from_cache = upstream.fetch(
        url, cache_ttl_s=WMS_CACHE_TTL_S, validate=_require_png
    )
    _require_png(body)  # cached bodies were validated on store; belt and braces
    return body, from_cache


def parse_search_query(params: dict[str, list[str]]) -> str:
    """Validate /api/search parameters; returns the search text.
    Unknown and duplicate parameters are refused, as on /api/wms."""
    _reject_duplicates(params)
    unknown = set(params) - {"q"}
    if unknown:
        raise BadRequest(f"unsupported parameter: {sorted(unknown)[0]}")
    return (params.get("q") or [""])[0]


def place_search(query: str, upstream: Upstream = UPSTREAM) -> tuple[bytes, bool]:
    q = " ".join((query or "").split())
    if not (2 <= len(q) <= 120):
        raise BadRequest("search text must be 2 to 120 characters")
    url = (
        NOMINATIM
        + "?"
        + urllib.parse.urlencode(
            {
                "q": q,
                "format": "jsonv2",
                "limit": "5",
                "countrycodes": "il",
                "accept-language": "he,en",
            }
        )
    )
    # Validate before caching, so a malformed answer does not break
    # this search text for the whole cache TTL.
    body, from_cache = upstream.fetch(
        url, cache_ttl_s=SEARCH_CACHE_TTL_S, validate=_parse_search_results
    )
    return _parse_search_results(body), from_cache


def _parse_search_results(body: bytes) -> bytes:
    """Nominatim answer -> {"results": [{name, lat, lon}]} JSON bytes.

    A non-list answer is an upstream failure, not "no places found".
    Individual unusable rows (not an object, no name, non-finite or
    out-of-area coordinates) are skipped: one bad row must not crash
    the search or send the map to NaN/999 degrees. The search is
    countrycodes=il, so the generous Israel box is the sanity bound.
    """
    try:
        rows = json.loads(body.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as err:
        raise UpstreamError("The place search sent an unreadable answer.") from err
    if not isinstance(rows, list):
        raise UpstreamError("The place search sent an unexpected answer.")
    lo_lon, lo_lat, hi_lon, hi_lat = ISRAEL_BOUNDS
    results = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        name = row.get("display_name")
        if not isinstance(name, str) or not name.strip():
            continue
        try:
            lat, lon = float(row["lat"]), float(row["lon"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (math.isfinite(lat) and math.isfinite(lon)):
            continue
        if not (lo_lon <= lon <= hi_lon and lo_lat <= lat <= hi_lat):
            continue
        results.append({"name": name, "lat": lat, "lon": lon})
    return json.dumps(
        {"results": results}, ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


# ---------------------------------------------------------------- status


class Status:
    """Per-service checks, cached. `at` is the last time the open services
    answered, so the hub marks the card stale when they stop answering."""

    def __init__(self, upstream: Upstream = UPSTREAM):
        self._upstream = upstream
        self._lock = threading.Lock()
        self._probe_lock = threading.Lock()  # one prober at a time, no stampede
        self._doc: dict | None = None
        self._checked_at = 0.0
        self._last_ok_at: float | None = None

    def _probe(
        self,
        url: str,
        expect_prefix: bytes | None = None,
        expect_feature_collection: bool = False,
    ) -> dict:
        started = time.time()
        try:
            body, _cached = self._upstream.fetch(url, timeout_s=STATUS_PROBE_TIMEOUT_S)
        except UpstreamError as err:
            state = "rate_limited" if err.status == 503 else "down"
            return {"state": state, "detail": str(err)}
        if expect_prefix and not body.startswith(expect_prefix):
            return {"state": "down", "detail": "answered, but not as expected"}
        if expect_feature_collection:
            try:
                doc = json.loads(body.decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                doc = None
            if (
                not isinstance(doc, dict)
                or doc.get("type") != "FeatureCollection"
                or not isinstance(doc.get("features"), list)
            ):
                return {"state": "down", "detail": "answered, but not as expected"}
        return {"state": "live", "detail": f"answered in {time.time() - started:.1f}s"}

    def _fresh_doc(self, now: float) -> dict | None:
        with self._lock:
            if self._doc is not None and now - self._checked_at < STATUS_TTL_S:
                return self._doc
        return None

    def document(self) -> dict:
        fresh = self._fresh_doc(time.time())
        if fresh is not None:
            return fresh
        with self._probe_lock:
            # Another thread may have probed while we waited for the lock.
            fresh = self._fresh_doc(time.time())
            if fresh is not None:
                return fresh
            return self._probe_all()

    def _probe_all(self) -> dict:
        now = time.time()
        wms_url = (
            OPEN_WMS
            + "?"
            + urllib.parse.urlencode(
                {
                    "service": "WMS",
                    "version": "1.1.1",
                    "request": "GetMap",
                    "layers": "parcel_all",
                    "styles": "",
                    "srs": "EPSG:3857",
                    "bbox": "3870000,3780000,3880000,3790000",
                    "width": "8",
                    "height": "8",
                    "format": "image/png",
                    "transparent": "true",
                }
            )
        )
        wfs_url = (
            OPEN_WFS
            + "?"
            + urllib.parse.urlencode(
                {
                    "service": "WFS",
                    "version": "2.0.0",
                    "request": "GetFeature",
                    "typeNames": "parcel_all",
                    "outputFormat": "application/json",
                    "srsName": "EPSG:4326",
                    "count": "1",
                    "bbox": "34.775,32.065,34.785,32.075,EPSG:4326",
                }
            )
        )
        services = {
            "open_wms": {
                "label": "Open WMS layers (via this server)",
                **self._probe(wms_url, b"\x89PNG"),
            },
            "open_wfs": {
                "label": "Open WFS parcel data (via this server)",
                **self._probe(wfs_url, expect_feature_collection=True),
            },
            "govmap_tiles": {
                "label": "GovMap basemap tiles",
                "state": "token_pending",
                "detail": "needs a domain-bound apiToken; not registered yet",
            },
            "govmap_search": {
                "label": "GovMap place/address search (REST)",
                "state": "token_pending",
                "detail": "needs a domain-bound apiToken; not registered yet",
            },
            "govmap_catalogue": {
                "label": "GovMap layer catalogue (REST)",
                "state": "token_pending",
                "detail": "needs a domain-bound apiToken; not registered yet",
            },
        }
        open_live = all(services[k]["state"] == "live" for k in ("open_wms", "open_wfs"))
        with self._lock:
            if open_live:
                self._last_ok_at = now
            at = self._last_ok_at or (now - STATUS_STALE_AFTER_S - 1)
            self._checked_at = now
            self._doc = {
                "ok": open_live,
                "at": datetime.fromtimestamp(at, UTC).isoformat(timespec="seconds"),
                "stale_after_s": STATUS_STALE_AFTER_S,
                "note": (
                    "open GovMap WMS/WFS live; official tiles/search/catalogue "
                    "wait for apiToken registration"
                    if open_live
                    else "open GovMap services not answering; see services"
                ),
                "checked_at": datetime.fromtimestamp(now, UTC).isoformat(timespec="seconds"),
                # Machine-readable freshness honesty: the open feed
                # publishes no per-layer update date, so this is null
                # on purpose -- consumers must not invent one from
                # checked_at. Cache TTLs bound how old a proxied
                # answer can be when served.
                "layer_update_dates": None,
                "cache_ttl_s": {
                    "wfs": int(WFS_CACHE_TTL_S),
                    "wms_tile": int(WMS_CACHE_TTL_S),
                    "place_search": int(SEARCH_CACHE_TTL_S),
                    "status": int(STATUS_TTL_S),
                },
                "services": services,
                "layers": [layer["name"] for layer in LAYERS],
                "attribution": "המרכז למיפוי ישראל / GovMap",
            }
            return self._doc


STATUS = Status()


# ---------------------------------------------------------------- HTTP


def security_headers() -> list[tuple[str, str]]:
    return [
        ("X-Content-Type-Options", "nosniff"),
        ("Referrer-Policy", "strict-origin-when-cross-origin"),
        ("Content-Security-Policy", CSP),
        ("Permissions-Policy", "camera=(), microphone=(), geolocation=(self), payment=()"),
        ("Strict-Transport-Security", "max-age=31536000; includeSubDomains"),
    ]


class RateLimiter:
    """Small per-IP cap on the proxy endpoints, so one visitor cannot turn
    this server into a bulk scraper of the open service."""

    def __init__(self, limit: int = 120, window_s: float = 60.0):
        self.limit = limit
        self.window_s = window_s
        self._lock = threading.Lock()
        self._hits: dict[str, list[float]] = {}

    def allow(self, key: str) -> bool:
        now = time.time()
        with self._lock:
            hits = [t for t in self._hits.get(key, []) if now - t < self.window_s]
            if len(hits) >= self.limit:
                self._hits[key] = hits
                return False
            hits.append(now)
            self._hits[key] = hits
            if len(self._hits) > 4096:
                self._hits = {
                    k: v for k, v in self._hits.items() if v and now - v[-1] < self.window_s
                }
            return True


LIMITER = RateLimiter()
# A single map view is dozens of tiles, so tiles get their own, larger
# per-IP budget; the WFS/search cap above stays tight.
TILE_LIMITER = RateLimiter(limit=600, window_s=60.0)


class Handler(BaseHTTPRequestHandler):
    server_version = "GovMapExplorer/1.0"

    def _send(
        self,
        status: int,
        body: bytes,
        ctype: str,
        cache: str = "no-store",
        extra: list[tuple[str, str]] | None = None,
    ) -> None:
        self._response_started = True
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        for name, value in security_headers():
            self.send_header(name, value)
        for name, value in extra or []:
            self.send_header(name, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(
        self,
        status: int,
        doc: dict,
        cache: str = "no-store",
        extra: list[tuple[str, str]] | None = None,
    ) -> None:
        self._send(
            status,
            json.dumps(doc, ensure_ascii=False).encode("utf-8"),
            "application/json; charset=utf-8",
            cache,
            extra,
        )

    def _client_key(self) -> str:
        # Behind the Cloudflare tunnel CF-Connecting-IP is the visitor;
        # X-Forwarded-For is client-spoofable, so it is not trusted here.
        return self.headers.get("CF-Connecting-IP", "").strip() or self.client_address[0]

    # Routes whose GET can spend rate-limit budget or call upstream.
    # HEAD must never do either, so it is refused there (405, Allow:
    # GET) and served normally (headers only) on the cheap local routes.
    _HEAD_REFUSED = frozenset({"/api/wms", "/api/wfs", "/api/search", "/api/status"})

    def do_GET(self) -> None:  # noqa: N802
        self._response_started = False
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path
        params = urllib.parse.parse_qs(parsed.query, keep_blank_values=True)
        try:
            if self.command == "HEAD" and path in self._HEAD_REFUSED:
                return self._json(
                    405,
                    {"error": "HEAD is not supported here; use GET"},
                    extra=[("Allow", "GET")],
                )
            if path in ("/", "/index.html"):
                return self._send(
                    200,
                    (ROOT / "index.html").read_bytes(),
                    "text/html; charset=utf-8",
                    "public, max-age=300",
                )
            if path == "/api/health":
                return self._send(200, b'{"ok": true}', "application/json")
            if path == "/api/layers":
                return self._json(200, {"layers": LAYERS, "wms": "/api/wms"}, "public, max-age=3600")
            if path == "/api/status":
                return self._json(200, STATUS.document())
            if path == "/api/wms":
                parse_wms_query(params)  # refuse bad input before spending budget
                if not TILE_LIMITER.allow(self._client_key()):
                    return self._json(
                        429,
                        {"error": "too many requests; slow down a little"},
                        extra=[("Retry-After", "60")],
                    )
                body, from_cache = wms_tile(params)
                return self._send(
                    200,
                    body,
                    "image/png",
                    "public, max-age=3600",
                    [("X-Cache", "hit" if from_cache else "miss")],
                )
            if path in ("/api/wfs", "/api/search"):
                # Refuse bad/duplicate input before spending rate-limit
                # budget or touching upstream.
                if path == "/api/wfs":
                    parse_wfs_query(params)
                else:
                    parse_search_query(params)
                if not LIMITER.allow(self._client_key()):
                    return self._json(
                        429,
                        {"error": "too many requests; slow down a little"},
                        extra=[("Retry-After", "60")],
                    )
                extra = []
                if path == "/api/wfs":
                    body, from_cache, fetched_at = wfs_query_with_age(params)
                    extra.append((
                        "X-Upstream-Fetched-At",
                        datetime.fromtimestamp(fetched_at, UTC).isoformat(
                            timespec="seconds"
                        ),
                    ))
                else:
                    body, from_cache = place_search(parse_search_query(params))
                extra.append(("X-Cache", "hit" if from_cache else "miss"))
                return self._send(
                    200,
                    body,
                    "application/json; charset=utf-8",
                    "public, max-age=60",
                    extra,
                )
            if path == "/robots.txt":
                body = b"User-agent: *\nAllow: /\n\nSitemap: https://govmap.ziondata.link/sitemap.xml\n"
                return self._send(200, body, "text/plain; charset=utf-8", "public, max-age=3600")
            if path == "/sitemap.xml":
                body = (
                    b"<?xml version='1.0' encoding='UTF-8'?>\n"
                    b"<urlset xmlns='http://www.sitemaps.org/schemas/sitemap/0.9'>\n"
                    b"<url><loc>https://govmap.ziondata.link/</loc></url>\n"
                    b"</urlset>\n"
                )
                return self._send(
                    200, body, "application/xml; charset=utf-8", "public, max-age=3600"
                )
            if path in ("/favicon.ico", "/favicon.png"):
                return self._send(200, FAVICON_PNG, "image/png", "public, max-age=86400")
            return self._json(404, {"error": "not found"})
        except BadRequest as err:
            return self._json(400, {"error": str(err)})
        except UpstreamError as err:
            extra = []
            if err.retry_after_s:
                extra.append(("Retry-After", str(int(err.retry_after_s))))
            return self._json(err.status, {"error": str(err)}, extra=extra)
        except (BrokenPipeError, ConnectionResetError):
            # The visitor went away mid-answer; nobody is left to tell.
            log.debug("client disconnected during %s", path)
            return None
        except Exception:
            # Never drop the connection silently: log the detail here,
            # tell the visitor only that it failed. If headers already
            # went out, a second response would corrupt the first.
            log.exception("unhandled error serving %s", path)
            if getattr(self, "_response_started", False):
                self.close_connection = True
                return None
            return self._json(500, {"error": "internal error"})

    do_HEAD = do_GET  # noqa: N815

    def _method_not_allowed(self) -> None:
        self._response_started = False
        self._json(
            405,
            {"error": "method not allowed; use GET"},
            extra=[("Allow", "GET, HEAD")],
        )

    do_POST = _method_not_allowed  # noqa: N815
    do_PUT = _method_not_allowed  # noqa: N815
    do_PATCH = _method_not_allowed  # noqa: N815
    do_DELETE = _method_not_allowed  # noqa: N815
    do_OPTIONS = _method_not_allowed  # noqa: N815
    do_TRACE = _method_not_allowed  # noqa: N815
    do_CONNECT = _method_not_allowed  # noqa: N815

    def send_error(self, code, message=None, explain=None) -> None:
        # BaseHTTPRequestHandler's default is an HTML page with no
        # security headers (unknown method -> 501, over-long URI,
        # malformed request line). Keep the same JSON error shape as
        # every other answer from this server.
        if getattr(self, "_response_started", False):
            self.close_connection = True
            return
        self._response_started = False
        extra = [("Allow", "GET, HEAD")] if code in (405, 501) else []
        try:
            self._json(code, {"error": message or self.responses.get(code, ("error",))[0]},
                       extra=extra)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True

    def log_message(self, fmt: str, *args) -> None:
        log.debug("%s - %s", self.address_string(), fmt % args)


def main() -> None:
    global PORT
    parser = argparse.ArgumentParser(description="GovMap Explorer")
    parser.add_argument(
        "--port", type=int, default=PORT, help="port to listen on (default 8820, or GOVMAP_PORT)"
    )
    PORT = parser.parse_args().port
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    httpd = ThreadingHTTPServer((HOST, PORT), Handler)
    log.info("GovMap Explorer on http://%s:%d", HOST, PORT)
    httpd.serve_forever()


if __name__ == "__main__":
    main()
