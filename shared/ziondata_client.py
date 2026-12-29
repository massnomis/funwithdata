"""Shared Python client for the ziondata-core ``/v1`` API (B2).

Stdlib only, so any app can import or copy this one file. Apps talk to
ziondata-core through here and nowhere else: no upstream APIs, no direct
Postgres/Redis (see docs/DATA-OWNERS.md).

    client = ZiondataClient()              # env: ZIONDATA_CORE_URL, ZION_API_TOKEN
    result = client.status()
    result.data                            # primary payload
    result.meta["status"]                  # fresh|late|stale|partial|failed
    result.age_seconds, result.from_cache  # honest age, always

Last-good fallback: a response is kept (memory, plus disk when
``cache_dir`` is set, env ``ZIONDATA_CLIENT_CACHE_DIR``) only if it is a
complete envelope -- ``data`` present and non-null, ``meta`` with every
field well-formed -- and its status is not ``failed``. A legacy payload
with no envelope, a half-formed meta, or a failed owner job is returned
to the caller as-is but never becomes the last-good copy, so garbage
cannot poison the fallback. If core is unreachable, times out, returns
5xx or returns garbage, the last-good payload is served instead -- but
never dressed as fresh. Its status is downgraded (``fresh`` becomes
``late`` immediately, ``stale`` once the data is older than
``stale_after_s``), in ``result.meta`` and in ``result.payload["meta"]``
alike, ``reason`` names the failure and the age, and
``from_cache``/``age_seconds`` say exactly how old it is. Ageing uses
the older of the source age and the cache age: data that was already
500s old when cached does not get a fresh hour just because the cache
copy is young. Unknown age is never fresh, on the live path or the
fallback path. A 4xx (bad token, bad request) is a bug, not an outage:
it raises instead of hiding behind the cache. With no last-good copy,
failure raises :class:`ZiondataUnavailable`; this client never
fabricates data.

Transport: redirects are refused (core never redirects, and the bearer
token must not be forwarded to wherever one points) and environment
proxies are ignored (``ProxyHandler({})``), so ``http_proxy`` in an
app's environment cannot reroute core traffic. Plain ``http://`` is
accepted only for loopback/private/link-local hosts, single-label
names (docker service names) and private suffixes (``.local``,
``.internal``, ``.ts.net``, ...): the bearer token must not cross a
public network in cleartext. Use ``https://`` for anything public, or
pass ``allow_insecure_http=True`` if you really mean it.
"""

import copy
import hashlib
import ipaddress
import json
import math
import os
import threading
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

STATUSES = ("fresh", "late", "stale", "partial", "failed")
DEFAULT_BASE_URL = "http://127.0.0.1:8805"
# Mirrors api/envelope.py: a source_time further than this in the future
# is not clock skew, it is untrustworthy, and never reads as fresh.
MAX_CLOCK_SKEW_S = 300
# How old cached data may get before the fallback calls it "stale"
# rather than "late", per route, mirroring the server's late thresholds:
# /v1/status readings stop saying anything at STATUS_MAX_READING_AGE_S
# (600s); GeoJSON layers are late up to 35d after the weekly import;
# the site registry is owner-held and changes rarely, so a month-old
# snapshot (by last registry change or by cache age) is the stale line.
# Callers can override per call with stale_after_s=.
DEFAULT_STALE_AFTER_S = 3600
ROUTE_STALE_AFTER_S = (
    ("/v1/status", 600),
    ("/v1/osm/geojson/", 35 * 86400),
    ("/v1/towns", 35 * 86400),  # same weekly OSM import as the cities layer
    ("/v1/supermarkets/", 72 * 3600),  # collector cadence is hours; 3d is stale
    ("/v1/buses/arrivals", 300),  # last-good serve max is 5m; past it, stale
    ("/v1/buses/", 300),  # 20s poll; past the route's late line it is stale
    ("/v1/sites", 30 * 86400),
)
_META_FIELDS = ("source", "source_time", "fetched_at", "published_at",
                "status", "reason", "coverage")
_PRIVATE_SUFFIXES = (".localhost", ".local", ".internal", ".lan", ".home",
                     ".intranet", ".ts.net")


class ZiondataError(Exception):
    """Core answered with a 4xx: fix the request/token, do not retry blindly."""

    def __init__(self, message, *, http_status=None, code=None):
        super().__init__(message)
        self.http_status = http_status
        self.code = code


class ZiondataUnavailable(ZiondataError):
    """Core could not be reached and no last-good copy exists."""


@dataclass
class ClientResult:
    data: object  # payload["data"], GeoJSON features, or the legacy payload
    meta: dict  # envelope meta, status/reason adjusted when served from cache
    payload: dict  # full response body, legacy fields included
    from_cache: bool
    age_seconds: float | None  # age of the data, None when genuinely unknown
    http_status: int | None  # None when served from cache after a failure
    error: str | None = None  # why the live call failed, when from_cache


def _parse_time(value) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    return parsed.astimezone(timezone.utc) if parsed.tzinfo else None


def _valid_meta(payload: dict) -> dict | None:
    """The payload's meta if it is a complete envelope, else None.

    Complete means every field present and well-formed: non-empty
    ``source``, a known ``status``, ``coverage`` a dict, ``reason`` null
    exactly when fresh (a non-empty string otherwise), ``published_at``
    a real timestamp, and ``source_time``/``fetched_at`` null or real
    timestamps. Anything less is not provenance we can trust.
    """
    meta = payload.get("meta")
    if not isinstance(meta, dict) or any(field not in meta for field in _META_FIELDS):
        return None
    if not isinstance(meta["source"], str) or not meta["source"]:
        return None
    if meta["status"] not in STATUSES or not isinstance(meta["coverage"], dict):
        return None
    if meta["status"] == "fresh":
        if meta["reason"] is not None:
            return None
    elif not isinstance(meta["reason"], str) or not meta["reason"]:
        return None
    if _parse_time(meta["published_at"]) is None:
        return None
    for field in ("source_time", "fetched_at"):
        if meta[field] is not None and _parse_time(meta[field]) is None:
            return None
    return meta


def _payload_data(payload):
    """The primary payload of a ``/v1`` answer.

    Normally the envelope ``data``. GeoJSON layers carry no ``data``
    copy (it duplicated ``features`` verbatim and doubled the payload),
    so a FeatureCollection's ``features`` is the data. Anything else
    without ``data`` is a legacy payload, returned whole.
    """
    if isinstance(payload, dict):
        if payload.get("data") is not None:
            return payload["data"]
        if payload.get("type") == "FeatureCollection" and isinstance(
            payload.get("features"), list
        ):
            return payload["features"]
    return payload


def _is_last_good(payload) -> bool:
    """May this payload become (or remain) the last-good copy?"""
    if not isinstance(payload, dict):
        return False
    # A complete envelope is required either way: `data`, or the
    # GeoJSON shape whose `features` stands in for it. A bare legacy
    # payload (no data, not a FeatureCollection) is never stored.
    if payload.get("data") is None and _payload_data(payload) is payload:
        return False
    meta = _valid_meta(payload)
    return meta is not None and meta["status"] != "failed"


def _host_is_private(host: str) -> bool:
    host = host.rstrip(".").lower()
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        # A name: loopback, docker/LAN single-label, or private suffix.
        return host == "localhost" or "." not in host or host.endswith(_PRIVATE_SUFFIXES)
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped:
        addr = addr.ipv4_mapped
    # Not globally routable covers loopback, RFC1918, link-local and
    # CGNAT (Tailscale) alike; a public address is the only refusal.
    return not addr.is_global


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    # Core never redirects. Refusing keeps the bearer token from being
    # forwarded to whatever a redirect might point at.
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(req.full_url, code, "redirect refused", headers, fp)


class ZiondataClient:
    def __init__(
        self,
        base_url: str | None = None,
        *,
        token: str | None = None,
        timeout_s: float = 5.0,
        cache_dir: str | Path | None = None,
        opener=None,
        now=None,
        allow_insecure_http: bool = False,
    ):
        self.base_url = (base_url or os.getenv("ZIONDATA_CORE_URL") or DEFAULT_BASE_URL).rstrip("/")
        parsed = urllib.parse.urlparse(self.base_url)
        try:
            port = parsed.port
        except ValueError:
            port = -1
        if (
            parsed.scheme not in ("http", "https")
            or not parsed.hostname
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
            or port == -1
        ):
            raise ValueError(f"base_url must be http(s)://host[:port][/prefix], got {self.base_url!r}")
        if parsed.scheme == "http" and not allow_insecure_http and not _host_is_private(parsed.hostname):
            raise ValueError(
                f"refusing plain http to non-private host {parsed.hostname!r}: "
                "the bearer token would cross a public network in cleartext; "
                "use https, or allow_insecure_http=True if you really mean it"
            )
        # Token from the environment by default; never logged, never cached.
        self._token = token if token is not None else os.getenv("ZION_API_TOKEN") or None
        if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) or not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("timeout_s must be positive and finite")
        self.timeout_s = timeout_s
        if cache_dir is None:
            cache_dir = os.getenv("ZIONDATA_CLIENT_CACHE_DIR") or None
        self.cache_dir = Path(cache_dir) if cache_dir else None
        # ProxyHandler({}) first: build_opener would otherwise add one
        # that honours http_proxy/https_proxy from the environment.
        self._opener = opener or urllib.request.build_opener(
            urllib.request.ProxyHandler({}), _NoRedirect()
        )
        self._now = now or (lambda: datetime.now(timezone.utc))
        self._memory: dict[str, dict] = {}
        self._lock = threading.Lock()

    # -- public API -----------------------------------------------------

    def get(
        self,
        path: str,
        *,
        params: dict | None = None,
        timeout_s: float | None = None,
        use_cache: bool = True,
        stale_after_s: float | None = None,
    ) -> ClientResult:
        """GET a ``/v1/...`` path, falling back to last-good on outage.

        ``stale_after_s`` is how old the data (source age and cache age,
        whichever is older) may be before a fallback copy reports
        ``stale`` instead of ``late``; the default depends on the route
        (see ``ROUTE_STALE_AFTER_S``; /v1/status is 600s).
        """
        if not path.startswith("/v1/") or ".." in path.split("/"):
            raise ValueError(f"path must be a /v1/... route, got {path!r}")
        timeout = self.timeout_s if timeout_s is None else timeout_s
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout_s must be positive and finite")
        if stale_after_s is None:
            stale_after_s = next(
                (limit for prefix, limit in ROUTE_STALE_AFTER_S if path.startswith(prefix)),
                DEFAULT_STALE_AFTER_S,
            )
        if isinstance(stale_after_s, bool) or not isinstance(stale_after_s, (int, float)) or not math.isfinite(stale_after_s) or stale_after_s <= 0:
            raise ValueError("stale_after_s must be positive and finite")
        query = urllib.parse.urlencode(sorted((params or {}).items()))
        url = self.base_url + path + (f"?{query}" if query else "")
        cache_key = hashlib.sha256(url.encode()).hexdigest()
        try:
            payload, http_status = self._fetch(url, timeout)
        except ZiondataError:
            raise  # 4xx: a bug to fix, not an outage to paper over
        except Exception as exc:  # network, timeout, 5xx, garbage body
            if use_cache:
                cached = self._load_last_good(cache_key)
                if cached is not None:
                    return self._from_cache(cached, exc, stale_after_s)
            raise ZiondataUnavailable(f"ziondata-core unreachable: {exc}") from exc
        result = self._from_live(payload, http_status)
        if use_cache:
            self._store_last_good(cache_key, payload)
        return result

    def status(self, **kwargs) -> ClientResult:
        return self.get("/v1/status", **kwargs)

    def sites(self, **kwargs) -> ClientResult:
        return self.get("/v1/sites", **kwargs)

    def towns(self, *, q: str | None = None, limit: int | None = None, **kwargs) -> ClientResult:
        params = {}
        if q:
            params["q"] = q
        if limit is not None:
            params["limit"] = limit
        return self.get("/v1/towns", params=params or None, **kwargs)

    def town(self, osm_id: int, *, include_boundary: bool = False,
             simplify: float | None = None, **kwargs) -> ClientResult:
        # simplify=None: server default (0.001 with a boundary); 0 = exact.
        params = {}
        if include_boundary:
            params["include_boundary"] = "true"
        if simplify is not None:
            params["simplify"] = simplify
        return self.get(f"/v1/towns/{int(osm_id)}", params=params or None, **kwargs)

    def geojson(self, layer: str, *, bbox: str | None = None,
                simplify: float | None = None, **kwargs) -> ClientResult:
        # simplify=None: server default (cities 0.001, neighbourhoods
        # 0.0001); pass simplify=0 for exact geometry. The answer is a
        # FeatureCollection with meta and no duplicated `data` copy;
        # result.data is its features list.
        params = {}
        if bbox:
            params["bbox"] = bbox
        if simplify is not None:
            params["simplify"] = simplify
        return self.get(f"/v1/osm/geojson/{urllib.parse.quote(layer, safe='')}",
                        params=params or None, **kwargs)

    def supermarket_chains(self, *, live_only: bool = False,
                           real_only: bool = True, **kwargs) -> ClientResult:
        params = {}
        if live_only:
            params["live_only"] = "true"
        if not real_only:
            params["real_only"] = "false"
        return self.get("/v1/supermarkets/chains", params=params or None, **kwargs)

    def supermarket_stores(self, *, chain_id: str | None = None,
                           brand: str | None = None, city: str | None = None,
                           q: str | None = None, live_only: bool = True,
                           real_only: bool = True,
                           limit: int | None = None, offset: int | None = None,
                           **kwargs) -> ClientResult:
        params = {}
        for key, value in (("chain_id", chain_id), ("brand", brand),
                           ("city", city), ("q", q)):
            if value:
                params[key] = value
        if not live_only:
            params["live_only"] = "false"
        if not real_only:
            params["real_only"] = "false"
        if limit is not None:
            params["limit"] = limit
        if offset is not None:
            params["offset"] = offset
        return self.get("/v1/supermarkets/stores", params=params or None, **kwargs)

    def supermarket_prices(self, barcodes, *, store_id: str | None = None,
                           chain_id: str | None = None, live_only: bool = True,
                           include_outliers: bool = False,
                           limit: int | None = None, **kwargs) -> ClientResult:
        """Latest prices for needed barcodes (ints or digit strings)."""
        values = [str(bc).strip() for bc in barcodes]
        if not values or any(not v.isdigit() for v in values):
            raise ValueError("barcodes must be a non-empty iterable of barcodes")
        params = {"barcodes": ",".join(values)}
        if store_id:
            params["store_id"] = store_id
        if chain_id:
            params["chain_id"] = chain_id
        if not live_only:
            params["live_only"] = "false"
        if include_outliers:
            params["include_outliers"] = "true"
        if limit is not None:
            params["limit"] = limit
        return self.get("/v1/supermarkets/prices", params=params, **kwargs)


    def bus_positions(self, *, lookback_min: int = 10, bbox=None,
                      line_ref: int | None = None, **kwargs) -> ClientResult:
        """Latest bus positions. ``bbox`` is (min_lat, max_lat, min_lon, max_lon)."""
        if isinstance(lookback_min, bool) or not isinstance(lookback_min, int) \
                or not 1 <= lookback_min <= 30:
            raise ValueError("lookback_min must be an integer 1..30")
        params = {"lookback_min": lookback_min}
        if bbox is not None:
            try:
                min_lat, max_lat, min_lon, max_lon = (float(v) for v in bbox)
            except (TypeError, ValueError):
                raise ValueError(
                    "bbox must be (min_lat, max_lat, min_lon, max_lon)") from None
            if not (min_lat < max_lat and min_lon < max_lon):
                raise ValueError("bbox mins must be below maxes")
            params.update(min_lat=min_lat, max_lat=max_lat,
                          min_lon=min_lon, max_lon=max_lon)
        if line_ref is not None:
            params["line_ref"] = int(line_ref)
        return self.get("/v1/buses/positions", params=params, **kwargs)

    def bus_arrivals(self, stop_id, *, lines=None, **kwargs) -> ClientResult:
        """Live/scheduled arrivals for one stop (GET /v1/buses/arrivals).

        ``stop_id`` only -- never user GPS; nearby-stop selection stays
        on the device/app. Each arrival carries ``basis``
        (live_prediction|estimated|scheduled); attribution credit for
        Benjamin-basis arrivals is in ``result.data["attribution"]``
        and must render wherever those arrivals do.
        """
        stop = str(stop_id).strip() if stop_id is not None else ""
        if not stop:
            raise ValueError("stop_id must be a non-empty stop id")
        params = {"stop": stop}
        if lines is not None:
            refs = [int(v) for v in lines]
            if refs:
                params["lines"] = ",".join(str(v) for v in refs)
        return self.get("/v1/buses/arrivals", params=params, **kwargs)

    def aircraft_live(self, *, israeli_only: bool = False, bbox=None,
                      **kwargs) -> ClientResult:
        """Latest adsb.lol aircraft snapshot. ``bbox`` is
        (min_lat, max_lat, min_lon, max_lon). Live cell only: OpenSky
        world rows are not published by core (licence unverified)."""
        params = {}
        if israeli_only:
            params["israeli_only"] = "true"
        if bbox is not None:
            try:
                min_lat, max_lat, min_lon, max_lon = (float(v) for v in bbox)
            except (TypeError, ValueError):
                raise ValueError(
                    "bbox must be (min_lat, max_lat, min_lon, max_lon)") from None
            if not (min_lat < max_lat and min_lon < max_lon):
                raise ValueError("bbox mins must be below maxes")
            params.update(min_lat=min_lat, max_lat=max_lat,
                          min_lon=min_lon, max_lon=max_lon)
        return self.get("/v1/aircraft/live", params=params or None, **kwargs)

    def aircraft_world(self, **kwargs) -> ClientResult:
        """OpenSky world metadata only; core publishes no OpenSky rows
        until the licence terms are verified (meta says so)."""
        return self.get("/v1/aircraft/world", **kwargs)

    def property_summaries(self, *, kind: str = "settlement",
                           market: str = "buy", rooms: str = "all",
                           q: str | None = None, limit: int | None = None,
                           offset: int | None = None, **kwargs) -> ClientResult:
        """Nadlan summary aggregates, one row per place. Raw deals are
        not in core."""
        if kind not in ("settlement", "neighborhood"):
            raise ValueError("kind must be settlement or neighborhood")
        if market not in ("buy", "rent"):
            raise ValueError("market must be buy or rent")
        if str(rooms) not in ("all", "3", "4", "5"):
            raise ValueError("rooms must be all, 3, 4 or 5")
        params = {"kind": kind, "market": market, "rooms": str(rooms)}
        if q:
            params["q"] = q
        if limit is not None:
            params["limit"] = limit
        if offset is not None:
            params["offset"] = offset
        return self.get("/v1/property/summaries", params=params, **kwargs)

    def property_series(self, *, kind: str, place_id: int,
                        market: str = "buy", rooms: str = "all",
                        **kwargs) -> ClientResult:
        """Monthly price series for one place from the aggregates."""
        if kind not in ("settlement", "neighborhood"):
            raise ValueError("kind must be settlement or neighborhood")
        if market not in ("buy", "rent"):
            raise ValueError("market must be buy or rent")
        if str(rooms) not in ("all", "3", "4", "5"):
            raise ValueError("rooms must be all, 3, 4 or 5")
        return self.get("/v1/property/series",
                        params={"kind": kind, "id": int(place_id),
                                "market": market, "rooms": str(rooms)},
                        **kwargs)

    # -- live fetch ------------------------------------------------------

    def _fetch(self, url: str, timeout: float) -> tuple[dict, int]:
        headers = {"Accept": "application/json", "User-Agent": "ziondata-client/1"}
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        request = urllib.request.Request(url, headers=headers, method="GET")
        try:
            with self._opener.open(request, timeout=timeout) as response:
                body, http_status = response.read(), response.status
        except urllib.error.HTTPError as exc:
            detail = self._error_detail(exc)
            if 400 <= exc.code < 500:
                raise ZiondataError(
                    f"ziondata-core returned {exc.code} ({detail})",
                    http_status=exc.code,
                    code=detail,
                ) from exc
            raise ConnectionError(f"ziondata-core returned {exc.code} ({detail})") from exc
        try:
            payload = json.loads(body)
        except (TypeError, ValueError) as exc:
            raise ConnectionError("ziondata-core returned a non-JSON body") from exc
        if not isinstance(payload, dict):
            raise ConnectionError("ziondata-core returned a non-object JSON body")
        return payload, http_status

    @staticmethod
    def _error_detail(exc: urllib.error.HTTPError) -> str:
        try:
            body = json.loads(exc.read())
            return str(body.get("error") or exc.reason)
        except Exception:
            return str(exc.reason)

    # -- result shaping --------------------------------------------------

    def _meta_of(self, payload: dict, *, fetched_at: datetime) -> dict:
        meta = _valid_meta(payload)
        if meta is None:
            # No envelope, or a half-formed one: provenance is unknown,
            # and unknown is partial information, never fresh.
            return {
                "source": self.base_url,
                "source_time": None,
                "fetched_at": fetched_at.isoformat(timespec="seconds"),
                "published_at": fetched_at.isoformat(timespec="seconds"),
                "status": "partial",
                "reason": "core response had no complete meta envelope; provenance unknown",
                "coverage": {},
            }
        meta = copy.deepcopy(meta)
        # Unknown age is never fresh, and a source_time implausibly far
        # in the future makes the age untrustworthy: downgrade whatever
        # the payload claimed, live or from cache.
        source_time = _parse_time(meta["source_time"])
        note = None
        if source_time is None and meta["status"] == "fresh":
            note = "source_time is unknown, so the age is unknown"
        elif source_time is not None:
            ahead_s = (source_time - self._now()).total_seconds()
            if ahead_s > MAX_CLOCK_SKEW_S and meta["status"] in ("fresh", "late", "partial"):
                note = (
                    f"source_time is {round(ahead_s)}s in the future, beyond the "
                    f"{MAX_CLOCK_SKEW_S}s clock-skew bound; age untrustworthy"
                )
        if note is not None:
            meta["status"] = "stale"
            meta["reason"] = note if not meta["reason"] else f"{note}; {meta['reason']}"
        return meta

    def _age(self, meta: dict, cached_at: datetime | None) -> float | None:
        """Age of the data: the older of source age and cache age.

        A timestamp within the clock-skew bound in the future counts as
        age 0; beyond it, that clock is untrustworthy and contributes
        no age at all. None when no trustworthy timestamp exists.
        """
        now = self._now()
        ages = []
        for at in (_parse_time(meta.get("source_time")), cached_at):
            if at is None:
                continue
            age = (now - at).total_seconds()
            if age >= -MAX_CLOCK_SKEW_S:
                ages.append(max(age, 0.0))
        return max(ages) if ages else None

    def _from_live(self, payload: dict, http_status: int) -> ClientResult:
        meta = self._meta_of(payload, fetched_at=self._now())
        if _valid_meta(payload) is not None:
            # Sync the payload's own meta with result.meta, as the
            # fallback path does: a live downgrade (unknown/future
            # source_time claimed fresh) must not leave payload["meta"]
            # still claiming fresh. A payload with no complete envelope
            # is returned as-is; only result.meta is synthesized.
            payload["meta"] = meta
        return ClientResult(
            data=_payload_data(payload),
            meta=meta,
            payload=payload,
            from_cache=False,
            age_seconds=self._age(meta, None),
            http_status=http_status,
        )

    def _from_cache(self, cached: dict, exc: Exception, stale_after_s: float) -> ClientResult:
        # Deep copy: the caller may mutate the result, and the stored
        # last-good copy must not change under it. The payload's own
        # meta is the downgraded one, so payload and meta never disagree
        # about freshness.
        payload = copy.deepcopy(cached["payload"])
        cached_at = _parse_time(cached.get("cached_at"))
        meta = self._meta_of(payload, fetched_at=cached_at or self._now())
        payload["meta"] = meta
        cache_age = self._age({"source_time": None}, cached_at)
        age = self._age(meta, cached_at)  # max(source age, cache age)
        # Never stale-as-fresh: a cached copy is at best "late", and
        # "stale" once the data itself is older than the caller allows
        # (or its age is unknown).
        status = meta["status"]
        if status != "failed" and (age is None or age > stale_after_s):
            status = "stale"
        elif status == "fresh":
            status = "late"
        cache_text = f"cached {round(cache_age)}s ago" if cache_age is not None else "cache age unknown"
        age_text = f"data {round(age)}s old" if age is not None else "data age unknown"
        reason = f"served from last-good cache ({cache_text}, {age_text}); live call failed: {exc}"
        if meta["reason"]:
            reason += f"; originally: {meta['reason']}"
        meta["status"] = status
        meta["reason"] = reason
        return ClientResult(
            data=_payload_data(payload),
            meta=meta,
            payload=payload,
            from_cache=True,
            age_seconds=age,
            http_status=None,
            error=str(exc),
        )

    # -- last-good store ---------------------------------------------------

    def _store_last_good(self, cache_key: str, payload: dict) -> None:
        if not _is_last_good(payload):
            return  # incomplete envelope, no data, or failed: never stored
        record = {
            "cached_at": self._now().isoformat(timespec="seconds"),
            "payload": copy.deepcopy(payload),
        }
        with self._lock:
            self._memory[cache_key] = record
        if self.cache_dir is None:
            return
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            target = self.cache_dir / f"{cache_key}.json"
            tmp = target.with_suffix(".tmp")
            tmp.write_text(json.dumps(record))
            tmp.replace(target)  # atomic: a crash never leaves half a payload
        except OSError:
            pass  # the cache is a safety net, not a reason to fail the call

    def _load_last_good(self, cache_key: str) -> dict | None:
        with self._lock:
            record = self._memory.get(cache_key)
        if record is None and self.cache_dir is not None:
            try:
                record = json.loads((self.cache_dir / f"{cache_key}.json").read_text())
            except (OSError, ValueError):
                record = None
            if record is not None and self._record_ok(record):
                with self._lock:
                    self._memory[cache_key] = record
        # Re-validate on the way out too: a copy stored by an older
        # client (or edited on disk) must meet today's bar before it is
        # served as last-good.
        return record if record is not None and self._record_ok(record) else None

    def _record_ok(self, record) -> bool:
        if not isinstance(record, dict) or not _is_last_good(record.get("payload")):
            return False
        cached_at = _parse_time(record.get("cached_at"))
        return cached_at is not None and (cached_at - self._now()).total_seconds() <= MAX_CLOCK_SKEW_S
