"""Live aircraft from ziondata-core, the direct adsb.lol/OpenSky path as safety net (B6).

The sky apps (planes, Sky Radar page + API) read live positions through
sky/adsb.py (paced adsb.lol calls, shared quota file and tiles file) and
the worldwide snapshot through sky/world_feed.py (OpenSky, shared file).
This adapter sits on those seams: it can fetch the same picture from
ziondata-core instead and hand back records in exactly the adsb.lol
shape the apps already consume, so normalising, headline counts and
freshness lines run unchanged and ages come from core's own
``meta.source_time``, never from when core answered.

    ZIONDATA_AIRCRAFT_SOURCE=file    (default) today's path exactly:
                                     direct adsb.lol + OpenSky file;
                                     core is never called.
    ZIONDATA_AIRCRAFT_SOURCE=shadow  serve the legacy path, also fetch
                                     core (throttled) and log how the
                                     two differ.
    ZIONDATA_AIRCRAFT_SOURCE=core    serve core, validated; on any
                                     error, stale/failed/partial meta,
                                     a truncated or out-of-coverage
                                     answer, a cached (last-good) live
                                     answer or an empty answer the
                                     caller falls back to the legacy
                                     path, still under the shared
                                     adsb.lol quota guard. A visitor
                                     never sees an error or stale
                                     positions dressed as fresh because
                                     core is down or behind.

Core routes (B6 contract, confirmed against core PR #11 live):

    GET /v1/aircraft/live[?min_lat=&max_lat=&min_lon=&max_lon=]
        {data: [{hex, flight, reg, type, lat, lon, alt_ft, on_ground,
                 gs_kt, track_deg, baro_rate_fpm, squawk, seen_pos_s,
                 emergency, israeli, israeli_airline}, ...],
         meta: {status, source_time, fetched_at,
                coverage: {returned, matched, truncated,
                           center: [lat, lon], radius_nm, origin, ...}}}
    GET /v1/aircraft/world
        metadata only today: meta status ``partial``, zero rows, until
        the OpenSky licence terms are verified. The adapter therefore
        always rejects it and the apps keep serving their shared
        snapshot file -- that fallback is the designed behaviour, not
        an outage. If core ever publishes rows, they are validated and
        reshaped into the exact snapshot-file document shape here.

Core's live snapshot is one disc (centre/radius in coverage, today
31.5,34.9 / 250 NM, the same cell the flights app asks adsb.lol for);
there is no disc query, only a bbox filter over that snapshot. A
request is therefore only served from core when the requested disc
fits the snapshot disc, allowing a small centre offset
(CENTRE_TOLERANCE_NM: the planes centre sits ~6 NM from core's, so a
thin crescent at the far edge may be missing -- the shadow log shows
the count diff). A wider disc (Sky Radar radius slider past 250 NM)
is rejected and the legacy tile path serves it, exactly as today.

Freshness rules, before a core live answer may replace adsb.lol:

* meta status must not be failed, partial or stale ("late" may serve
  only while source_time is within ZIONDATA_AIRCRAFT_LIVE_MAX_AGE_S,
  default 300 -- today's stale-tile line);
* coverage.truncated must not be set (a capped disc is not the whole
  picture; shadow logs it as status/truncated, never a plain outage);
* the answer must be live, not the client's last-good cache copy
  (use_cache=False, from_cache rejected -- old positions are not a
  fallback, the legacy tiles/last snapshot are);
* at least one usable row inside the requested disc (finite lat/lon,
  non-empty hex, de-duplicated by hex, newest seen_pos wins). Rows
  are filtered client-side to the disc, so a core parameter
  misunderstanding degrades to the legacy fallback, never wrong-area
  aircraft. An empty 250 NM disc over Israel is a broken collector,
  not an empty sky.

Out of scope in every mode, unchanged: the military layer
(adsb.military(), still spends adsb.lol quota in core mode), adsbdb
routes, the Israeli registry files, IAA schedules and the planes
landing log.

Core is reached only through the vendored client
(shared/ziondata_client.py). Env: ZIONDATA_CORE_URL, ZION_API_TOKEN,
ZIONDATA_AIRCRAFT_TIMEOUT_S (default 4 live / 10 world),
ZIONDATA_AIRCRAFT_SHADOW_INTERVAL_S (default 60; 0 compares on every
fetch), ZIONDATA_AIRCRAFT_LIVE_MAX_AGE_S (default 300). After a core
failure the adapter skips that route for a backoff (30 s live, 60 s
world, tracked separately so the permanently-partial world route can
never block live) so a core outage adds one timeout, not one per
refresh; the legacy path serves meanwhile.
"""

from __future__ import annotations

import logging
import math
import os
import statistics
import threading
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

try:  # imported as shared.aircraft (the normal route)
    from shared.ziondata_client import ZiondataClient
except ImportError:  # shared/ itself on sys.path
    from ziondata_client import ZiondataClient  # type: ignore[no-redef]

log = logging.getLogger(__name__)

MODES = ("file", "shadow", "core")
DEFAULT_TIMEOUT_S = 4.0
WORLD_TIMEOUT_S = 10.0
DEFAULT_SHADOW_INTERVAL_S = 60.0
DEFAULT_LIVE_MAX_AGE_S = 300.0  # core snapshots older than this are rejected by default
WORLD_MAX_AGE_S = 1800.0  # 15 min cadence + one missed cycle
WORLD_CACHE_TTL_S = 300.0  # a validated world doc is reused this long
LIVE_RETRY_S = 30.0
WORLD_RETRY_S = 60.0
FUTURE_GRACE_S = 120.0
# How far the requested centre may sit from core's snapshot centre
# while still serving from core (planes is ~6 NM off). The uncovered
# crescent is at most this deep at the disc edge; wider offsets or
# radii fall back to the legacy tiles.
CENTRE_TOLERANCE_NM = 10.0
WORLD_FIELDS = ["hex", "flight", "lat", "lon", "alt_baro", "gs", "track", "country"]


class AircraftValidationError(ValueError):
    """A core answer that must not replace the legacy answer.

    Carries the meta status / coverage.truncated that caused the
    rejection when known, so the shadow log can show e.g.
    ``status=partial truncated=False`` (the world route today) instead
    of a bare failure.
    """

    def __init__(
        self,
        message: str,
        *,
        status: Any = None,
        truncated: bool | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.truncated = truncated


@dataclass
class CoreLive:
    """Validated core rows in adsb.lol shape, plus provenance."""

    records: list[dict]  # adsb.lol-shaped dicts
    source_time: float  # epoch seconds, core's own snapshot time
    meta: dict
    coverage: dict = field(default_factory=dict)
    median_seen_pos_s: float | None = None


@dataclass
class CoreWorld:
    """Validated core world snapshot in the snapshot-file shape."""

    doc: dict  # exact world_aircraft.json shape
    records: list[dict]  # adsb.lol field names, as world_feed.load()
    fetched_at: str  # UTC ISO, core's source_time
    meta: dict


def source_mode(environ: dict | None = None) -> str:
    """The configured source; anything unknown reads as ``file`` (fail safe)."""
    raw = (environ if environ is not None else os.environ).get("ZIONDATA_AIRCRAFT_SOURCE", "file")
    mode = str(raw).strip().lower()
    return mode if mode in MODES else "file"


def _env_float(environ: dict, name: str, default: float, *, allow_zero: bool = False) -> float:
    try:
        value = float(environ.get(name, ""))
    except (TypeError, ValueError):
        return default
    if not math.isfinite(value) or value < 0 or (value == 0 and not allow_zero):
        return default
    return value


def _parse_time(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed.astimezone(UTC) if parsed.tzinfo else None


def _finite(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _distance_nm(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    h = (
        math.sin((p2 - p1) / 2) ** 2
        + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    )
    return 2 * 3440.065 * math.asin(math.sqrt(min(1.0, h)))


# -- failure backoff + shadow throttle + world cache (process-local) -------

_lock = threading.Lock()
_backoff_until: dict[str, float] = {}
_shadow_seen: dict[tuple, float] = {}
_world_cache: tuple[float, CoreWorld] | None = None  # (monotonic at, doc)


def _reset_state() -> None:
    """Forget backoff/throttle/cache state. For tests."""
    global _world_cache
    with _lock:
        _backoff_until.clear()
        _shadow_seen.clear()
        _world_cache = None


def _note_failure(route: str, retry_s: float) -> None:
    with _lock:
        _backoff_until[route] = time.monotonic() + retry_s


def _note_success(route: str) -> None:
    with _lock:
        _backoff_until.pop(route, None)


def _in_backoff(route: str) -> bool:
    with _lock:
        return time.monotonic() < _backoff_until.get(route, 0.0)


def world_cache_fresh() -> bool:
    """A validated core world doc is cached and young.

    sky/world_feed.refresh_in_background() uses this to skip the
    OpenSky fetch in core mode once core is actually serving rows;
    while core's world route is partial there is never a cache entry
    and the legacy refresh runs exactly as today.
    """
    with _lock:
        return _world_cache is not None and time.monotonic() - _world_cache[0] < WORLD_CACHE_TTL_S


# -- meta / row validation ---------------------------------------------------


def _coverage(meta: dict, payload: dict) -> tuple[dict, bool]:
    coverage: dict = {}
    for source in (payload.get("coverage"), meta.get("coverage")):
        if isinstance(source, dict):
            coverage.update(source)
    truncated = bool(coverage.get("truncated") or payload.get("truncated"))
    return coverage, truncated


def _check_meta(
    result: Any,
    payload: dict,
    *,
    now: datetime,
    max_age_s: float,
    allow_cache: bool,
) -> tuple[dict, dict, datetime]:
    """(meta, coverage, source_time) or raise AircraftValidationError."""
    if getattr(result, "from_cache", False) and not allow_cache:
        raise AircraftValidationError("core answer came from the last-good cache")
    meta = getattr(result, "meta", None) or payload.get("meta") or {}
    if not isinstance(meta, dict):
        raise AircraftValidationError("core meta is not an object")
    coverage, truncated = _coverage(meta, payload)
    status = meta.get("status")
    if status in ("failed", "partial", "stale"):
        raise AircraftValidationError(
            f"core meta status is {status} (coverage.truncated={truncated})",
            status=status,
            truncated=truncated,
        )
    if truncated:
        raise AircraftValidationError(
            "core answer is truncated (coverage.truncated=True)",
            status=status,
            truncated=True,
        )
    source_time = _parse_time(meta.get("source_time"))
    if source_time is None:
        raise AircraftValidationError(
            "core meta has no source_time; age unknown", status=status, truncated=truncated
        )
    age_s = (now - source_time).total_seconds()
    if age_s > max_age_s:
        raise AircraftValidationError(
            f"core source_time is {age_s:.0f}s old, over the {max_age_s:.0f}s limit",
            status=status,
            truncated=truncated,
        )
    if age_s < -FUTURE_GRACE_S:
        raise AircraftValidationError(
            "core source_time is in the future", status=status, truncated=truncated
        )
    return meta, coverage, source_time


def _adsb_record(row: dict) -> dict | None:
    """One core live row as an adsb.lol record, or None if unusable."""
    lat, lon = _finite(row.get("lat")), _finite(row.get("lon"))
    hex_id = str(row.get("hex") or "").strip().lower()
    if lat is None or lon is None or not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return None
    if not hex_id:
        return None
    if row.get("on_ground"):
        alt_baro: float | str | None = "ground"
    else:
        alt_baro = _finite(row.get("alt_ft"))
    seen_pos = _finite(row.get("seen_pos_s"))
    emergency = row.get("emergency")
    return {
        "hex": hex_id,
        "flight": str(row.get("flight") or "").strip(),
        "r": str(row.get("reg") or "").strip(),
        "t": str(row.get("type") or "").strip(),
        "lat": lat,
        "lon": lon,
        "alt_baro": alt_baro,
        "gs": _finite(row.get("gs_kt")),
        "track": _finite(row.get("track_deg")),
        "baro_rate": _finite(row.get("baro_rate_fpm")),
        "squawk": str(row["squawk"]) if row.get("squawk") not in (None, "") else None,
        "seen_pos": seen_pos,
        "seen": seen_pos,
        # adsb.lol sends "none"/a category string; core sends a bool.
        "emergency": "general" if emergency is True else "none",
    }


# -- live --------------------------------------------------------------------


def fetch_live(
    lat: float,
    lon: float,
    radius_nm: float,
    *,
    client: Any = None,
    now: datetime | None = None,
    environ: dict | None = None,
    force: bool = False,
) -> CoreLive:
    """Core live aircraft for a disc, validated, in adsb.lol shape.

    Raises on any failure, stale/failed/partial meta, truncated or
    out-of-coverage answer, cached answer or empty result; the caller
    serves the legacy path instead. ``force`` skips the failure
    backoff (shadow compare probes on its own slower cadence).
    """
    env = environ if environ is not None else os.environ
    if not force and _in_backoff("live"):
        raise AircraftValidationError("core in failure backoff; serving legacy")
    now = now or datetime.now(UTC)
    if now.tzinfo is None:
        now = now.replace(tzinfo=UTC)
    timeout_s = _env_float(env, "ZIONDATA_AIRCRAFT_TIMEOUT_S", DEFAULT_TIMEOUT_S)
    max_age_s = _env_float(env, "ZIONDATA_AIRCRAFT_LIVE_MAX_AGE_S", DEFAULT_LIVE_MAX_AGE_S)
    # Bbox around the disc: core filters its snapshot by box, we then
    # filter to the disc itself, so corners never leak in.
    d_lat = radius_nm / 60.0
    d_lon = radius_nm / (60.0 * max(0.2, math.cos(math.radians(lat))))
    params = {
        "min_lat": round(lat - d_lat, 4),
        "max_lat": round(lat + d_lat, 4),
        "min_lon": round(lon - d_lon, 4),
        "max_lon": round(lon + d_lon, 4),
    }
    try:
        client = client or ZiondataClient(timeout_s=timeout_s)
        result = client.get(
            "/v1/aircraft/live",
            params=params,
            timeout_s=timeout_s,
            use_cache=False,  # never serve cached positions; legacy is the fallback
            stale_after_s=max_age_s,
        )
        payload = getattr(result, "payload", result)
        if not isinstance(payload, dict):
            raise AircraftValidationError("core answer is not an object")
        meta, coverage, source_time = _check_meta(
            result, payload, now=now, max_age_s=max_age_s, allow_cache=False
        )
        # Coverage: the requested disc must fit core's snapshot disc
        # (small centre offset allowed, see CENTRE_TOLERANCE_NM).
        centre = coverage.get("center")
        snap_radius = _finite(coverage.get("radius_nm"))
        if (
            not isinstance(centre, (list, tuple))
            or len(centre) != 2
            or _finite(centre[0]) is None
            or _finite(centre[1]) is None
            or snap_radius is None
        ):
            raise AircraftValidationError(
                "core coverage has no snapshot centre/radius; coverage unproven",
                status=meta.get("status"),
                truncated=False,
            )
        offset = _distance_nm(lat, lon, float(centre[0]), float(centre[1]))
        # Radius may not exceed the snapshot at all; the tolerance is
        # only for centre offset (planes), whose uncovered crescent is
        # at most CENTRE_TOLERANCE_NM deep at the far edge.
        if radius_nm > snap_radius or offset > CENTRE_TOLERANCE_NM:
            raise AircraftValidationError(
                f"requested disc ({radius_nm:.0f} NM, centre {offset:.0f} NM off) "
                f"exceeds core snapshot ({snap_radius:.0f} NM); serving legacy tiles",
                status=meta.get("status"),
                truncated=False,
            )
        rows = payload.get("data")
        if not isinstance(rows, list):
            raise AircraftValidationError("core answer has no data list")
        by_hex: dict[str, dict] = {}
        for row in rows:
            if not isinstance(row, dict):
                continue
            record = _adsb_record(row)
            if record is None:
                continue
            if _distance_nm(lat, lon, record["lat"], record["lon"]) > radius_nm:
                continue
            seen = record["seen_pos"]
            have = by_hex.get(record["hex"])
            if have is None or (
                seen is not None and (have["seen_pos"] is None or seen < have["seen_pos"])
            ):
                by_hex[record["hex"]] = record
        records = list(by_hex.values())
        if not records:
            raise AircraftValidationError("core answer is empty inside the disc")
    except Exception:
        _note_failure("live", LIVE_RETRY_S)
        raise
    _note_success("live")
    seen_values = [r["seen_pos"] for r in records if r["seen_pos"] is not None]
    return CoreLive(
        records=records,
        source_time=source_time.timestamp(),
        meta=meta,
        coverage=coverage,
        median_seen_pos_s=float(statistics.median(seen_values)) if seen_values else None,
    )


# -- world -------------------------------------------------------------------


def _world_row(row: Any) -> list | None:
    """One core world row as a compact snapshot-file row, or None.

    Accepts the compact list form (WORLD_FIELDS order) and dict rows
    in either adsb.lol names or core live names. Anything else is
    unrecognised and drops the row; if that guts the answer the
    caller rejects it whole rather than serving a partial world.
    """
    if isinstance(row, (list, tuple)):
        if len(row) < len(WORLD_FIELDS):
            return None
        hex_id, flight, lat, lon, alt, gs, track, country = row[: len(WORLD_FIELDS)]
        lat_f, lon_f = _finite(lat), _finite(lon)
        if lat_f is None or lon_f is None or not str(hex_id or "").strip():
            return None
        return [
            str(hex_id).strip().lower(),
            str(flight or "").strip(),
            round(lat_f, 4),
            round(lon_f, 4),
            alt if alt == "ground" else _finite(alt),
            _finite(gs),
            _finite(track),
            str(country or ""),
        ]
    if isinstance(row, dict):
        lat_f, lon_f = _finite(row.get("lat")), _finite(row.get("lon"))
        hex_id = str(row.get("hex") or "").strip().lower()
        if lat_f is None or lon_f is None or not hex_id:
            return None
        if row.get("on_ground") or row.get("alt_baro") == "ground":
            alt: float | str | None = "ground"
        elif row.get("alt_baro") is not None:
            alt = _finite(row.get("alt_baro"))
        else:
            alt = _finite(row.get("alt_ft"))
        return [
            hex_id,
            str(row.get("flight") or "").strip(),
            round(lat_f, 4),
            round(lon_f, 4),
            alt,
            _finite(row.get("gs") if row.get("gs") is not None else row.get("gs_kt")),
            _finite(row.get("track") if row.get("track") is not None else row.get("track_deg")),
            str(row.get("country") or ""),
        ]
    return None


def fetch_world(
    *,
    client: Any = None,
    now: datetime | None = None,
    environ: dict | None = None,
    force: bool = False,
) -> CoreWorld:
    """Core world snapshot, validated, in the snapshot-file shape.

    Raises today on every call: core's world route is metadata-only
    (meta partial, zero rows) until the OpenSky licence is verified,
    so callers keep serving the shared snapshot file. A validated
    answer is cached for WORLD_CACHE_TTL_S; the last-good client copy
    may serve (slow data) only while it is not stale by source_time.
    """
    global _world_cache
    env = environ if environ is not None else os.environ
    now = now or datetime.now(UTC)
    if now.tzinfo is None:
        now = now.replace(tzinfo=UTC)
    if not force:
        with _lock:
            cached = _world_cache
        if cached is not None and time.monotonic() - cached[0] < WORLD_CACHE_TTL_S:
            return cached[1]
        if _in_backoff("world"):
            raise AircraftValidationError("core world in failure backoff; serving file")
    timeout_s = _env_float(env, "ZIONDATA_AIRCRAFT_TIMEOUT_S", WORLD_TIMEOUT_S)
    try:
        client = client or ZiondataClient(timeout_s=timeout_s)
        result = client.get(
            "/v1/aircraft/world",
            timeout_s=timeout_s,
            use_cache=True,
            stale_after_s=WORLD_MAX_AGE_S,
        )
        payload = getattr(result, "payload", result)
        if not isinstance(payload, dict):
            raise AircraftValidationError("core answer is not an object")
        meta, _coverage_map, source_time = _check_meta(
            result, payload, now=now, max_age_s=WORLD_MAX_AGE_S, allow_cache=True
        )
        rows = payload.get("data")
        if not isinstance(rows, list) or not rows:
            raise AircraftValidationError(
                "core world answer has no rows (metadata only?)",
                status=meta.get("status"),
                truncated=False,
            )
        compact = [r for r in (_world_row(row) for row in rows) if r is not None]
        if len(compact) < 1000 or len(compact) < 0.9 * len(rows):
            raise AircraftValidationError(
                f"core world answer gutted: {len(compact)} usable of {len(rows)} rows",
                status=meta.get("status"),
                truncated=False,
            )
        fetched_at = source_time.isoformat(timespec="seconds")
        doc = {
            # Attribution stays the snapshot's own: core's world feed
            # is OpenSky or it does not serve here at all (meta check
            # above plus the licence gate on core's side).
            "source": "OpenSky Network",
            "fetched_at": fetched_at,
            "feed_time": int(source_time.timestamp()),
            "fields": list(WORLD_FIELDS),
            "aircraft": compact,
        }
        world = CoreWorld(
            doc=doc,
            records=[dict(zip(WORLD_FIELDS, row, strict=False)) for row in compact],
            fetched_at=fetched_at,
            meta=meta,
        )
    except Exception:
        _note_failure("world", WORLD_RETRY_S)
        raise
    _note_success("world")
    with _lock:
        _world_cache = (time.monotonic(), world)
    return world


# -- shadow compare ------------------------------------------------------------


def _shadow_due(key: tuple, environ: dict) -> bool:
    interval = _env_float(
        environ, "ZIONDATA_AIRCRAFT_SHADOW_INTERVAL_S", DEFAULT_SHADOW_INTERVAL_S, allow_zero=True
    )
    with _lock:
        last = _shadow_seen.get(key)
        if interval > 0 and last is not None and time.monotonic() - last < interval:
            return False
        _shadow_seen[key] = time.monotonic()
    return True


def _hexes(records: list[dict] | None) -> set[str]:
    return {str(r.get("hex") or "").lower() for r in records or [] if r.get("hex")}


def _overlap_pct(a: set[str], b: set[str]) -> str:
    if not a and not b:
        return "n/a"
    return f"{100.0 * len(a & b) / max(1, len(a | b)):.0f}%"


def shadow_compare_live(
    lat: float,
    lon: float,
    radius_nm: float,
    legacy_records: list[dict] | None,
    *,
    client: Any = None,
    now: datetime | None = None,
    environ: dict | None = None,
) -> None:
    """Fetch core alongside a served legacy answer and log the diff.

    Never raises and never changes what is served. Legacy is
    tile-stitched (oldest tile may be minutes old), so judge core on
    hex overlap and source_time age, not exact equality.
    """
    env = environ if environ is not None else os.environ
    if not _shadow_due(("live", round(lat, 2), round(lon, 2), int(radius_nm)), env):
        return
    legacy_hexes = _hexes(legacy_records)
    try:
        core = fetch_live(lat, lon, radius_nm, client=client, now=now, environ=env, force=True)
    except Exception as exc:  # shadow must never break the page
        log.info(
            "aircraft shadow: core unavailable (%s) status=%s truncated=%s; "
            "legacy served (disc=%sNM rows=%s)",
            exc,
            getattr(exc, "status", None) or "n/a",
            getattr(exc, "truncated", None),
            int(radius_nm),
            len(legacy_records or []),
        )
        return
    core_hexes = _hexes(core.records)
    age_s = (now or datetime.now(UTC)).timestamp() - core.source_time
    log.info(
        "aircraft shadow: disc=%sNM legacy rows=%s | core rows=%s "
        "source_age_s=%.0f median_seen_pos_s=%s status=%s | hex overlap=%s "
        "only_legacy=%s only_core=%s",
        int(radius_nm),
        len(legacy_records or []),
        len(core.records),
        age_s,
        _fmt(core.median_seen_pos_s),
        core.meta.get("status"),
        _overlap_pct(legacy_hexes, core_hexes),
        len(legacy_hexes - core_hexes),
        len(core_hexes - legacy_hexes),
    )


def shadow_compare_world(
    legacy_records: list[dict] | None,
    legacy_fetched_at: str | None,
    *,
    client: Any = None,
    now: datetime | None = None,
    environ: dict | None = None,
) -> None:
    """Fetch core world alongside the served snapshot file and log the diff.

    Never raises. Today this always logs core as partial/metadata-only
    with the file served -- that line is the proof the fallback works.
    """
    env = environ if environ is not None else os.environ
    if not _shadow_due(("world",), env):
        return
    try:
        core = fetch_world(client=client, now=now, environ=env, force=True)
    except Exception as exc:  # shadow must never break the page
        log.info(
            "world shadow: core unavailable (%s) status=%s truncated=%s; "
            "file served (rows=%s fetched_at=%s)",
            exc,
            getattr(exc, "status", None) or "n/a",
            getattr(exc, "truncated", None),
            len(legacy_records or []),
            legacy_fetched_at,
        )
        return
    log.info(
        "world shadow: file rows=%s fetched_at=%s | core rows=%s fetched_at=%s "
        "status=%s | hex overlap=%s",
        len(legacy_records or []),
        legacy_fetched_at,
        len(core.records),
        core.fetched_at,
        core.meta.get("status"),
        _overlap_pct(_hexes(legacy_records), _hexes(core.records)),
    )


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0f}"
