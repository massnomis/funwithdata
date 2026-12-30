"""Live bus positions from ziondata-core, Stride as safety net (B5/B7).

The buses app (apps/buses) and Bus Map (bus2, live code in the private
bus-map-prototype repo, importing this package via PYTHONPATH) read SIRI
vehicle locations from the Stride API in ui_components._fetch_live /
fetch_line_pings and normalises them
with data_processor.sanitize_siri + attach_route_info. This adapter sits
on that seam: it can fetch the same window from ziondata-core instead
and hand back records in exactly the Stride shape those two functions
already consume, so every downstream transform (sanitising, route join,
adaptive look-back widening, headline/active counts, freshness line)
runs unchanged and ages are still computed from each ping's own
recorded_at_time, never from when core answered.

    ZIONDATA_BUSES_SOURCE=stride  (default) Stride, exactly as before;
                                  core is never called.
    ZIONDATA_BUSES_SOURCE=shadow  serve Stride, also fetch core (at most
                                  once per shadow interval per query)
                                  and log how the two differ.
    ZIONDATA_BUSES_SOURCE=core    serve core, validated; on any error,
                                  stale/failed/partial meta, a cached
                                  (last-good) answer or an empty answer
                                  the caller falls back to the Stride
                                  path. A visitor never sees an error
                                  or stale positions dressed as fresh
                                  because core is down or behind.

Core route (B5 contract):

    GET /v1/buses/positions?lookback_min=<int>
        [&min_lat=<float>&max_lat=<float>&min_lon=<float>&max_lon=<float>]
        [&line_ref=<int>]
        {data: [{vehicle_id, lat, lon, recorded_at, line_ref,
                 operator_ref, speed, ...vehicle fields}, ...],
         meta: {status, source_time, fetched_at,
                coverage: {median_age_s, newest_age_s, active_5m,
                           truncated}}}

The box is four separate params, all four or none -- there is no
``bbox=`` string param. One line_ref per request (the contract is
singular), so a multi-line
query is one request per line, merged and de-duplicated here. Rows are
also filtered client-side to the requested box, lines and look-back
window: if core ever interprets a parameter differently, the worst
case is an empty answer and the Stride fallback, never wrong-area or
out-of-window buses on the map.

Freshness rules, before a core answer may replace Stride:

* meta status must not be failed, partial or stale ("late" may serve:
  its rows still carry their own recorded_at and the page ages them
  honestly, and the adaptive look-back widens on a stale newest ping
  exactly as it does for Stride);
* the answer must be live, not the client's last-good cache copy
  (use_cache=False, and a from_cache result is rejected outright --
  minutes-old bus positions are not a fallback, Stride is);
* meta.source_time, when present, must not be older than the look-back
  window (plus a small grace): older means core's collector is behind
  the window being asked for, whatever the rows claim;
* at least one usable row must survive validation (finite lat/lon,
  parseable recorded_at not in the future, inside the window/box).

Core marks a capped answer meta status ``partial`` with
coverage.truncated set. Rejecting partial (above) is deliberate: the
caller falls back to Stride rather than serving a cut-off page as the
whole picture. Shadow mode still logs it as ``status=partial
truncated=True``, so a capped core is visible in the compare log and
never reads as a plain outage. If a serving status ever arrives with
coverage.truncated set, the flag is propagated to the caller's
existing "oldest reports cut off" note.

Vehicle fields (all optional, additive): vehicle_plate, vehicle_year,
vehicle_country (Hebrew), vehicle_flag, vehicle_propulsion
("electric" | "diesel" | a raw string | null), vehicle_seats,
vehicle_accessible (true | null), vehicle_urban (bool | null). They
pass through into the records under the same names after defensive
type validation: a bad value becomes None, never a dropped bus or a
crash. Stride-shaped records carry the same keys as None (see
apps/buses sanitize_siri), so downstream code can rely on the keys
existing whichever source served.

Core is reached only through the vendored client
(shared/ziondata_client.py). Env: ZIONDATA_CORE_URL, ZION_API_TOKEN,
ZIONDATA_BUSES_TIMEOUT_S (default 4), ZIONDATA_BUSES_SHADOW_INTERVAL_S
(default 60; 0 compares on every fetch). After a core failure the
adapter skips core for RETRY_S seconds so a core outage adds one
timeout, not one per live refresh; Stride serves meanwhile.
"""

from __future__ import annotations

import logging
import math
import os
import statistics
import threading
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

try:  # imported as shared.buses (the normal route)
    from shared.ziondata_client import ZiondataClient
except ImportError:  # shared/ itself on sys.path
    from ziondata_client import ZiondataClient  # type: ignore[no-redef]

log = logging.getLogger(__name__)

MODES = ("stride", "shadow", "core")
DEFAULT_TIMEOUT_S = 4.0
DEFAULT_SHADOW_INTERVAL_S = 60.0
RETRY_S = 30.0  # after a core failure, do not wait on it again this long
# A ping may be stamped slightly ahead of our clock (sanitize_siri allows
# the same 2 minutes) or land just before the window edge while core was
# answering; neither is staleness.
FUTURE_GRACE_S = 120.0
WINDOW_GRACE_S = 60.0
# How old core data may get before the client's own ageing calls it
# stale. The cache is disabled for this route, so this only documents
# the bound the meta checks below enforce directly.
STALE_AFTER_S = 300.0


class BusesValidationError(ValueError):
    """A core answer that must not replace the Stride answer.

    Carries the meta status / coverage.truncated that caused the
    rejection when known, so the shadow log can show e.g.
    ``status=partial truncated=True`` instead of a bare failure.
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
class CorePositions:
    """Validated core rows in Stride shape, plus provenance."""

    records: list[dict]  # sanitize_siri-shaped dicts
    truncated: bool
    meta: dict
    coverage: dict = field(default_factory=dict)
    vehicle_count: int = 0
    median_age_s: float | None = None  # latest report per vehicle
    newest_age_s: float | None = None


def source_mode(environ: dict | None = None) -> str:
    """The configured source; anything unknown reads as ``stride`` (fail safe)."""
    raw = (environ if environ is not None else os.environ).get("ZIONDATA_BUSES_SOURCE", "stride")
    mode = str(raw).strip().lower()
    return mode if mode in MODES else "stride"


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


# -- failure backoff + shadow throttle (process-local) --------------------

_lock = threading.Lock()
_backoff_until = 0.0
_shadow_seen: dict[tuple, float] = {}


def _reset_state() -> None:
    """Forget backoff/throttle state. For tests."""
    global _backoff_until
    with _lock:
        _backoff_until = 0.0
        _shadow_seen.clear()


def _note_failure() -> None:
    global _backoff_until
    with _lock:
        _backoff_until = time.monotonic() + RETRY_S


def _note_success() -> None:
    global _backoff_until
    with _lock:
        _backoff_until = 0.0


def _in_backoff() -> bool:
    with _lock:
        return time.monotonic() < _backoff_until


# -- vehicle fields ---------------------------------------------------------
# Optional enrichment from core. Same names in and out; anything that
# does not look like the contract type becomes None (unknown), and the
# bus itself is always kept.

VEHICLE_FIELDS = (
    "vehicle_plate",
    "vehicle_year",
    "vehicle_country",
    "vehicle_flag",
    "vehicle_propulsion",
    "vehicle_seats",
    "vehicle_accessible",
    "vehicle_urban",
)


def _vehicle_text(value: Any, max_len: int, *, allow_int: bool = False) -> str | None:
    if isinstance(value, bool):
        return None
    if allow_int and isinstance(value, int):
        value = str(value)
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text or len(text) > max_len or any(ord(c) < 32 for c in text):
        return None
    if "<" in text or ">" in text:
        return None
    return text


def _vehicle_int(value: Any, low: int, high: int) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text.lstrip("-").isdigit():
            return None
        value = int(text)
    if isinstance(value, float):
        if not math.isfinite(value) or value != int(value):
            return None
        value = int(value)
    if not isinstance(value, int):
        return None
    return value if low <= value <= high else None


def _vehicle_bool(value: Any) -> bool | None:
    return value if isinstance(value, bool) else None


def vehicle_fields(row: dict) -> dict:
    """The contract vehicle fields of one core row, validated.

    Bad or missing values are None (unknown); this never raises and
    never decides whether the bus itself is usable.
    """
    propulsion = _vehicle_text(row.get("vehicle_propulsion"), 40)
    if propulsion is not None and propulsion.lower() in ("electric", "diesel"):
        propulsion = propulsion.lower()
    return {
        "vehicle_plate": _vehicle_text(row.get("vehicle_plate"), 32, allow_int=True),
        "vehicle_year": _vehicle_int(row.get("vehicle_year"), 1950, 2100),
        "vehicle_country": _vehicle_text(row.get("vehicle_country"), 80),
        "vehicle_flag": _vehicle_text(row.get("vehicle_flag"), 16),
        "vehicle_propulsion": propulsion,
        "vehicle_seats": _vehicle_int(row.get("vehicle_seats"), 1, 200),
        "vehicle_accessible": _vehicle_bool(row.get("vehicle_accessible")),
        "vehicle_urban": _vehicle_bool(row.get("vehicle_urban")),
    }


# -- row shaping ------------------------------------------------------------


def _stride_record(row: dict) -> dict | None:
    """One core row as a Stride SIRI record, or None if unusable."""
    lat, lon = _finite(row.get("lat")), _finite(row.get("lon"))
    recorded = _parse_time(row.get("recorded_at"))
    if lat is None or lon is None or recorded is None:
        return None
    vehicle = row.get("vehicle_id")
    return {
        "lat": lat,
        "lon": lon,
        "bearing": _finite(row.get("bearing")),
        "velocity": _finite(row.get("speed")),
        "recorded_at_time": recorded.isoformat(),
        "siri_ride__vehicle_ref": None if vehicle is None else str(vehicle),
        "siri_route__line_ref": row.get("line_ref"),
        "siri_route__operator_ref": row.get("operator_ref"),
        # Inferred-ETA inputs (core PR #18): without these the board
        # cannot match a live bus to its scheduled ride. Additive.
        "distance_from_journey_start": _finite(row.get("distance_from_journey_start_m")),
        "siri_ride__scheduled_start_time": row.get("scheduled_start_time"),
        # Vehicle enrichment, same names as the core contract.
        **vehicle_fields(row),
    }


def _ages(records: list[dict], now: datetime) -> tuple[int, float | None, float | None]:
    """(vehicles, median latest-per-vehicle age, newest age) in seconds."""
    latest: dict[str, datetime] = {}
    for record in records:
        recorded = _parse_time(record["recorded_at_time"])
        if recorded is None:
            continue
        vehicle = str(record.get("siri_ride__vehicle_ref") or "?")
        if vehicle not in latest or recorded > latest[vehicle]:
            latest[vehicle] = recorded
    if not latest:
        return 0, None, None
    ages = sorted(max(0.0, (now - t).total_seconds()) for t in latest.values())
    return len(ages), float(statistics.median(ages)), ages[0]


def median_latest_age_s(records: list[dict], now: datetime) -> float | None:
    """Median age of each vehicle's latest report; for shadow compare."""
    return _ages(records, now)[1]


# -- fetching -----------------------------------------------------------------


def _coverage(meta: dict, payload: dict) -> tuple[dict, bool]:
    """(coverage dict, truncated) from meta.coverage / payload.coverage."""
    coverage: dict = {}
    for source in (payload.get("coverage"), meta.get("coverage")):
        if isinstance(source, dict):
            coverage.update(source)
    truncated = bool(coverage.get("truncated") or payload.get("truncated"))
    return coverage, truncated


def _check_meta(result: Any, payload: dict, lookback_min: int, now: datetime) -> dict:
    if getattr(result, "from_cache", False):
        raise BusesValidationError("core answer came from the last-good cache")
    meta = getattr(result, "meta", None) or payload.get("meta") or {}
    if not isinstance(meta, dict):
        raise BusesValidationError("core meta is not an object")
    status = meta.get("status")
    if status in ("failed", "partial", "stale"):
        # partial is how core reports a truncated (capped) answer;
        # keep both on the error so shadow logs show the real cause.
        _cov, truncated = _coverage(meta, payload)
        raise BusesValidationError(
            f"core meta status is {status} (coverage.truncated={truncated})",
            status=status,
            truncated=truncated,
        )
    source_time = _parse_time(meta.get("source_time"))
    if source_time is not None:
        age_s = (now - source_time).total_seconds()
        if age_s > lookback_min * 60 + WINDOW_GRACE_S:
            raise BusesValidationError(
                f"core source_time is {age_s:.0f}s old, behind the {lookback_min} min window"
            )
        if age_s < -FUTURE_GRACE_S:
            raise BusesValidationError("core source_time is in the future")
    return meta


def _fetch_one(
    client: Any,
    *,
    lookback_min: int,
    bbox: tuple[float, float, float, float] | None,
    line_ref: int | None,
    timeout_s: float,
    now: datetime,
) -> tuple[list[dict], bool, dict, dict]:
    params: dict[str, Any] = {"lookback_min": int(lookback_min)}
    if bbox is not None:
        # Core takes the box as four params, all four together;
        # there is no bbox= string param.
        min_lat, max_lat, min_lon, max_lon = bbox
        params.update(
            min_lat=min_lat,
            max_lat=max_lat,
            min_lon=min_lon,
            max_lon=max_lon,
        )
    if line_ref is not None:
        params["line_ref"] = int(line_ref)
    result = client.get(
        "/v1/buses/positions",
        params=params,
        timeout_s=timeout_s,
        use_cache=False,  # never serve cached positions; Stride is the fallback
        stale_after_s=STALE_AFTER_S,
    )
    payload = getattr(result, "payload", result)
    if not isinstance(payload, dict):
        raise BusesValidationError("core answer is not an object")
    meta = _check_meta(result, payload, lookback_min, now)
    rows = payload.get("data")
    if not isinstance(rows, list):
        raise BusesValidationError("core answer has no data list")
    coverage, truncated = _coverage(meta, payload)

    window_start = now - timedelta(minutes=lookback_min, seconds=WINDOW_GRACE_S)
    records = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        record = _stride_record(row)
        if record is None:
            continue
        recorded = _parse_time(record["recorded_at_time"])
        if recorded is None or recorded < window_start:
            continue
        if (recorded - now).total_seconds() > FUTURE_GRACE_S:
            continue
        if bbox is not None and not (
            bbox[0] <= record["lat"] <= bbox[1] and bbox[2] <= record["lon"] <= bbox[3]
        ):
            continue
        if line_ref is not None:
            try:
                if int(record["siri_route__line_ref"]) != int(line_ref):
                    continue
            except (TypeError, ValueError):
                continue
        records.append(record)
    return records, truncated, meta, coverage


def fetch_positions(
    lookback_min: int,
    bbox: tuple[float, float, float, float] | None = None,
    line_refs: tuple[int, ...] = (),
    *,
    client: Any = None,
    now: datetime | None = None,
    environ: dict | None = None,
    force: bool = False,
) -> CorePositions:
    """Core positions for a window, validated, in Stride record shape.

    ``bbox`` is (min_lat, max_lat, min_lon, max_lon), sent to core as
    the four min_lat/max_lat/min_lon/max_lon params. Raises on any
    failure, stale/failed/partial meta, cached answer or empty result;
    the caller serves Stride instead. ``force`` skips the failure
    backoff (shadow compare probes on its own slower cadence).
    """
    env = environ if environ is not None else os.environ
    if not force and _in_backoff():
        raise BusesValidationError("core in failure backoff; serving Stride")
    now = now or datetime.now(UTC)
    if now.tzinfo is None:
        now = now.replace(tzinfo=UTC)
    timeout_s = _env_float(env, "ZIONDATA_BUSES_TIMEOUT_S", DEFAULT_TIMEOUT_S)
    try:
        client = client or ZiondataClient(timeout_s=timeout_s)
        refs: tuple[int | None, ...] = tuple(line_refs) if line_refs else (None,)
        records: list[dict] = []
        truncated = False
        meta: dict = {}
        coverage: dict = {}
        for line_ref in refs:
            chunk, chunk_truncated, meta, coverage = _fetch_one(
                client,
                lookback_min=lookback_min,
                bbox=bbox,
                line_ref=line_ref,
                timeout_s=timeout_s,
                now=now,
            )
            records.extend(chunk)
            truncated = truncated or chunk_truncated
        # A ping can come back under two line refs if core mislabels it;
        # sanitize_siri de-duplicates (vehicle, timestamp) too, but the
        # counts logged here should already be honest.
        seen: set[tuple] = set()
        unique = []
        for record in records:
            key = (record["siri_ride__vehicle_ref"], record["recorded_at_time"])
            if key not in seen:
                seen.add(key)
                unique.append(record)
        if not unique:
            raise BusesValidationError("core answer is empty")
    except Exception:
        _note_failure()
        raise
    _note_success()
    vehicles, median_age, newest_age = _ages(unique, now)
    return CorePositions(
        records=unique,
        truncated=truncated,
        meta=meta,
        coverage=coverage,
        vehicle_count=vehicles,
        median_age_s=median_age,
        newest_age_s=newest_age,
    )


def shadow_compare(
    lookback_min: int,
    bbox: tuple[float, float, float, float] | None = None,
    line_refs: tuple[int, ...] = (),
    *,
    stride_count: int,
    stride_vehicles: int,
    stride_median_age_s: float | None,
    client: Any = None,
    now: datetime | None = None,
    environ: dict | None = None,
) -> None:
    """Fetch core alongside a served Stride answer and log the diff.

    Never raises and never changes what is served. Throttled per query
    shape to ZIONDATA_BUSES_SHADOW_INTERVAL_S so shadow mode does not
    double every 10-second live refresh; the compare that matters is
    counts and median latest-report age, core minus Stride.
    """
    env = environ if environ is not None else os.environ
    interval = _env_float(
        env,
        "ZIONDATA_BUSES_SHADOW_INTERVAL_S",
        DEFAULT_SHADOW_INTERVAL_S,
        allow_zero=True,
    )
    key = (lookback_min, bbox, tuple(line_refs))
    with _lock:
        last = _shadow_seen.get(key)
        if interval > 0 and last is not None and time.monotonic() - last < interval:
            return
        _shadow_seen[key] = time.monotonic()
    try:
        core = fetch_positions(
            lookback_min,
            bbox,
            line_refs,
            client=client,
            now=now,
            environ=env,
            force=True,
        )
    except Exception as exc:  # shadow must never break the page
        # status/truncated ride along so a capped core answer
        # (status=partial truncated=True, rejected like any partial)
        # is visible as such, not mistaken for core being down.
        status = getattr(exc, "status", None)
        truncated = getattr(exc, "truncated", None)
        log.info(
            "buses shadow: core unavailable (%s) status=%s truncated=%s; "
            "stride served (lookback=%smin rows=%s vehicles=%s "
            "median_age_s=%s)",
            exc,
            status if status is not None else "n/a",
            truncated if truncated is not None else "n/a",
            lookback_min,
            stride_count,
            stride_vehicles,
            _fmt(stride_median_age_s),
        )
        return
    diff = (
        None
        if core.median_age_s is None or stride_median_age_s is None
        else core.median_age_s - stride_median_age_s
    )
    log.info(
        "buses shadow: lookback=%smin stride rows=%s vehicles=%s "
        "median_age_s=%s | core rows=%s vehicles=%s median_age_s=%s "
        "newest_age_s=%s truncated=%s status=%s | diff rows=%+d "
        "vehicles=%+d median_age_s=%s",
        lookback_min,
        stride_count,
        stride_vehicles,
        _fmt(stride_median_age_s),
        len(core.records),
        core.vehicle_count,
        _fmt(core.median_age_s),
        _fmt(core.newest_age_s),
        core.truncated,
        core.meta.get("status"),
        len(core.records) - stride_count,
        core.vehicle_count - stride_vehicles,
        _fmt(diff, signed=True),
    )


def _fmt(value: float | None, *, signed: bool = False) -> str:
    if value is None:
        return "n/a"
    return f"{value:+.0f}" if signed else f"{value:.0f}"
