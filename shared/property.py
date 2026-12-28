"""Property summaries from ziondata-core, the files/SQLite as safety net (B6).

What core actually serves (PR #11, confirmed live) is the nadlan
aggregate layer -- settlement/neighbourhood summary rows and monthly
series from the nadlan.gov.il crawl -- not raw deals (3.2M rows stay
in SQLite) and not the nadlan2 static documents (982 towns with
median price-per-m2, series, national: a different metric, a
different town set, built by apps/nadlan2/tools from the deal
archive). Core summaries therefore cannot materialise nadlan2's
``data/*.json`` without changing what visitors see, and this adapter
does not pretend otherwise: the static site keeps serving its files
in every mode. The switch acts where the shapes genuinely match:

* ``search_places`` for apps/nadlan2_service (place search over the
  same places table core ingested), behind its Store seam;
* shadow compares of core summaries against the static towns file,
  so the diff is measured and logged before anyone talks about a
  serving change (ops/compare_property.py runs it on demand).

    ZIONDATA_PROPERTY_SOURCE=file    (default) today's path exactly:
                                     static files, service reads
                                     SQLite; core is never called.
    ZIONDATA_PROPERTY_SOURCE=shadow  serve file/SQLite, also fetch
                                     core (throttled) and log how
                                     the two differ.
    ZIONDATA_PROPERTY_SOURCE=core    serve core where the seam above
                                     allows, validated; on any error,
                                     stale/failed/partial meta, a
                                     truncated answer or a regressed
                                     source_time the caller falls
                                     back to SQLite. Parcel/comps/
                                     address routes stay on SQLite in
                                     every mode: core has no raw
                                     deals to answer them with.

Core routes (B6 contract):

    GET /v1/property/summaries?kind=settlement|neighborhood
        [&market=buy|rent][&rooms=all|...][&q=<text>]
        [&limit=<int>][&offset=<int>]
        {data: [{kind, id, name, settlement_id, settlement_name,
                 lat, lon, price, price_as_of, change_pct, yield,
                 price_increase, country_price, vs_country, label}],
         meta: {status, source_time (= crawl time), fetched_at,
                coverage: {returned, matched, priced, truncated,
                           kind, market, rooms, q, limit, offset, ...}}}
    GET /v1/property/series?kind=&id=[&market=][&rooms=]
        {data: [{year, month, date, price, country_price}], meta}

Pagination honesty: a page smaller than ``matched`` arrives as meta
``partial`` with coverage.truncated set. A single-page answer is
therefore only served when it is complete (not partial/truncated);
``fetch_all_summaries`` pages through and serves only when the
collected, de-duplicated rows reach ``matched`` -- a capped answer
is never dressed as the whole picture. An empty search is
legitimate here (unlike aircraft): core marks it partial with
matched=0, which this adapter rejects like any partial, and the
SQLite fallback returns the same empty answer visitors see today.

Freshness: source_time is the crawl time (monthly cadence), so
wall-clock staleness uses a generous bound
(ZIONDATA_PROPERTY_MAX_AGE_DAYS, default 120) and callers that know
the file/SQLite vintage pass ``not_before`` -- core data older than
what we already serve is rejected even when meta says fresh.

Core is reached only through the vendored client
(shared/ziondata_client.py). Env: ZIONDATA_CORE_URL, ZION_API_TOKEN,
ZIONDATA_PROPERTY_TIMEOUT_S (default 10), ZIONDATA_PROPERTY_TTL_S
(validated summaries reused, default 3600),
ZIONDATA_PROPERTY_SHADOW_INTERVAL_S (default 3600; 0 compares on
every call). After a core failure the adapter skips core for 60 s so
an outage adds one timeout, not one per search; SQLite serves
meanwhile. Shadow logs carry counts only, never query text (address
and place searches are visitor input).
"""

from __future__ import annotations

import logging
import math
import os
import threading
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

try:  # imported as shared.property (the normal route)
    from shared.ziondata_client import ZiondataClient
except ImportError:  # shared/ itself on sys.path
    from ziondata_client import ZiondataClient  # type: ignore[no-redef]

log = logging.getLogger(__name__)

MODES = ("file", "shadow", "core")
DEFAULT_TIMEOUT_S = 10.0
DEFAULT_TTL_S = 3600.0
DEFAULT_SHADOW_INTERVAL_S = 3600.0
DEFAULT_MAX_AGE_DAYS = 120.0
RETRY_S = 60.0
FUTURE_GRACE_S = 300.0
PAGE_LIMIT = 500
MAX_PAGES = 20  # 10k rows: far above 357 settlements / 1,455 neighbourhoods


class PropertyValidationError(ValueError):
    """A core answer that must not replace the file/SQLite answer.

    Carries meta status / coverage.truncated when known, so shadow
    logs show a capped or empty answer as what it is.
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
class CoreSummaries:
    rows: list[dict]  # core summary rows, validated
    source_time: datetime  # crawl time, core's own clock
    meta: dict
    coverage: dict = field(default_factory=dict)
    matched: int = 0
    priced: int = 0


@dataclass
class CoreSeries:
    rows: list[dict]
    source_time: datetime
    meta: dict


def source_mode(environ: dict | None = None) -> str:
    """The configured source; anything unknown reads as ``file`` (fail safe)."""
    raw = (environ if environ is not None else os.environ).get("ZIONDATA_PROPERTY_SOURCE", "file")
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
    if isinstance(value, datetime):
        return value.astimezone(UTC) if value.tzinfo else value.replace(tzinfo=UTC)
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _finite(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


# -- failure backoff + shadow throttle + summaries cache (process-local) ----

_lock = threading.Lock()
_backoff_until = 0.0
_shadow_seen: dict[str, float] = {}
_summaries_cache: dict[tuple, tuple[float, CoreSummaries]] = {}


def _reset_state() -> None:
    """Forget backoff/throttle/cache state. For tests."""
    global _backoff_until
    with _lock:
        _backoff_until = 0.0
        _shadow_seen.clear()
        _summaries_cache.clear()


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


# -- validation ----------------------------------------------------------------


def _check_meta(
    result: Any,
    payload: dict,
    *,
    now: datetime,
    max_age_s: float,
    not_before: datetime | None,
    allow_partial_page: bool = False,
) -> tuple[dict, dict, datetime]:
    """(meta, coverage, source_time) or raise PropertyValidationError.

    ``allow_partial_page`` is only for fetch_all_summaries paging: a
    partial+truncated page may continue the collection, but the
    collected set is validated whole before anything is served.
    """
    meta = getattr(result, "meta", None) or payload.get("meta") or {}
    if not isinstance(meta, dict):
        raise PropertyValidationError("core meta is not an object")
    coverage: dict = {}
    for source in (payload.get("coverage"), meta.get("coverage")):
        if isinstance(source, dict):
            coverage.update(source)
    truncated = bool(coverage.get("truncated") or payload.get("truncated"))
    status = meta.get("status")
    if status in ("failed", "stale") or (status == "partial" and not allow_partial_page):
        raise PropertyValidationError(
            f"core meta status is {status} (coverage.truncated={truncated})",
            status=status,
            truncated=truncated,
        )
    if truncated and not allow_partial_page:
        raise PropertyValidationError(
            "core answer is truncated (coverage.truncated=True)",
            status=status,
            truncated=True,
        )
    source_time = _parse_time(meta.get("source_time"))
    if source_time is None:
        raise PropertyValidationError(
            "core meta has no source_time; age unknown", status=status, truncated=truncated
        )
    age_s = (now - source_time).total_seconds()
    if age_s > max_age_s:
        raise PropertyValidationError(
            f"core source_time is {age_s / 86400:.0f} days old, over the limit",
            status=status,
            truncated=truncated,
        )
    if age_s < -FUTURE_GRACE_S:
        raise PropertyValidationError(
            "core source_time is in the future", status=status, truncated=truncated
        )
    if not_before is not None and source_time < not_before:
        raise PropertyValidationError(
            f"core source_time {source_time.date()} regresses behind "
            f"the served vintage {not_before.date()}",
            status=status,
            truncated=truncated,
        )
    return meta, coverage, source_time


def _summary_row(row: Any, kind: str) -> dict | None:
    if not isinstance(row, dict):
        return None
    row_id = row.get("id")
    if isinstance(row_id, bool) or not isinstance(row_id, int):
        return None
    if row.get("kind") != kind or not str(row.get("name") or "").strip():
        return None
    lat, lon = _finite(row.get("lat")), _finite(row.get("lon"))
    if (lat is None) != (lon is None):
        return None
    if lat is not None and not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return None
    for key in ("price", "country_price"):
        value = row.get(key)
        if value is not None and (_finite(value) is None or _finite(value) < 0):
            return None
    return row


def _max_age_s(env: dict) -> float:
    return _env_float(env, "ZIONDATA_PROPERTY_MAX_AGE_DAYS", DEFAULT_MAX_AGE_DAYS) * 86400


# -- fetching --------------------------------------------------------------------


def _fetch_page(
    client: Any,
    *,
    kind: str,
    market: str,
    rooms: str,
    q: str | None,
    limit: int,
    offset: int,
    timeout_s: float,
    now: datetime,
    max_age_s: float,
    not_before: datetime | None,
    allow_partial_page: bool,
) -> CoreSummaries:
    params: dict[str, Any] = {
        "kind": kind,
        "market": market,
        "rooms": rooms,
        "limit": int(limit),
        "offset": int(offset),
    }
    if q:
        params["q"] = q
    result = client.get(
        "/v1/property/summaries",
        params=params,
        timeout_s=timeout_s,
        use_cache=True,  # slow data; last-good may serve while not stale
        stale_after_s=max_age_s,
    )
    payload = getattr(result, "payload", result)
    if not isinstance(payload, dict):
        raise PropertyValidationError("core answer is not an object")
    meta, coverage, source_time = _check_meta(
        result,
        payload,
        now=now,
        max_age_s=max_age_s,
        not_before=not_before,
        allow_partial_page=allow_partial_page,
    )
    rows = payload.get("data")
    if not isinstance(rows, list):
        raise PropertyValidationError("core answer has no data list")
    valid = [r for r in (_summary_row(row, kind) for row in rows) if r is not None]
    if len(valid) != len(rows):
        raise PropertyValidationError(
            f"core summaries gutted: {len(valid)} usable of {len(rows)} rows",
            status=meta.get("status"),
            truncated=bool(coverage.get("truncated")),
        )
    matched = coverage.get("matched")
    matched = (
        int(matched) if isinstance(matched, int) and not isinstance(matched, bool) else len(valid)
    )
    priced = coverage.get("priced")
    priced = (
        int(priced)
        if isinstance(priced, int) and not isinstance(priced, bool)
        else sum(1 for r in valid if r.get("price") is not None)
    )
    return CoreSummaries(
        rows=valid,
        source_time=source_time,
        meta=meta,
        coverage=coverage,
        matched=matched,
        priced=priced,
    )


def fetch_summaries(
    kind: str = "settlement",
    *,
    market: str = "buy",
    rooms: str = "all",
    q: str | None = None,
    limit: int = PAGE_LIMIT,
    offset: int = 0,
    client: Any = None,
    now: datetime | None = None,
    environ: dict | None = None,
    not_before: datetime | str | None = None,
    force: bool = False,
) -> CoreSummaries:
    """One complete page of core summaries, validated.

    Raises on any failure, stale/failed/partial meta, truncated
    answer or regressed source_time; the caller serves file/SQLite.
    A page that does not cover ``matched`` is partial by core's own
    marking and raises -- use fetch_all_summaries for the whole set.
    """
    env = environ if environ is not None else os.environ
    if not force and _in_backoff():
        raise PropertyValidationError("core in failure backoff; serving file/SQLite")
    now = now or datetime.now(UTC)
    if now.tzinfo is None:
        now = now.replace(tzinfo=UTC)
    timeout_s = _env_float(env, "ZIONDATA_PROPERTY_TIMEOUT_S", DEFAULT_TIMEOUT_S)
    try:
        client = client or ZiondataClient(timeout_s=timeout_s)
        page = _fetch_page(
            client,
            kind=kind,
            market=market,
            rooms=rooms,
            q=q,
            limit=limit,
            offset=offset,
            timeout_s=timeout_s,
            now=now,
            max_age_s=_max_age_s(env),
            not_before=_parse_time(not_before),
            allow_partial_page=False,
        )
    except Exception:
        _note_failure()
        raise
    _note_success()
    return page


def fetch_all_summaries(
    kind: str = "settlement",
    *,
    market: str = "buy",
    rooms: str = "all",
    client: Any = None,
    now: datetime | None = None,
    environ: dict | None = None,
    not_before: datetime | str | None = None,
    force: bool = False,
) -> CoreSummaries:
    """Every core summary row of a kind, paged and validated as a set.

    Intermediate pages may be partial+truncated (that is how core
    marks a page smaller than matched); the set is served only when
    the de-duplicated rows reach matched and the priced count agrees
    with coverage. A validated set is reused for
    ZIONDATA_PROPERTY_TTL_S (monthly data; towns pattern).
    """
    env = environ if environ is not None else os.environ
    now = now or datetime.now(UTC)
    if now.tzinfo is None:
        now = now.replace(tzinfo=UTC)
    ttl_s = _env_float(env, "ZIONDATA_PROPERTY_TTL_S", DEFAULT_TTL_S, allow_zero=True)
    cache_key = (kind, market, rooms)
    if not force and ttl_s > 0:
        with _lock:
            cached = _summaries_cache.get(cache_key)
        floor = _parse_time(not_before)
        if (
            cached is not None
            and time.monotonic() - cached[0] < ttl_s
            and (floor is None or cached[1].source_time >= floor)
        ):
            return cached[1]
    if not force and _in_backoff():
        raise PropertyValidationError("core in failure backoff; serving file/SQLite")
    timeout_s = _env_float(env, "ZIONDATA_PROPERTY_TIMEOUT_S", DEFAULT_TIMEOUT_S)
    max_age_s = _max_age_s(env)
    floor = _parse_time(not_before)
    try:
        client = client or ZiondataClient(timeout_s=timeout_s)
        by_id: dict[int, dict] = {}
        matched: int | None = None
        priced: int | None = None
        last: CoreSummaries | None = None
        for page_no in range(MAX_PAGES):
            page = _fetch_page(
                client,
                kind=kind,
                market=market,
                rooms=rooms,
                q=None,
                limit=PAGE_LIMIT,
                offset=page_no * PAGE_LIMIT,
                timeout_s=timeout_s,
                now=now,
                max_age_s=max_age_s,
                not_before=floor,
                allow_partial_page=True,
            )
            last = page
            if matched is None:
                matched, priced = page.matched, page.priced
            elif page.matched != matched:
                raise PropertyValidationError(
                    "core matched count moved between pages; set is not one vintage",
                    status=page.meta.get("status"),
                    truncated=bool(page.coverage.get("truncated")),
                )
            for row in page.rows:
                by_id[row["id"]] = row
            if len(by_id) >= matched:
                break
            if not page.rows:
                break
        if last is None or matched is None or len(by_id) < matched:
            raise PropertyValidationError(
                f"core summaries incomplete: {len(by_id)} collected of {matched} matched",
                status=last.meta.get("status") if last else None,
                truncated=True,
            )
        rows = list(by_id.values())
        actual_priced = sum(1 for r in rows if r.get("price") is not None)
        if priced is not None and actual_priced != priced:
            raise PropertyValidationError(
                f"core priced count disagrees: coverage {priced}, rows {actual_priced}",
                status=last.meta.get("status"),
                truncated=False,
            )
        result = CoreSummaries(
            rows=rows,
            source_time=last.source_time,
            meta=last.meta,
            coverage=last.coverage,
            matched=matched,
            priced=actual_priced,
        )
    except Exception:
        _note_failure()
        raise
    _note_success()
    with _lock:
        _summaries_cache[cache_key] = (time.monotonic(), result)
    return result


def fetch_series(
    kind: str,
    place_id: int,
    *,
    market: str = "buy",
    rooms: str = "all",
    client: Any = None,
    now: datetime | None = None,
    environ: dict | None = None,
    not_before: datetime | str | None = None,
    force: bool = False,
) -> CoreSeries:
    """Monthly price series for one place, validated. Raises like above."""
    env = environ if environ is not None else os.environ
    if not force and _in_backoff():
        raise PropertyValidationError("core in failure backoff; serving file/SQLite")
    now = now or datetime.now(UTC)
    if now.tzinfo is None:
        now = now.replace(tzinfo=UTC)
    timeout_s = _env_float(env, "ZIONDATA_PROPERTY_TIMEOUT_S", DEFAULT_TIMEOUT_S)
    max_age_s = _max_age_s(env)
    try:
        client = client or ZiondataClient(timeout_s=timeout_s)
        result = client.get(
            "/v1/property/series",
            params={"kind": kind, "id": int(place_id), "market": market, "rooms": rooms},
            timeout_s=timeout_s,
            use_cache=True,
            stale_after_s=max_age_s,
        )
        payload = getattr(result, "payload", result)
        if not isinstance(payload, dict):
            raise PropertyValidationError("core answer is not an object")
        meta, _coverage, source_time = _check_meta(
            result,
            payload,
            now=now,
            max_age_s=max_age_s,
            not_before=_parse_time(not_before),
        )
        rows = payload.get("data")
        if not isinstance(rows, list) or not rows:
            raise PropertyValidationError(
                "core series answer is empty", status=meta.get("status"), truncated=False
            )
        for row in rows:
            if not isinstance(row, dict):
                raise PropertyValidationError("core series row is not an object")
            year, month = row.get("year"), row.get("month")
            if not (isinstance(year, int) and 1900 <= year <= now.year + 1):
                raise PropertyValidationError("core series row has a bad year")
            if not (isinstance(month, int) and 1 <= month <= 12):
                raise PropertyValidationError("core series row has a bad month")
            for key in ("price", "country_price"):
                value = row.get(key)
                if value is not None and (_finite(value) is None or _finite(value) < 0):
                    raise PropertyValidationError(f"core series row has a bad {key}")
    except Exception:
        _note_failure()
        raise
    _note_success()
    return CoreSeries(rows=rows, source_time=source_time, meta=meta)


def search_places(
    text: str,
    limit: int = 20,
    *,
    client: Any = None,
    now: datetime | None = None,
    environ: dict | None = None,
    force: bool = False,
) -> list[dict]:
    """Place search in the nadlan2_service Store shape, from core.

    Two queries (settlements, neighbourhoods), merged settlement-first
    like the SQLite ORDER BY. Either side partial/truncated (more
    matches than the limit, or none at all -- core marks empty
    partial) rejects the whole answer and the caller serves SQLite,
    so visitors never get a silently cut or reordered result set.
    """
    env = environ if environ is not None else os.environ
    out: list[dict] = []
    for kind in ("settlement", "neighborhood"):
        page = fetch_summaries(
            kind,
            q=text,
            limit=limit,
            client=client,
            now=now,
            environ=env,
            force=force,
        )
        out.extend(
            {
                "kind": row["kind"],
                "id": row["id"],
                "name": row["name"],
                "town_code": row.get("settlement_id"),
                "town": row.get("settlement_name"),
                "lat": row.get("lat"),
                "lon": row.get("lon"),
            }
            for row in page.rows
        )
    out.sort(key=lambda r: (r["kind"] != "settlement", str(r["name"])))
    return out[:limit]


# -- shadow compare --------------------------------------------------------------


def _shadow_due(key: str, environ: dict) -> bool:
    interval = _env_float(
        environ, "ZIONDATA_PROPERTY_SHADOW_INTERVAL_S", DEFAULT_SHADOW_INTERVAL_S, allow_zero=True
    )
    with _lock:
        last = _shadow_seen.get(key)
        if interval > 0 and last is not None and time.monotonic() - last < interval:
            return False
        _shadow_seen[key] = time.monotonic()
    return True


def shadow_compare_summaries(
    file_towns: list[dict] | None,
    file_meta: dict | None = None,
    *,
    client: Any = None,
    now: datetime | None = None,
    environ: dict | None = None,
) -> dict | None:
    """Compare core settlement summaries with the nadlan2 towns file.

    Never raises; returns the diff dict (also logged) or None when
    throttled/unavailable. The two are different metrics (core:
    crawl summary price for 357 settlements, 130 priced; file: deal
    archive median ppm for 982 towns), so this measures coverage and
    vintage, not equality -- a serving switch needs that gap closed
    in core first, and this log is the evidence.
    """
    env = environ if environ is not None else os.environ
    if not _shadow_due("summaries", env):
        return None
    towns = file_towns or []
    meta = file_meta or {}
    try:
        core = fetch_all_summaries(client=client, now=now, environ=env, force=True)
    except Exception as exc:  # shadow must never break anything
        log.info(
            "property shadow: core unavailable (%s) status=%s truncated=%s; "
            "file served (towns=%s deals_through=%s)",
            exc,
            getattr(exc, "status", None) or "n/a",
            getattr(exc, "truncated", None),
            len(towns),
            meta.get("deals_through"),
        )
        return None
    file_codes = {t.get("code") for t in towns if isinstance(t.get("code"), int)}
    core_ids = {r["id"] for r in core.rows}
    diff = {
        "file_towns": len(towns),
        "file_priced": sum(1 for t in towns if t.get("ppm") is not None),
        "file_deals_through": meta.get("deals_through"),
        "core_settlements": len(core.rows),
        "core_priced": core.priced,
        "core_source_time": core.source_time.date().isoformat(),
        "code_overlap": len(file_codes & core_ids),
        "core_only": len(core_ids - file_codes),
        "file_only": len(file_codes - core_ids),
        "status": core.meta.get("status"),
    }
    log.info(
        "property shadow: file towns=%s priced=%s deals_through=%s | core "
        "settlements=%s priced=%s source_time=%s status=%s | code overlap=%s "
        "core_only=%s file_only=%s (different metrics; file still serves)",
        diff["file_towns"],
        diff["file_priced"],
        diff["file_deals_through"],
        diff["core_settlements"],
        diff["core_priced"],
        diff["core_source_time"],
        diff["status"],
        diff["code_overlap"],
        diff["core_only"],
        diff["file_only"],
    )
    return diff


def shadow_compare_search(
    text: str,
    legacy_results: list[dict] | None,
    *,
    client: Any = None,
    now: datetime | None = None,
    environ: dict | None = None,
) -> None:
    """Compare a core place search with the served SQLite answer.

    Never raises, never logs the query text (visitor input): counts
    and id overlap only.
    """
    env = environ if environ is not None else os.environ
    if not _shadow_due("search", env):
        return
    legacy = legacy_results or []
    try:
        core = search_places(
            text, limit=max(20, len(legacy)), client=client, now=now, environ=env, force=True
        )
    except Exception as exc:  # shadow must never break the service
        log.info(
            "property shadow: core search unavailable (%s) status=%s truncated=%s; "
            "sqlite served (results=%s)",
            exc,
            getattr(exc, "status", None) or "n/a",
            getattr(exc, "truncated", None),
            len(legacy),
        )
        return
    legacy_ids = {(r.get("kind"), r.get("id")) for r in legacy}
    core_ids = {(r.get("kind"), r.get("id")) for r in core}
    log.info(
        "property shadow: search sqlite results=%s | core results=%s | "
        "id overlap=%s only_sqlite=%s only_core=%s",
        len(legacy),
        len(core),
        len(legacy_ids & core_ids),
        len(legacy_ids - core_ids),
        len(core_ids - legacy_ids),
    )
