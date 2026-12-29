"""
Data access and transforms for Supermarket Explorer.

* Every API call goes through `cached(...)`: one process-wide, thread-safe TTL
  cache, so all visitors share one upstream request per window. When a refresh
  fails, the last good value is served instead of an error.
* Reference data (chains + stores) and the staples' prices are also written to
  cache/ so a restart doesn't wait on the API, and an API outage still leaves
  the app usable.
* Everything below the fetchers is plain pandas: no Streamlit.
"""

from __future__ import annotations

import functools
import hashlib
import json
import logging
import math
import os
import re
import threading
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import shapes as shapes_source
import store_locations
from config import (
    BANNER_PREFIX,
    BRANDS,
    CACHE_DIR,
    CITY_COORDS_FILE,
    HEBREW_CHAINS_EN,
    INDEX_MIN_ITEMS,
    ISRAEL_TZ,
    LIVE_FEED_DAYS,
    LOCALITIES_FILE,
    OUTLIER_HIGH,
    OUTLIER_LOW,
    PLACEHOLDER_NAMES,
    SEARCH_PAGE_SIZE,
    SEARCH_PAGES,
    STAPLE_LABELS,
    STAPLES,
    SUB_CHAINS,
    TOWN_AREAS_FILE,
    TTL_HEALTH,
    TTL_PRICES,
    TTL_PROMOS,
    TTL_REFERENCE,
    TTL_SEARCH,
    TTL_TIMELINE,
    norm_city,
)
from osm_client import OSMClient, OSMError, OSMNotFound

log = logging.getLogger(__name__)

STAPLE_SET = frozenset(bc for bc, _, _ in STAPLES)


# ===========================================================================
#  Process-wide TTL cache
# ===========================================================================


# Set by _with_disk when it had to fall back to an old copy, so cached() tries the
# upstream again soon instead of treating that copy as new for a whole TTL.
_stale = threading.local()
RETRY_STALE_SEC = 300.0  # how soon a stale fallback is tried again
RETRY_FAILED_SEC = 60.0  # pause between background refreshes of a key that failed
# A stamp further ahead of now than this is bad data, not freshness: it would
# otherwise read as "just now" and stay live until its date arrives. 6 h covers
# clock skew and a naive Israel-local time read as UTC (+2/+3 h).
FUTURE_SKEW_SEC = 6 * 3600.0


def cached(ttl: float, maxsize: int = 256) -> Callable:
    """Memoise on positional args for `ttl` seconds, shared across threads.

    * One caller per key does the fetch (others wait for it).
    * An expired value is still returned at once while a background thread
      refreshes it (stale-while-revalidate), so nobody waits on a refresh.
    * Exceptions are not cached; if a refresh fails, the old value stays.
    """

    def deco(fn: Callable) -> Callable:
        store: dict[tuple, tuple[float, Any]] = {}
        key_locks: dict[tuple, threading.Lock] = {}
        refreshing: set[tuple] = set()
        failed_at: dict[tuple, float] = {}
        guard = threading.Lock()

        def call(args: tuple) -> tuple[float, Any]:
            """(stamp, value): the stamp is backdated for a stale fallback."""
            _stale.used = False
            value = fn(*args)
            stamp = time.monotonic()
            if _stale.used:
                stamp -= max(0.0, ttl - RETRY_STALE_SEC)
            return stamp, value

        def keep(args: tuple, entry: tuple[float, Any]) -> None:
            with guard:
                store[args] = entry
                failed_at.pop(args, None)
                if len(store) > maxsize:
                    store.pop(min(store, key=lambda k: store[k][0]), None)

        def refresh(args: tuple) -> None:
            try:
                keep(args, call(args))
            except Exception as exc:  # keep serving the old value
                failed_at[args] = time.monotonic()
                log.warning(
                    "background refresh of %s%r failed (%s: %s)",
                    fn.__name__,
                    args,
                    type(exc).__name__,
                    exc,
                )
            finally:
                with guard:
                    refreshing.discard(args)

        @functools.wraps(fn)
        def wrapper(*args):
            hit = store.get(args)
            if hit and time.monotonic() - hit[0] < ttl:
                return hit[1]
            if hit:
                with guard:
                    cooling = time.monotonic() - failed_at.get(args, float("-inf"))
                    start = args not in refreshing and cooling >= RETRY_FAILED_SEC
                    if start:
                        refreshing.add(args)
                if start:
                    threading.Thread(
                        target=refresh, args=(args,), daemon=True, name=f"refresh-{fn.__name__}"
                    ).start()
                return hit[1]
            with guard:
                lock = key_locks.setdefault(args, threading.Lock())
            with lock:
                hit = store.get(args)
                if hit and time.monotonic() - hit[0] < ttl:
                    return hit[1]
                try:
                    entry = call(args)
                except OSMNotFound:
                    raise
                except Exception as exc:
                    if hit:
                        log.warning(
                            "%s%r refresh failed (%s: %s); serving the previous value",
                            fn.__name__,
                            args,
                            type(exc).__name__,
                            exc,
                        )
                        return hit[1]
                    raise
                keep(args, entry)
                prune_locks()
                return entry[1]

        def prune_locks() -> None:
            """Forget the locks of keys that are no longer cached and not in use, so the
            lock map cannot grow with every distinct argument the process has seen."""
            with guard:
                if len(key_locks) <= 2 * maxsize:
                    return
                for k in [k for k, lk in key_locks.items() if k not in store and not lk.locked()]:
                    key_locks.pop(k, None)

        wrapper.tracked_keys = lambda: len(key_locks)

        def peek(*args):
            """The cached value if fresh, else None. Never fetches."""
            hit = store.get(args)
            return hit[1] if hit and time.monotonic() - hit[0] < ttl else None

        wrapper.peek = peek
        wrapper.clear = store.clear
        return wrapper

    return deco


_client: OSMClient | None = None
_client_lock = threading.Lock()


def client() -> OSMClient:
    global _client
    with _client_lock:
        if _client is None:
            _client = OSMClient()
        return _client


def _disk_path(name: str) -> str:
    return os.path.join(CACHE_DIR, name)


# Basket Map (apps/supermarket2) imports this layer read-only: it serves the cache files this
# app saves and must never write them back. A rewrite would reset the file's mtime -- the only
# record of when the prices were fetched -- so this app would then see its own stale copy as
# fresh, skip the upstream refresh, and freeze a touched barcode at first-save prices. The
# bridge sets this flag; writes are then refused, and answers read back from disk are marked
# stale so the in-memory cache retries soon instead of holding them for a whole TTL.
READ_ONLY_CACHE = False

# Fetch time of each cache file as last read back by the read-only app: name -> the file's
# mtime at that read. Lets a caller date the prices it shows by their source, not by when it
# assembled them, even while the in-memory cache is serving the copy it read earlier.
_echo_source_at: dict[str, float] = {}
_echo_lock = threading.Lock()


def disk_fetched_at(name: str) -> float | None:
    """When the saved copy was fetched (its mtime), or None if there is none. Only a genuine
    upstream fetch writes the file, so the mtime is the fetch time; reads never move it."""
    try:
        fetched_at = os.path.getmtime(_disk_path(name))
    except OSError:
        return None
    # A copy stamped in the future (restored backup, skewed clock) has no
    # trustworthy fetch time; unknown beats dating prices from tomorrow.
    return fetched_at if fetched_at <= time.time() + FUTURE_SKEW_SEC else None


def note_disk_echo(name: str, fetched_at: float | None) -> None:
    """Record that the read-only app just served `name` from the copy fetched at `fetched_at`."""
    if fetched_at is not None:
        with _echo_lock:
            if len(_echo_source_at) > 4096:  # bound it; a forgotten echo falls back to mtime
                _echo_source_at.clear()
            _echo_source_at[name] = fetched_at


def source_fetched_at(name: str) -> float | None:
    """Fetch time of the copy this process is serving for `name`: the disk echo it read back,
    if there was one, else the saved file's fetch time."""
    with _echo_lock:
        echoed = _echo_source_at.get(name)
    return echoed if echoed is not None else disk_fetched_at(name)


def _disk_read_at(name: str, max_age: float | None) -> tuple[Any | None, float | None]:
    """(saved value, when it was fetched); either is None when there is no usable copy."""
    path = _disk_path(name)
    try:
        fetched_at = os.path.getmtime(path)
        age = time.time() - fetched_at
        if max_age is not None and (age > max_age or age < -FUTURE_SKEW_SEC):
            # Too old, or stamped in the future: not a fresh copy either way,
            # so the caller refetches. max_age=None still returns it as the
            # last-resort stale copy when the API is down.
            return None, fetched_at
        with open(path, encoding="utf-8") as f:
            return json.load(f), fetched_at
    except (OSError, ValueError):
        return None, None


def _disk_read(name: str, max_age: float | None) -> Any | None:
    return _disk_read_at(name, max_age)[0]


def _disk_write(name: str, data: Any) -> None:
    if READ_ONLY_CACHE:  # see READ_ONLY_CACHE: a read must never reset a fetch time
        log.debug("read-only cache: not writing %s", name)
        return
    path = _disk_path(name)
    tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        os.makedirs(CACHE_DIR, exist_ok=True)
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
        os.replace(tmp, path)
    except OSError as exc:  # a full disk must not throw away a good answer
        log.warning("could not save %s: %s", name, exc)


# Only these two families are one file per distinct query/barcode (~300 KB each for
# xchain), so only they can grow without bound. Everything else in CACHE_DIR --
# reference data, catalogues, locks, snapshots -- is never pruned here.
_PRUNABLE_PREFIXES = ("search_", "xchain_")
DISK_CACHE_MAX_AGE_DAYS = 30.0
DISK_CACHE_MAX_BYTES = 2 * 1024**3
DISK_CACHE_KEEP_FRESH_SEC = 86400.0  # never evict a just-collected answer for size


def prune_disk_cache(
    now: float | None = None,
    max_age_days: float = DISK_CACHE_MAX_AGE_DAYS,
    max_bytes: int = DISK_CACHE_MAX_BYTES,
) -> dict:
    """Bound the search/cross-chain disk cache: drop copies older than
    ``max_age_days``, then oldest first until under ``max_bytes``.

    A copy that old is long past its TTL, so deleting it only means the next
    request refetches (or Basket Map says nobody has collected it yet) instead
    of serving days-old prices as current. Files younger than a day are never
    evicted for size, and the read-only app never deletes anything: the files
    are the other app's cache. Returns counts for the job log."""
    out = {"deleted": 0, "bytes_before": 0, "bytes_after": 0, "files": 0}
    if READ_ONLY_CACHE:
        return out
    now = time.time() if now is None else now
    try:
        names = os.listdir(CACHE_DIR)
    except OSError:
        return out
    entries: list[tuple[float, int, str]] = []  # (mtime, size, path), oldest first
    for name in names:
        if not name.startswith(_PRUNABLE_PREFIXES) or not name.endswith(".json"):
            continue
        path = os.path.join(CACHE_DIR, name)
        try:
            st = os.stat(path)
        except OSError:
            continue
        if not os.path.isfile(path):
            continue
        entries.append((st.st_mtime, st.st_size, path))
    entries.sort()
    out["files"] = len(entries)
    out["bytes_before"] = sum(size for _, size, _ in entries)
    remaining = out["bytes_before"]
    for mtime, size, path in entries:
        too_old = now - mtime > max_age_days * 86400.0
        over_budget = remaining > max_bytes and now - mtime > DISK_CACHE_KEEP_FRESH_SEC
        if not (too_old or over_budget):
            continue
        try:
            os.unlink(path)
        except OSError as exc:  # a file another process just replaced is not an error
            log.debug("cache prune could not delete %s: %s", path, exc)
            continue
        out["deleted"] += 1
        remaining -= size
    out["bytes_after"] = remaining
    if out["deleted"]:
        log.info(
            "disk cache prune: deleted %d file(s), %.0f MB -> %.0f MB",
            out["deleted"],
            out["bytes_before"] / 1e6,
            remaining / 1e6,
        )
    return out


def _with_disk(
    name: str,
    ttl: float,
    fetch: Callable[[], Any],
    valid: Callable[[Any, Any], bool] | None = None,
) -> Any:
    """Fresh disk copy -> API (saved to disk) -> stale disk copy -> raise.

    `valid(new, old)` rejects an answer that must not replace the saved copy."""
    fresh = _disk_read(name, ttl)
    if fresh is not None:
        return fresh
    try:
        data = fetch()
        if valid is not None and not valid(data, _disk_read(name, None)):
            raise OSMError(f"Unusable answer for {name}")
    except OSMNotFound:
        raise
    except OSMError:
        stale = _disk_read(name, None)
        if stale is not None:
            log.warning("API failed for %s; using the copy on disk", name)
            _stale.used = True
            return stale
        raise
    if READ_ONLY_CACHE:
        # The "fetch" was the read-only app reading this same file back, however old it is.
        # Writing it would reset its fetch time and suppress this app's next upstream refresh,
        # so serve it as the stale copy it is and retry soon for a refreshed file.
        _stale.used = True
        return data
    _disk_write(name, data)
    return data


# ===========================================================================
#  Time
# ===========================================================================


def now_il() -> pd.Timestamp:
    return pd.Timestamp.now(tz=ISRAEL_TZ)


def ago(ts: pd.Timestamp | None) -> str:
    """'12 min ago', '5 h ago', '3 days ago'."""
    if ts is None or pd.isna(ts):
        return "unknown"
    secs = (pd.Timestamp.now(tz="UTC") - ts.tz_convert("UTC")).total_seconds()
    if secs < -FUTURE_SKEW_SEC:
        return "unknown"  # dated in the future: not "just now"
    if secs < 90:
        return "just now"
    if secs < 3600:
        return f"{secs / 60:.0f} min ago"
    if secs < 48 * 3600:
        return f"{secs / 3600:.0f} h ago"
    return f"{secs / 86400:.0f} days ago"


# ===========================================================================
#  Reference data: chains, banners, stores, city points
# ===========================================================================


@functools.lru_cache(maxsize=1)
def city_coords() -> dict[str, tuple[float, float]]:
    try:
        with open(CITY_COORDS_FILE, encoding="utf-8") as f:
            return {k: (v[0], v[1]) for k, v in json.load(f).items()}
    except OSError:
        return {}


@functools.lru_cache(maxsize=1)
def _area_data() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str]]:
    """Municipal areas: (one row per area, one row per polygon part,
    locality key -> area id). Built by tools/build_areas.py from OSM."""
    try:
        gj = shapes_source.areas_doc()
        with open(TOWN_AREAS_FILE, encoding="utf-8") as f:
            town_area = json.load(f)
    except (OSError, ValueError):
        return pd.DataFrame(), pd.DataFrame(), {}
    try:
        shapes = shapes_source.city_shapes()
    except (OSError, ValueError):
        shapes = {}  # no shapes file: every area keeps its municipal polygon
    meta, parts = [], []
    for feat in gj.get("features", []):
        p, g = feat["properties"], feat["geometry"]
        polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
        # A city or local council is drawn as its Mapping Aliyah outline when it has one.
        polys = shapes.get(p["area_id"], {}).get("polygons") or polys
        xs = [pt[0] for poly in polys for pt in poly[0]]
        ys = [pt[1] for poly in polys for pt in poly[0]]
        meta.append(
            {
                "area_id": p["area_id"],
                "area": p.get("name_en") or p["full_he"] or p["name_he"],
                "area_he": p["full_he"] or p["name_he"],
                "area_short": p["name_he"],
                "regional": bool(p["regional"]),
                "lat": p["lat"],
                "lon": p["lon"],
                "lon0": min(xs),
                "lat0": min(ys),
                "lon1": max(xs),
                "lat1": max(ys),
            }
        )
        parts += [{"area_id": p["area_id"], "polygon": poly} for poly in polys]
    return pd.DataFrame(meta), pd.DataFrame(parts), town_area


def area_meta() -> pd.DataFrame:
    return _area_data()[0]


@functools.lru_cache(maxsize=1)
def _town_en() -> dict[str, str]:
    """Normalised Hebrew town name -> English name. A town that is an area of its own
    uses the area's name; a regional council's name, full ("מועצה אזורית ...") or short
    when no locality has it, its council's; any other locality (a village, a moshav) its name in the CBS locality
    list, so it never shows in Hebrew only."""
    names: dict[str, str] = {}
    try:
        with open(LOCALITIES_FILE, encoding="utf-8") as f:
            localities = json.load(f)
    except (OSError, ValueError):
        localities = []
    for loc in localities:
        he, en = loc.get("he") or "", loc.get("en") or ""
        if he and en:
            names.setdefault(norm_city(he), en)
    meta = area_meta()
    if not meta.empty:
        reg = meta[meta["regional"]]
        names.update({norm_city(h): e for h, e in zip(reg["area_he"], reg["area"], strict=False)})
        for h, e in zip(reg["area_short"], reg["area"], strict=False):
            names.setdefault(norm_city(h), e)  # "עמק חפר" alone: the council, unless a place
        ok = meta[~meta["regional"]]
        names.update({norm_city(h): e for h, e in zip(ok["area_short"], ok["area"], strict=False)})
    names.pop("", None)
    return names


def town_en(city: object) -> str:
    """English name of a Hebrew town, or '' when the app has none."""
    return _town_en().get(norm_city(city if isinstance(city, str) else ""), "")


_HEBREW = re.compile(r"[\u0590-\u05FF]")
_CHAIN_CODE = re.compile(r"(?<!\d)(\d{13})(?!\d)")
_CHAIN_NOISE = re.compile(r"\bבע\W?מ\b|[\"'`״׳.,()\-]")


def _chain_key(name: str) -> str:
    return " ".join(_CHAIN_NOISE.sub(" ", name or "").split())


@cached(TTL_REFERENCE, maxsize=1)
def _chain_names_en() -> dict[str, str]:
    """A chain's or banner's Hebrew name (as the chains' own files spell it) -> the
    English name this site uses for it. The biggest feed wins a shared name."""
    names: dict[str, str] = {}
    chains = chains_df()
    for brand, banner, name_he, sub_he in zip(
        chains["brand"], chains["banner"], chains["name_he"], chains["sub_he"], strict=False
    ):
        if name_he and not _HEBREW.search(brand):
            names.setdefault(_chain_key(name_he), brand)
        if sub_he and not _HEBREW.search(banner) and "(feed" not in banner:
            names.setdefault(_chain_key(sub_he), banner)
    names.pop("", None)
    return names


def chain_en(name: object, key: object = "") -> str:
    """A chain named in Hebrew by another source (over.org.il), in this site's English
    name for it: by its 13-digit chain code when `key` holds one, else by its Hebrew name.
    A name with no Hebrew, or one the site has no English for, comes back as it was."""
    text = str(name or "").strip()
    if not _HEBREW.search(text):
        return text
    code = _CHAIN_CODE.search(str(key or ""))
    if code and int(code.group(1)) in BRANDS:
        return BRANDS[int(code.group(1))]
    if _chain_key(text) in HEBREW_CHAINS_EN:
        return HEBREW_CHAINS_EN[_chain_key(text)]
    try:
        names = _chain_names_en()
    except Exception:  # the chain list is down: show the name as given
        log.exception("chain names: could not read the chain list")
        return text
    return names.get(_chain_key(text), text)


def area_parts() -> pd.DataFrame:
    return _area_data()[1]


def _localities(s: pd.Series, n: int = 5) -> str:
    names = [c for c, _ in Counter(x for x in s if x).most_common(n + 1)]
    return ", ".join(names[:n]) + ("…" if len(names) > n else "")


def area_summary(stores: pd.DataFrame) -> pd.DataFrame:
    """Stores per municipal area (city, local or regional council)."""
    st = stores.dropna(subset=["area_id"])
    cols = ["area_id", "area", "stores", "brands", "brand_list", "places", "lat", "lon"]
    if st.empty:
        return pd.DataFrame(columns=cols)
    out = (
        st.groupby("area_id")
        .agg(
            stores=("store_id", "count"),
            brands=("brand", "nunique"),
            brand_list=(
                "brand",
                lambda s: (
                    ", ".join(b for b, _ in Counter(s).most_common(6))
                    + ("…" if s.nunique() > 6 else "")
                ),
            ),
            places=("city", _localities),
        )
        .reset_index()
        .merge(area_meta(), on="area_id", how="left")
    )
    return out.sort_values("stores", ascending=False, ignore_index=True)


def _plausible_chains(new: list[dict], old: list[dict] | None) -> bool:
    """An empty or much shorter chain list is an upstream fault, not news."""
    return bool(new) and (not old or len(new) >= 0.7 * len(old))


@cached(TTL_REFERENCE, maxsize=2)
def _chains_raw() -> list[dict]:
    return _with_disk(
        "chains.json",
        TTL_REFERENCE,
        lambda: client().chains(stores=True, stats=True),
        valid=_plausible_chains,
    )


def _clean_name(text: str | None) -> str:
    text = (text or "").strip()
    return "" if text in PLACEHOLDER_NAMES else text


def _banner_name(code: int, sub: int, parent_he: str, sub_he: str) -> tuple[str, str, str]:
    """(brand, banner, legacy banner): display names. The legacy name is what the
    background scans saved before banners were renamed, so old cache rows can be mapped."""
    parent = _clean_name(parent_he)
    brand = BRANDS.get(code) or HEBREW_CHAINS_EN.get(_chain_key(parent)) or parent
    brand = brand or f"Unnamed chain ({str(code)[-4:]})"
    sub_en = SUB_CHAINS.get((code, sub))
    if sub_en:
        legacy = sub_en if sub_en.lower() == brand.lower() else f"{brand} · {sub_en}"
        prefix = BANNER_PREFIX.get(code, brand)
        return brand, sub_en if prefix.lower() in sub_en.lower() else f"{prefix} · {sub_en}", legacy
    sub_he = _clean_name(sub_he)
    if HEBREW_CHAINS_EN.get(_chain_key(sub_he)) == brand:
        sub_he = ""
    if sub_he and sub_he != parent and sub_he.lower() != brand.lower():
        return brand, f"{brand} · {sub_he}", f"{brand} · {sub_he}"
    return brand, brand, brand


PIPELINE_COPY_MAX_AGE_SEC = 36 * 3600  # aligns with the freshness threshold


def _pipeline_feed_times() -> dict:
    """chain_id -> newest price-file time, from the saved pipeline copy.

    Disk only, never a network call: the warmer and jobs loop keep
    pipeline.json current. A missing, unreadable, malformed or old copy
    leaves callers on the observedAt fallback: if the pipeline endpoint
    stalls while prices keep flowing, its frozen lastUpdate values must
    not age every feed into not-live. The warmer refreshes the copy
    every 30 min when it runs, so 36 h only bites on a real stall."""
    saved = _disk_read("pipeline.json", PIPELINE_COPY_MAX_AGE_SEC)
    raw = saved.get("raw") if isinstance(saved, dict) else None
    rows = raw.get("chainStatuses") if isinstance(raw, dict) else None
    if not isinstance(rows, list):
        return {}
    times = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        chain_id = row.get("chainId")
        at = pd.to_datetime(row.get("lastUpdate"), utc=True, errors="coerce")
        try:
            hash(chain_id)
        except TypeError:
            continue
        if chain_id is not None and pd.notna(at):
            if chain_id not in times or at > times[chain_id]:
                times[chain_id] = at
    return times


def _chains_and_stores() -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = _chains_raw()
    # Feed times come from the saved pipeline copy, so key the frames on
    # its hour: a refreshed copy (or the first copy after a cold start)
    # rebuilds within the hour instead of waiting out the 6 h chain TTL.
    pipeline_at = disk_fetched_at("pipeline.json")
    frames_key = (id(raw), int(pipeline_at // 3600) if pipeline_at else None)
    cached_frames = _frames_cache.get(frames_key)
    if cached_frames is not None:
        return cached_frames

    chain_rows, store_rows = [], []
    for entry in raw:
        ch = entry.get("chain") or {}
        stats = entry.get("statistics") or {}
        code, sub = int(ch.get("chainCode") or 0), int(ch.get("subChainCode") or 0)
        brand, banner, legacy = _banner_name(
            code, sub, ch.get("chainName", ""), ch.get("subChainName", "")
        )
        chain_rows.append(
            {
                "chain_id": ch.get("id"),
                "chain_code": code,
                "sub_code": sub,
                "brand": brand,
                "banner": banner,
                "legacy": legacy,
                "name_he": _clean_name(ch.get("chainName")),
                "sub_he": _clean_name(ch.get("subChainName")),
                "stores": int(stats.get("storeCount") or ch.get("storeCount") or 0),
                "listings": int(stats.get("currentProductListings") or 0),
                "observed_at": ch.get("pricesUpdatedAt") or ch.get("observedAt"),
            }
        )
        for s in entry.get("stores") or []:
            addr = s.get("address") or {}
            store_rows.append(
                {
                    "store_id": s.get("id"),
                    "chain_id": ch.get("id"),
                    "store_number": s.get("storeNumber"),
                    "store_name": _clean_name(s.get("storeName"))
                    or f"Store {s.get('storeNumber')}",
                    "address": _clean_name(addr.get("storeAddress")),
                    "city": norm_city(_clean_name(addr.get("city"))),
                    "postal": addr.get("postalCode") or None,
                    "precision": addr.get("locationPrecision") or "",
                    "last_seen": s.get("lastObservedAt"),
                }
            )

    chains = pd.DataFrame(chain_rows)
    chains["observed_at"] = pd.to_datetime(chains["observed_at"], utc=True, errors="coerce")
    # observedAt is when the chain directory record was last observed, not when
    # its newest price file landed: on 2026-12-26 Rami Levy's observedAt was
    # 159 h old while the pipeline's lastUpdate for the same feed was 1 h old,
    # and Osher Ad was excluded as dead at 180 h while publishing 4 h earlier.
    # The pipeline status (already refreshed by the warmer/jobs loop and saved
    # to disk) carries the real per-feed file time; read that saved copy here
    # rather than adding a slow pipeline call to the chain-list path.
    chains["feed_at"] = pd.to_datetime(
        chains["chain_id"].map(_pipeline_feed_times()), utc=True, errors="coerce"
    ).combine_first(chains["observed_at"])
    # A feed time implausibly in the future is a bad stamp, not proof the
    # chain is live: fall back to observedAt, and if that is future-dated
    # too the feed time is unknown (not live, never "just now").
    horizon = pd.Timestamp.now(tz="UTC") + pd.Timedelta(seconds=FUTURE_SKEW_SEC)
    future = chains["feed_at"] > horizon
    if future.any():
        chains.loc[future, "feed_at"] = chains.loc[future, "observed_at"]
        chains.loc[chains["feed_at"] > horizon, "feed_at"] = pd.NaT
    chains["per_store"] = (chains["listings"] / chains["stores"].where(chains["stores"] > 0)).round(
        0
    )
    # The code-0 feed and empty placeholder feeds aren't real retailers.
    # currentProductListings vanished from statistics (2026-12-28: every
    # chain read 0, so no chain was "live" and baskets priced empty).
    # A real retailer has a code and stores; a missing listings count
    # is unknown, not proof the feed is empty.
    chains["is_real"] = (chains["chain_code"] > 0) & (chains["stores"] > 0)
    # A feed that stopped publishing weeks ago still has "current" prices in
    # the API; they're left out of price comparisons.
    cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=LIVE_FEED_DAYS)
    chains["is_live"] = chains["is_real"] & (chains["feed_at"] >= cutoff)
    # Two feeds can end up with the same display name (a brand's main feed and
    # a small or leftover one). The biggest keeps the name; others are marked.
    chains = chains.sort_values(["is_real", "stores"], ascending=False, ignore_index=True)
    rank = chains.groupby("banner").cumcount()
    chains["legacy"] = np.where(
        rank == 0,
        chains["legacy"],
        np.where(
            rank == 1,
            chains["legacy"] + " (other feed)",
            chains["legacy"] + " (feed " + chains["sub_code"].astype(str) + ")",
        ),
    )
    chains.loc[rank >= 1, "banner"] = chains.loc[rank >= 1, "banner"] + (
        " (feed " + (rank[rank >= 1] + 1).astype(str) + ")"
    )
    ALIASES.clear()
    ALIASES.update(dict(zip(chains["legacy"], chains["banner"], strict=False)))
    ALIASES.update(
        {
            "Shufersal · Be": "Shufersal Be",
            "Paz Yellow · Yellow (old feed)": "Paz Yellow (old feed)",
        }
    )

    stores = pd.DataFrame(store_rows)
    stores = stores.merge(
        chains[["chain_id", "brand", "banner", "is_real"]], on="chain_id", how="left"
    )
    stores["last_seen"] = pd.to_datetime(stores["last_seen"], utc=True, errors="coerce")
    stores["city_key"] = stores["city"].map(norm_city)
    stores["city_en"] = stores["city_key"].map(_town_en())
    stores["city_en"] = stores["city_en"].fillna("")
    stores = stores.merge(
        chains[["chain_id", "is_live", "feed_at", "per_store"]].rename(
            columns={"per_store": "products"}
        ),
        on="chain_id",
        how="left",
    )
    stores["is_live"] = stores["is_live"].fillna(False).astype(bool)
    stores["store_en"] = np.where(
        stores["city_en"] != "", stores["banner"].fillna("") + ", " + stores["city_en"], ""
    )
    coords = city_coords()
    stores["lat"] = stores["city_key"].map(lambda c: coords.get(c, (np.nan, np.nan))[0])
    stores["lon"] = stores["city_key"].map(lambda c: coords.get(c, (np.nan, np.nan))[1])
    stores["area_id"] = stores["city_key"].map(_area_data()[2])
    _apply_filled_locations(stores)
    stores["dot_lat"], stores["dot_lon"] = _spread(stores)

    _frames_cache.clear()
    _frames_cache[frames_key] = (chains, stores)
    _publish_chain_freshness(chains)
    return chains, stores


def _apply_filled_locations(stores: pd.DataFrame) -> None:
    """Stores whose file gives no town the app can place get the town (or the street
    point) store_locations.py found for them. A store the file already places is never
    touched; filled ones are marked, and their file's own town stays in `city_feed`."""
    stores["city_feed"] = stores["city"]
    stores["location_source"] = np.where(stores["lat"].notna(), "feed", "none")
    stores["location_how"] = np.where(stores["lat"].notna(), "From the chain's file", "")
    try:
        fills = store_locations.load()
    except Exception:  # a broken cache file never takes the store list down
        log.exception("store locations: could not read the filled file")
        return
    if not fills:
        return
    town_areas = _area_data()[2]
    english = _town_en()
    for i in np.flatnonzero(
        stores["lat"].isna().to_numpy() & stores["store_id"].isin(fills).to_numpy()
    ):
        f = fills[stores["store_id"].iat[i]]
        col = stores.columns.get_loc
        stores.iat[i, col("lat")] = f["lat"]
        stores.iat[i, col("lon")] = f["lon"]
        stores.iat[i, col("area_id")] = store_locations.area_for(f, town_areas)
        if f.get("city_key"):
            stores.iat[i, col("city_key")] = f["city_key"]
            stores.iat[i, col("city")] = f.get("city") or f["city_key"]
            en = english.get(f["city_key"], "")
            stores.iat[i, col("city_en")] = en
            stores.iat[i, col("store_en")] = f"{stores['banner'].iat[i]}, {en}" if en else ""
        stores.iat[i, col("location_source")] = "filled"
        stores.iat[i, col("location_how")] = "Filled in: " + store_locations.METHOD_LABEL.get(
            f.get("method", ""), "open data"
        )


# Median live chain feed, as last seen by this process. The footer dates
# every price page from it without triggering a fetch of its own; the
# stale tail is counted alongside so it stays visible.
_median_live_feed_at: pd.Timestamp | None = None
_live_feed_count = 0
_live_feeds_over_36h = 0


def price_age_label() -> str:
    """One honest line dating the prices by the median counted feed."""
    if _median_live_feed_at is None:
        return "Price feed age unknown yet."
    age = ago(_median_live_feed_at)
    warn = (
        " Some prices may be out of date."
        if pd.Timestamp.now(tz="UTC") - _median_live_feed_at > pd.Timedelta(hours=36)
        else ""
    )
    tail = (
        f" {_live_feeds_over_36h} of {_live_feed_count} live feeds are over 36h old."
        if _live_feeds_over_36h
        else ""
    )
    return (
        f"Median chain feed still counted was published {age}; "
        f"feeds silent for over {LIVE_FEED_DAYS} days are left out.{tail}{warn}"
    )


def _publish_chain_freshness(chains: pd.DataFrame) -> None:
    """Median live chain feed, with the stale tail counted in the note.

    Oldest-of-live against a 36 h threshold could never pass: a feed counts
    as live for LIVE_FEED_DAYS (7), so one small chain silent for two days
    marked the whole site stale while the median feed was ~11 h old. The
    median is the site's typical price age; the note still names how many
    live feeds are over 36 h and how old the oldest is, so the tail is
    visible without crying wolf. Eilat prices stay in the medians; the
    pages say so."""
    global _median_live_feed_at, _live_feed_count, _live_feeds_over_36h
    try:
        import freshness

        live = chains[chains["is_live"]] if "is_live" in chains.columns else chains.iloc[0:0]
        feed_at = live["feed_at"].dropna() if "feed_at" in live.columns else live.iloc[0:0]
        # Defence in depth: a future-dated feed never enters the median,
        # so the published freshness can never sit ahead of now.
        horizon = pd.Timestamp.now(tz="UTC") + pd.Timedelta(seconds=FUTURE_SKEW_SEC)
        feed_at = feed_at[feed_at <= horizon]
        if feed_at.empty:
            _median_live_feed_at = None
            _live_feed_count = 0
            _live_feeds_over_36h = 0
            freshness.publish(None, "no live chain feed", 36 * 3600)
            return
        median = feed_at.median()
        oldest = feed_at.min()
        now = pd.Timestamp.now(tz="UTC")
        over_36 = int((now - feed_at > pd.Timedelta(hours=36)).sum())
        oldest_h = (now - oldest).total_seconds() / 3600
        _median_live_feed_at = pd.Timestamp(median)
        _live_feed_count = len(feed_at)
        _live_feeds_over_36h = over_36
        note = (
            f"median of {len(feed_at)} live chain feeds; "
            f"{over_36} over 36h old, oldest {oldest_h:.0f}h"
        )
        freshness.publish(median.to_pydatetime(), note, 36 * 3600)
    except (OSError, ValueError, TypeError):
        return

def _spread(stores: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Dot positions: the stores of one town fanned out around its centre (a
    sunflower spiral), since the feeds give a town, not a street position."""
    lat, lon = stores["lat"].copy(), stores["lon"].copy()
    golden = math.pi * (3 - math.sqrt(5))
    for _, idx in stores.groupby("city_key").indices.items():
        n = len(idx)
        if n < 2:
            continue
        for k, i in enumerate(idx):
            r = 0.0011 * math.sqrt(k + 0.5)  # degrees: about 120 m per sqrt(store)
            a = k * golden
            lat.iat[i] = lat.iat[i] + r * math.sin(a)
            lon.iat[i] = lon.iat[i] + r * math.cos(a) * 1.18
    return lat, lon


_frames_cache: dict[tuple, tuple[pd.DataFrame, pd.DataFrame]] = {}
ALIASES: dict[str, str] = {}  # banner name used by older cache files -> current name


def chains_df() -> pd.DataFrame:
    return _chains_and_stores()[0]


def stores_df() -> pd.DataFrame:
    return _chains_and_stores()[1]


def brands_df(live_only: bool = False) -> pd.DataFrame:
    """One row per retail group (chain code). With live_only, feeds that have
    stopped publishing (see LIVE_FEED_DAYS) are left out of every count."""
    ch = chains_df()
    ch = ch[ch["is_live"] if live_only else ch["is_real"]]
    st = stores_df()
    st = st[st["is_live"] if live_only else (st["is_real"] == True)]  # noqa: E712
    cities = st[st["city_key"] != ""].groupby("brand")["city_key"].nunique()
    out = (
        ch.groupby("brand")
        .agg(
            stores=("stores", "sum"),
            listings=("listings", "sum"),
            banners=("chain_id", "count"),
            last_update=("feed_at", "max"),
        )
        .reset_index()
    )
    out["cities"] = out["brand"].map(cities).fillna(0).astype(int)
    out["per_store"] = (out["listings"] / out["stores"].where(out["stores"] > 0)).round(0)
    return out.sort_values("stores", ascending=False, ignore_index=True)


# ===========================================================================
#  Products: search, barcode, cross-chain prices
# ===========================================================================

_LEADING_JUNK = re.compile(r"^[\s#*'\"`.\-–_~!]+")
_DIGITS = re.compile(r"^\d{6,14}$")


def is_barcode(text: str) -> bool:
    return bool(_DIGITS.match(text.strip()))


class _PartialSearch(Exception):
    """Some later search pages failed. Carries the items that did load; never cached."""

    def __init__(self, items: list[dict]):
        super().__init__("search answered only in part")
        self.items = items


def _search_pages(query: str, store_id: str | None) -> tuple[list[dict], bool]:
    """Fetch the search pages in parallel. The first page must answer (its error is raised);
    a later page that times out or fails is skipped. Returns (items, complete)."""
    offsets = [i * SEARCH_PAGE_SIZE for i in range(SEARCH_PAGES if store_id is None else 1)]

    def page(offset: int) -> list[dict] | None:
        try:
            reply = client().search(query, limit=SEARCH_PAGE_SIZE, offset=offset, store_id=store_id)
        except OSMError as err:
            if offset == 0:
                raise
            log.warning("search page at offset %d for %r failed: %s", offset, query, err)
            return None
        return reply.get("items") or []

    with ThreadPoolExecutor(len(offsets)) as ex:
        pages = list(ex.map(page, offsets))
    items = [item for p in pages if p is not None for item in p]
    return items, all(p is not None for p in pages)


def search_cache_name(query: str, store_id: str | None = None) -> str:
    """The cache file that holds one search's answer. This app writes it and the read-only Basket
    Map API reads it, so both name it through this function."""
    key = f"{store_id or ''}\x1f{query.strip()}".encode("utf-8")
    return "search_" + hashlib.sha1(key).hexdigest() + ".json"


def _save_search(query: str, store_id: str | None, items: list[dict]) -> None:
    """Keep a complete search on disk, so the read-only API can answer it without the upstream."""
    name = search_cache_name(query, store_id)
    if READ_ONLY_CACHE:
        # These items were read back from that file; rewriting them would reset its fetch
        # time and hide how old the answer is. Serve them, marked stale once past the TTL so
        # a copy this app refreshes is picked up soon instead of after a whole TTL.
        fetched_at = source_fetched_at(name)
        if fetched_at is None or time.time() - fetched_at > TTL_SEARCH:
            _stale.used = True
        return
    try:
        _disk_write(name, items)
    except OSError as err:
        log.warning("could not save the search for %r: %s", query, err)


@cached(TTL_SEARCH, maxsize=256)
def _search_raw(query: str, store_id: str | None) -> list[dict]:
    items, complete = _search_pages(query, store_id)
    if not complete:
        raise _PartialSearch(items)  # `cached` does not keep exceptions, so this is not cached
    _save_search(query, store_id, items)
    return items


def _search_any(query: str, store_id: str | None) -> tuple[list[dict], bool]:
    """Cached search that may return a partial answer: (items, complete)."""
    try:
        return _search_raw(query, store_id), True
    except _PartialSearch as partial:
        return partial.items, False


def refresh_search(query: str) -> list[dict]:
    """Synchronously collect one search into the saved cache, for background jobs.

    The page path (`raw_search_items`) is stale-while-revalidate: past the TTL it
    returns the old answer at once and refreshes behind the reader, so a job
    calling it cannot tell whether the upstream answered or 504'd. This waits.
    A saved copy still inside TTL_SEARCH is returned as-is with no upstream
    call, so the TTL still bounds load. Raises OSMError when the search did
    not answer in full; a partial answer is never saved over the old copy.
    """
    query = query.strip()
    name = search_cache_name(query)
    fetched = disk_fetched_at(name)
    if fetched is not None and 0 <= time.time() - fetched <= TTL_SEARCH:
        saved = _disk_read(name, None)
        if saved is not None:
            return saved
    items, complete = _search_pages(query, None)
    if not complete:
        raise OSMError("the search answered only in part")
    _save_search(query, None, items)
    return items


def refresh_prices(barcode: int) -> bool:
    """Synchronously collect one barcode's cross-chain prices into the saved
    cache. True when the saved copy is inside TTL_PRICES afterwards (already
    fresh, or just fetched); False when the upstream failed and only a stale
    copy remains. Like refresh_search, this waits instead of serving stale
    while a background thread retries unseen."""
    name = f"xchain_{int(barcode)}.json"
    fetched = disk_fetched_at(name)
    if fetched is not None and 0 <= time.time() - fetched <= TTL_PRICES:
        return True
    try:
        _with_disk(name, TTL_PRICES, lambda: client().cross_chain(int(barcode)))
    except OSMError as err:
        log.warning("collecting prices for %s failed: %s", barcode, err)
        return False
    fetched = disk_fetched_at(name)
    return fetched is not None and 0 <= time.time() - fetched <= TTL_PRICES


def collect_prices(barcode: int) -> str:
    """Collect one barcode for the on-demand queue: 'ready' when prices are
    saved, 'not_found' only when the upstream itself 404s the barcode.
    Other upstream failures raise, so the queue retries instead of
    recording a false not-found. A stale saved copy counts as ready —
    it is real prices with a real date, and the TTL refresh paths keep
    it current; a 404 with a stale copy still serves the copy."""
    name = f"xchain_{int(barcode)}.json"
    fetched = disk_fetched_at(name)
    if fetched is not None and 0 <= time.time() - fetched <= TTL_PRICES:
        return "ready"
    try:
        _with_disk(name, TTL_PRICES, lambda: client().cross_chain(int(barcode)))
    except OSMNotFound:
        return "ready" if _disk_read(name, None) is not None else "not_found"
    return "ready"


def collect_search(query: str) -> str:
    """Collect one search term for the on-demand queue: 'ready' when the
    search answered (even with products), 'not_found' when it answered
    with nothing. Upstream failure raises for queue retry."""
    items = refresh_search(query)
    return "ready" if items else "not_found"


def raw_search_items(query: str) -> list[dict]:
    """Every search hit for `query` across all chains, one row per chain feed,
    with the pack fields the per-kilo maths needs. Raises OSMError if any page failed."""
    query = query.strip()
    if not query:
        return []
    items, complete = _search_any(query, None)
    if not complete:
        raise OSMError("the search answered only in part")
    return items


def _best_name(names: list[str]) -> str:
    cleaned = [_LEADING_JUNK.sub("", n).strip() for n in names if n]
    cleaned = [n for n in cleaned if n] or [n for n in names if n] or [""]
    # Many feeds cut names at 20 characters; among the five most common
    # spellings, the longest is usually the complete, most descriptive one.
    common = [n for n, _ in Counter(cleaned).most_common(5)]
    return max(common, key=len)


def search_products(query: str, store_id: str | None = None) -> pd.DataFrame:
    """Unique products matching `query`, most widely listed first.

    The API matches substrings and returns them alphabetically, one row per
    chain feed; grouping by barcode and counting feeds puts the products that
    most chains carry on top."""
    query = " ".join(query.split())[:60]
    if not query:
        return pd.DataFrame()
    if is_barcode(query):
        prod = product_info(int(query))  # cached, unlike a direct client call
        if not prod:
            return pd.DataFrame()
        return pd.DataFrame(
            [
                {
                    "barcode": int(prod.get("productBarcode") or query),
                    "name": _best_name([prod.get("productName", "")]),
                    "manufacturer": prod.get("manufacturerOrImporterName") or "",
                    "feeds": 1,
                    "score": 1.0,
                }
            ]
        )

    items, complete = _search_any(query, store_id)
    rows = [it for it in items if int(it.get("productBarcode") or 0) >= 10_000_000]
    if not rows:
        empty = pd.DataFrame()
        empty.attrs["complete"] = complete
        return empty
    df = pd.DataFrame(rows)
    q = query.lower()
    out = (
        df.groupby("productBarcode")
        .agg(
            names=("productName", list),
            feeds=("productName", "size"),
            manufacturer=(
                "manufacturerOrImporterName",
                lambda s: next((m for m in s if m and m not in PLACEHOLDER_NAMES), ""),
            ),
        )
        .reset_index()
        .rename(columns={"productBarcode": "barcode"})
    )
    out["name"] = out["names"].map(_best_name)
    starts = out["name"].str.lower().str.startswith(q)
    word = out["name"].str.lower().str.contains(rf"(?:^|\s){re.escape(q)}", regex=True)
    out["score"] = out["feeds"] * (1 + starts.astype(int) + word.astype(int))
    out = out.sort_values(["score", "feeds"], ascending=False, ignore_index=True)
    result = out[["barcode", "name", "manufacturer", "feeds", "score"]]
    result.attrs["complete"] = complete  # False when some chain pages did not answer in time
    return result


@cached(TTL_SEARCH, maxsize=512)
def product_info(barcode: int) -> dict:
    try:
        return client().barcode(barcode)
    except OSMNotFound:
        return {}


@cached(TTL_PRICES, maxsize=160)
def _cross_chain_raw(barcode: int) -> dict:
    # Every barcode's answer is saved, not only the staples', so the read-only API can serve the
    # products this app has priced. Each saved answer is about 300 KB.
    fetch = lambda: client().cross_chain(barcode)  # noqa: E731
    return _with_disk(f"xchain_{barcode}.json", TTL_PRICES, fetch)


@dataclass
class ProductPrices:
    barcode: int
    name: str
    manufacturer: str
    stores: pd.DataFrame  # one row per store, outliers removed
    outliers: pd.DataFrame  # rows dropped as unit mix-ups
    typical: float = float("nan")  # median across stores
    chains: pd.DataFrame = field(default_factory=pd.DataFrame)  # per banner

    @property
    def empty(self) -> bool:
        return self.stores.empty


@cached(TTL_PRICES, maxsize=160)
def product_prices(barcode: int) -> ProductPrices:
    """Every store's current shelf price for one barcode, cleaned and joined
    to the store directory."""
    return prices_from_raw(int(barcode), _cross_chain_raw(int(barcode)))


def prices_from_raw(barcode: int, raw: dict) -> ProductPrices:
    """ProductPrices from a cross-chain API answer (shared with the
    background jobs, which fetch outside the page cache)."""
    if not isinstance(raw.get("chainComparison"), list):
        # A renamed answer shape is a feed failure, not "no store sells this".
        raise ValueError("price answer had no chainComparison list")
    rows = []
    for ch in raw["chainComparison"]:
        for sp in ch.get("storePrices") or []:
            rows.append(
                {
                    "chain_id": ch.get("chainId"),
                    "store_id": sp.get("storeId"),
                    "store_name_feed": _clean_name(sp.get("storeName")),
                    "store_number": sp.get("storeNumber"),
                    "city_feed": _clean_name(sp.get("city")),
                    "price": float(sp.get("totalPrice") or 0),
                    "unit_price": float(sp.get("unitPrice") or 0),
                    "last_changed": sp.get("lastUpdated"),
                }
            )
    if rows and not any(r["price"] > 0 for r in rows):
        raise ValueError("price answer carried store rows but no readable prices")
    name = _best_name([raw.get("productName") or ""]) or STAPLE_LABELS.get(
        int(barcode), str(barcode)
    )
    empty = pd.DataFrame()
    if not rows:
        return ProductPrices(int(barcode), name, raw.get("manufacturer") or "", empty, empty)

    df = pd.DataFrame(rows)
    live = set(chains_df().loc[lambda c: c["is_live"], "chain_id"])
    df = df[(df["price"] > 0) & df["chain_id"].isin(live)]
    df["last_changed"] = pd.to_datetime(df["last_changed"], utc=True, errors="coerce")
    # One row per store: a duplicated store would double-weight the median and
    # could win "cheapest" with its older copy.
    df = df.sort_values("last_changed").drop_duplicates("store_id", keep="last")
    med = float(df["price"].median()) if not df.empty else float("nan")
    is_out = (df["price"] < med * OUTLIER_LOW) | (df["price"] > med * OUTLIER_HIGH)
    outliers, df = df[is_out], df[~is_out]

    st = stores_df()[
        [
            "store_id",
            "store_name",
            "address",
            "city",
            "city_key",
            "area_id",
            "lat",
            "lon",
            "dot_lat",
            "dot_lon",
            "brand",
            "banner",
            "city_en",
            "store_en",
            "feed_at",
            "products",
        ]
    ]
    df = df.merge(st, on="store_id", how="left")
    ch = chains_df().set_index("chain_id")
    # Stores missing from the directory still have a chain; fill from it.
    df["brand"] = df["brand"].fillna(df["chain_id"].map(ch["brand"]))
    df["banner"] = df["banner"].fillna(df["chain_id"].map(ch["banner"]))
    df["store_name"] = df["store_name"].fillna(df["store_name_feed"])
    df["city"] = df["city"].fillna(df["city_feed"].map(norm_city)).fillna("")
    df["city_key"] = df["city_key"].fillna(df["city"].map(norm_city))
    df["city_en"] = df["city_en"].fillna(df["city"].map(town_en)).fillna("")
    df["store_en"] = df["store_en"].fillna("")
    df["area_id"] = df["area_id"].fillna(df["city_key"].map(_area_data()[2]))
    df = df.drop(columns=["store_name_feed", "city_feed"]).sort_values("price", ignore_index=True)

    typical = float(df["price"].median()) if not df.empty else float("nan")
    chains = banner_summary(df, typical)
    return ProductPrices(
        int(barcode), name, raw.get("manufacturer") or "", df, outliers, typical, chains
    )


def banner_summary(df: pd.DataFrame, typical: float) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    out = (
        df.groupby(["banner", "brand"])
        .agg(
            stores=("store_id", "nunique"),
            min=("price", "min"),
            median=("price", "median"),
            max=("price", "max"),
        )
        .reset_index()
    )
    out["vs_typical"] = (out["median"] / typical - 1) * 100
    return out.sort_values(["median", "min"], ignore_index=True)


def many_product_prices(barcodes: list[int], workers: int = 6) -> dict[int, ProductPrices]:
    """Fetch several barcodes in parallel. Failed ones are left out."""

    def one(bc: int) -> tuple[int, ProductPrices | None]:
        try:
            return bc, product_prices(bc)
        except OSMError as exc:
            log.warning("prices for %s failed: %s", bc, exc)
            return bc, None

    with ThreadPoolExecutor(max(1, min(workers, len(barcodes)))) as ex:
        return {bc: pp for bc, pp in ex.map(one, barcodes) if pp is not None}


def area_prices(pp: ProductPrices) -> pd.DataFrame:
    """Cheapest and typical price per municipal area."""
    df = pp.stores.dropna(subset=["area_id"])
    if df.empty:
        return pd.DataFrame()
    cheapest = df.loc[
        df.groupby("area_id")["price"].idxmin(), ["area_id", "banner", "store_name", "city"]
    ]
    out = (
        df.groupby("area_id")
        .agg(
            stores=("store_id", "nunique"),
            min=("price", "min"),
            median=("price", "median"),
            places=("city", _localities),
        )
        .reset_index()
        .merge(
            cheapest.rename(
                columns={
                    "banner": "cheapest_banner",
                    "store_name": "cheapest_store",
                    "city": "cheapest_city",
                }
            ),
            on="area_id",
            how="left",
        )
        .merge(area_meta(), on="area_id", how="left")
    )
    out["vs_typical"] = (out["median"] / pp.typical - 1) * 100
    return out.sort_values("stores", ascending=False, ignore_index=True)


# ===========================================================================
#  Promotions
# ===========================================================================


@cached(TTL_PROMOS, maxsize=600)
def _promos_raw(barcode: int, chain_id: str) -> list[dict]:
    return client().promotions(barcode, chain_id=chain_id).get("promotions") or []


def _parse_ts(text: str | None) -> pd.Timestamp:
    return pd.to_datetime(text, utc=True, errors="coerce")


_BUY_GET = re.compile(r"(\d+)\s*\+\s*(\d+)")


def _deal_unit_price(desc: str, qty: int, pay: float, shelf: float) -> float:
    """Effective price per unit. Feeds publish `pay` either as the total for
    `qty` units ("3 for ₪14") or, for buy-X-get-Y deals, as the unit price."""
    if pay <= 0:
        return np.nan
    m = _BUY_GET.search(desc)
    if m and np.isfinite(shelf) and pay <= shelf * 1.05:
        buy, free = int(m.group(1)), int(m.group(2))  # "4+1": pay for 4, take 5
        return pay * buy / (buy + free) if buy + free > 0 else pay
    return pay / qty


def product_promotions(
    pp: ProductPrices,
    max_chains: int = 16,
    fetch: Callable[[int, str], list[dict]] | None = None,
    workers: int = 6,
) -> pd.DataFrame:
    """Current deals on this product, per banner. Banners are queried one by one
    (the API attributes deals only when filtered by chain), biggest first."""
    if pp.empty:
        return pd.DataFrame()
    top = (
        pp.stores.groupby("chain_id")["store_id"]
        .nunique()
        .sort_values(ascending=False)
        .head(max_chains)
        .index.tolist()
    )
    fetch = fetch or _promos_raw
    failed: list[str] = []

    def one(cid: str) -> tuple[str, list[dict]]:
        try:
            return cid, fetch(pp.barcode, cid)
        except OSMError:
            failed.append(cid)
            return cid, []

    with ThreadPoolExecutor(workers) as ex:
        results = list(ex.map(one, top))

    ch = chains_df().set_index("chain_id")
    banner_median = pp.stores.groupby("chain_id")["price"].median()
    now = pd.Timestamp.now(tz="UTC")
    rows = []
    for cid, promos in results:
        for p in promos:
            end = _parse_ts(p.get("promotion_end_datetime"))
            if pd.notna(end) and end < now:
                continue
            items = [
                it
                for g in p.get("promotion_groups") or []
                for it in g.get("promotion_items") or []
                if str(it.get("product_barcode")) == str(pp.barcode)
            ]
            item = items[0] if items else {}
            qty = max(int(item.get("min_quantity") or p.get("minimum_quantity_for_promo") or 1), 1)
            pay = float(item.get("discounted_price") or 0)
            shelf = float(banner_median.get(cid, np.nan))
            desc = (p.get("promotion_description") or "").strip()
            per_unit = _deal_unit_price(desc, qty, pay, shelf)
            is_item_deal = bool(
                pay > 0
                and np.isfinite(shelf)
                and per_unit < shelf * 0.995
                and per_unit > shelf * 0.05
            )
            kind = (
                "Coupon"
                if "קופון" in desc
                else ("Club" if (p.get("clubs") or "").strip() or "מועדון" in desc else "Deal")
            )
            rows.append(
                {
                    "chain_id": cid,
                    "banner": ch["banner"].get(cid, cid),
                    "deal": desc,
                    "kind": kind,
                    "buy": qty,
                    "pay": pay if pay > 0 else np.nan,
                    "per_unit": per_unit,
                    "shelf": shelf,
                    "saving_pct": (1 - per_unit / shelf) * 100 if is_item_deal else np.nan,
                    "item_deal": is_item_deal,
                    "min_basket": float(p.get("minimum_purchase_amount") or 0) or np.nan,
                    "ends": end,
                }
            )
    if not rows:
        empty = pd.DataFrame()
        empty.attrs.update(failed=len(failed), asked=len(top))
        return empty
    df = pd.DataFrame(rows)
    # The same deal is published once per branch; count branches instead.
    keys = ["chain_id", "banner", "deal", "kind", "buy", "pay", "item_deal"]
    out = (
        df.groupby(keys, dropna=False)
        .agg(
            branches=("deal", "size"),
            per_unit=("per_unit", "first"),
            shelf=("shelf", "first"),
            saving_pct=("saving_pct", "first"),
            min_basket=("min_basket", "first"),
            ends=("ends", "max"),
        )
        .reset_index()
    )
    out = out.sort_values(["item_deal", "per_unit"], ascending=[False, True], ignore_index=True)
    # how many chain lookups failed, so a job can tell an outage from "no deals"
    out.attrs.update(failed=len(failed), asked=len(top))
    return out


# ===========================================================================
#  Basket
# ===========================================================================


@dataclass
class BasketResult:
    items: pd.DataFrame  # one row per basket item: typical, cheapest banner, stores selling it
    stores: pd.DataFrame  # one row per store: total (own prices), est_total, carried, missing
    lines: pd.DataFrame  # store_id x item id -> line price (best option x qty)
    typical_total: float
    n_items: int
    option_names: pd.DataFrame | None = None  # store_id x item id -> chosen option's name


def banner_baskets(stores: pd.DataFrame, typical_total: float) -> pd.DataFrame:
    """Per banner: spread of its stores' estimated basket totals."""
    if stores.empty:
        return pd.DataFrame()
    out = (
        stores.groupby(["banner", "brand"])
        .agg(
            stores=("store_id", "count"),
            min=("est_total", "min"),
            median=("est_total", "median"),
            max=("est_total", "max"),
            carried=("carried", "median"),
        )
        .reset_index()
        .sort_values("median", ignore_index=True)
    )
    out["vs_typical"] = (out["median"] / typical_total - 1) * 100
    return out


_STORE_META = ["store_id", "store_name", "banner", "brand", "city", "area_id", "address"]


def _product_lines(item: dict, prices: dict[int, ProductPrices]) -> tuple[pd.DataFrame, float]:
    """Per store, the cheapest of the item's interchangeable barcodes."""
    parts = []
    typicals = []
    for bc in item["barcodes"]:
        pp = prices.get(int(bc))
        if pp is None or pp.empty:
            continue
        typicals.append(pp.typical)
        part = pp.stores[_STORE_META + ["price"]].copy()
        part["option"] = pp.name
        parts.append(part)
    if not parts:
        return pd.DataFrame(), np.nan
    long = pd.concat(parts, ignore_index=True).sort_values("price")
    best = long.drop_duplicates("store_id")
    return best, float(np.nanmin(typicals)) if len(parts) > 1 else typicals[0]


def _produce_lines(item: dict, produce_std: pd.DataFrame | None) -> tuple[pd.DataFrame, float, str]:
    """Per store, the cheapest everyday variety of a fruit or vegetable."""
    if produce_std is None or produce_std.empty:
        return pd.DataFrame(), np.nan, "kg"
    g = produce_std[produce_std["key"] == item["key"]]
    if g.empty:
        return pd.DataFrame(), np.nan, "kg"
    g = g.sort_values("price").drop_duplicates("store_id")
    g = g.assign(option=g["name"])
    return g[_STORE_META + ["price", "option"]], float(g["price"].median()), str(g["basis"].iloc[0])


def compute_basket(
    basket: list[dict], prices: dict[int, ProductPrices], produce_std: pd.DataFrame | None = None
) -> BasketResult:
    """basket items: {'id', 'label', 'qty', 'kind': 'product'|'produce',
    'barcodes': [...], 'key': produce key}.

    An item with several barcodes is "any of these": each store is charged
    for the cheapest one it lists. Fruit and vegetables are priced per kilo
    (or per unit) from the produce data. Few stores list every item of a long
    basket, so each store also gets an estimated total: its own prices for
    what it lists plus the national typical price for what it doesn't."""
    lines, item_rows = [], []
    for it in basket:
        qty = float(it.get("qty") or 1)
        if it.get("kind") == "produce":
            best, typical, basis = _produce_lines(it, produce_std)
            unit = "kg" if basis == "kg" else "unit"
        else:
            best, typical = _product_lines(it, prices)
            unit = "×"
        row = {
            "id": it["id"],
            "label": it["label"],
            "qty": qty,
            "unit": unit,
            "typical": typical,
            "line_typical": typical * qty if np.isfinite(typical) else np.nan,
            "options": len(it.get("barcodes") or []) or 1,
            "cheapest_banner": "—",
            "cheapest_price": np.nan,
            "stores": 0,
        }
        if not best.empty:
            by_banner = best.groupby("banner")["price"].median().sort_values()
            row.update(
                cheapest_banner=by_banner.index[0],
                cheapest_price=float(by_banner.iloc[0]),
                stores=int(best["store_id"].nunique()),
            )
            part = best.copy()
            part["item"] = it["id"]
            part["line"] = part["price"] * qty
            lines.append(part)
        item_rows.append(row)

    items = pd.DataFrame(item_rows)
    # Items no store prices right now can't be compared, so they don't count.
    n_items = int((items["stores"] > 0).sum()) if not items.empty else 0
    typical_total = float(items["line_typical"].sum(min_count=1)) if not items.empty else np.nan
    if not lines:
        return BasketResult(items, pd.DataFrame(), pd.DataFrame(), typical_total, n_items)

    long = pd.concat(lines, ignore_index=True).drop_duplicates(["store_id", "item"])
    stores = (
        long.groupby("store_id")
        .agg(
            store_name=("store_name", "first"),
            banner=("banner", "first"),
            brand=("brand", "first"),
            city=("city", "first"),
            area_id=("area_id", "first"),
            address=("address", "first"),
            total=("line", "sum"),
            carried=("item", "nunique"),
            have=("item", lambda s: set(s)),
        )
        .reset_index()
    )
    priced = set(items.loc[items["stores"] > 0, "id"])
    labels = {it["id"]: it["label"] for it in basket if it["id"] in priced}
    typical_line = {
        r.id: float(r.line_typical) for r in items.itertuples() if np.isfinite(r.line_typical)
    }
    all_items = set(labels)
    stores["missing"] = stores["have"].map(
        lambda have: ", ".join(labels[i] for i in labels if i not in have)
    )
    stores["filled"] = stores["have"].map(
        lambda have: sum(typical_line.get(i, 0.0) for i in all_items - have)
    )
    stores["est_total"] = stores["total"] + stores["filled"]
    stores = stores.drop(columns="have").sort_values(
        ["est_total", "carried"], ascending=[True, False], ignore_index=True
    )
    matrix = long.pivot_table(index="store_id", columns="item", values="line", aggfunc="min")
    option_names = long.pivot_table(
        index="store_id", columns="item", values="option", aggfunc="first"
    )
    return BasketResult(items, stores, matrix, typical_total, n_items, option_names)


DEFAULT_TOWN = "תל אביב יפו"  # Tel Aviv-Yafo: where the owner shops; visitors can clear it


def town_default(raw: str | None, towns) -> list:
    """Towns for a fresh session: the share link's towns if it carries any
    (?town=...; empty means anywhere), else Tel Aviv-Yafo. Old links
    without the parameter keep opening on Tel Aviv."""
    if raw is None:
        return [DEFAULT_TOWN] if DEFAULT_TOWN in towns else []
    return [t for t in str(raw).split("|") if t in towns]


def comparison_pool(
    local: pd.DataFrame, min_items: int, n_items: int, min_stores: int = 3
) -> tuple[pd.DataFrame, int]:
    """Stores to compare, stepping the carry requirement down if needed.

    A strict threshold can leave a single store, and crowning it
    "cheapest" when nothing was compared against it is misleading.
    If fewer than ``min_stores`` stores carry at least ``min_items``
    items, lower the requirement one item at a time — down to half
    the basket (rounded up), so a winner still lists most of it —
    until enough stores qualify or the floor is reached. Items a
    store does not list are already counted at typical prices in
    ``est_total``, so stores stay comparable across thresholds.
    Returns (pool sorted cheapest first, requirement actually used);
    the caller must label any step-down and any still-tiny pool.
    """
    floor = max(1, -(-n_items // 2)) if n_items > 1 else 1
    used = max(min_items, 1)
    while True:
        pool = local[local["carried"] >= used].sort_values(
            ["est_total", "carried"], ascending=[True, False]
        )
        if len(pool) >= min_stores or used <= floor:
            return pool, used
        used -= 1


def best_pick(res: BasketResult, pool: pd.DataFrame) -> dict | None:
    """One best pick from a compared pool, with an honest per-item breakdown.

    The winner is the lowest estimated total (ties: carries more items).
    Each breakdown row says whether the price is the store's own listed
    price, filled at the national typical price because the store does
    not list the item, or unpriced everywhere (left out of the total).
    Items with several interchangeable barcodes are charged at the
    cheapest one the store lists; the row names that option and says
    it was the cheapest of the item's options. Delivery fees are
    not in the price data, so totals are shelf (pickup) prices only.
    """
    if pool.empty or res.items.empty:
        return None
    ranked = pool.sort_values(["est_total", "carried"], ascending=[True, False])
    best = ranked.iloc[0]
    sid = best["store_id"]
    own = res.lines.loc[sid] if sid in res.lines.index else pd.Series(dtype=float)
    names = (
        res.option_names.loc[sid]
        if res.option_names is not None and sid in res.option_names.index
        else pd.Series(dtype=object)
    )
    rows = []
    for r in res.items.itertuples():
        line_own = float(own.get(r.id, np.nan))
        if np.isfinite(line_own):
            status, line = "store price", line_own
            if int(r.options) > 1:
                chosen = names.get(r.id)
                status = f"store price — cheapest of {int(r.options)} options"
                if isinstance(chosen, str) and chosen.strip():
                    status += f": {chosen.strip()}"
        elif np.isfinite(r.line_typical):
            status, line = "not listed here — counted at typical price", float(r.line_typical)
        else:
            status, line = "no current price anywhere — left out", float("nan")
        rows.append(
            {
                "item": r.label,
                "qty": float(r.qty),
                "unit": r.unit,
                "line": line,
                "typical_line": float(r.line_typical),
                "status": status,
                "options": int(r.options),
            }
        )
    breakdown = pd.DataFrame(rows)
    return {
        "store": best,
        "breakdown": breakdown,
        "total": float(best["est_total"]),
        "own_total": float(best["total"]),
        "filled_total": float(best["filled"]),
        "carried": int(best["carried"]),
        "compared": int(len(pool)),
        "n_items": int(res.n_items),
        "typical_total": float(res.typical_total),
        "saving_vs_typical": float(res.typical_total - best["est_total"]),
        "delivery_included": False,
    }


def best_store_pairs(res: BasketResult, pool: pd.DataFrame, top: int = 10) -> pd.DataFrame:
    """Split the basket between two stores in the same town: each item from
    whichever of the two sells it cheaper. Returns the best pairs and how
    much they save over the cheapest single store in that town."""
    if res.lines.empty or pool.empty:
        return pd.DataFrame()
    item_ids = list(res.lines.columns)
    typ = res.items.set_index("id").reindex(item_ids)["line_typical"].to_numpy(dtype=float)
    labels = res.items.set_index("id").reindex(item_ids)["label"].tolist()
    out = []
    for city, grp in pool[pool["city"] != ""].groupby("city"):
        grp = grp.sort_values("est_total").head(80)
        if len(grp) < 2:
            continue
        m = res.lines.reindex(grp["store_id"]).to_numpy(dtype=float)  # S x I
        n = len(grp)
        ia, ib = np.triu_indices(n, k=1)
        a, b = m[ia], m[ib]  # P x I
        best = np.fmin(a, b)
        covered = np.isfinite(best)
        total = np.where(covered, best, typ).sum(axis=1)
        single = float(grp["est_total"].min())
        k = int(np.argmin(total))
        if total[k] >= single - 0.5:
            continue
        ra, rb = grp.iloc[ia[k]], grp.iloc[ib[k]]
        from_a = [
            labels[j]
            for j in range(len(item_ids))
            if np.isfinite(a[k, j]) and (not np.isfinite(b[k, j]) or a[k, j] <= b[k, j])
        ]
        from_b = [
            labels[j]
            for j in range(len(item_ids))
            if np.isfinite(b[k, j]) and (not np.isfinite(a[k, j]) or b[k, j] < a[k, j])
        ]
        out.append(
            {
                "city": city,
                "total": float(total[k]),
                "single": single,
                "save": single - float(total[k]),
                "covered": int(covered[k].sum()),
                "store_a": f"{ra['banner']} · {ra['store_name']}",
                "store_b": f"{rb['banner']} · {rb['store_name']}",
                "items_a": len(from_a),
                "items_b": len(from_b),
                "list_a": ", ".join(from_a),
                "list_b": ", ".join(from_b),
            }
        )
    if not out:
        return pd.DataFrame()
    return pd.DataFrame(out).sort_values("total", ignore_index=True).head(top)


# ===========================================================================
#  Staples price index
# ===========================================================================


def staples_prices(block: bool = True) -> dict[int, ProductPrices] | None:
    """Prices for the staples basket. With block=False, returns None unless
    every staple is already cached (so a page can show a placeholder)."""
    barcodes = [bc for bc, _, _ in STAPLES]
    if not block and any(_cross_chain_raw.peek(bc) is None for bc in barcodes):
        return None
    return many_product_prices(barcodes)


def long_price_history(
    stores: pd.DataFrame,
    *,
    today: pd.Timestamp | None = None,
    min_stores: int = 100,
    min_share: float = 0.10,
    start: pd.Timestamp | str | None = None,
) -> pd.DataFrame:
    """A staple's longer-run monthly typical shelf price, from the stores'
    current prices and the day each store last changed its price.

    A store whose price last changed before a month's end still had that price on
    that date, so each point is the median of the stores on record by then. Old
    months with too few such stores (under `min_stores` or `min_share` of today's
    stores) are left out, so the line only starts once there is reasonable
    coverage. This is not a full observation of every store's past price: a store
    that changed its price since then is absent from earlier months.

    `low_coverage` is True when a month has fewer stores than 10% of today's
    stores; callers can render that part dashed. `start` can floor the series
    when older coverage is too thin to chart.
    """
    cols = ["date", "typical", "stores", "low_coverage"]
    if stores is None or stores.empty or not {"price", "last_changed"} <= set(stores.columns):
        return pd.DataFrame(columns=cols)
    df = stores[["price", "last_changed"]].copy()
    if "store_id" in stores.columns:
        df["store_id"] = stores["store_id"].to_numpy()
    else:
        df["store_id"] = range(len(df))
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["last_changed"] = pd.to_datetime(df["last_changed"], utc=True, errors="coerce")
    df = df.dropna(subset=["price", "last_changed"])
    df = df[df["price"] > 0].sort_values("last_changed").drop_duplicates("store_id", keep="last")
    if df.empty:
        return pd.DataFrame(columns=cols)
    day = df["last_changed"].dt.tz_convert(ISRAEL_TZ).dt.tz_localize(None).dt.normalize()
    df = df.assign(day=day)
    first_month = df["day"].min().replace(day=1)
    if start is not None:
        start_ts = pd.Timestamp(start)
        if start_ts.tzinfo is not None:
            start_ts = start_ts.tz_convert(ISRAEL_TZ).tz_localize(None)
        first_month = max(first_month, start_ts.normalize().replace(day=1))
    today_ts = pd.Timestamp(today) if today is not None else now_il().tz_localize(None)
    if today_ts.tzinfo is not None:
        today_ts = today_ts.tz_convert(ISRAEL_TZ).tz_localize(None)
    today_ts = today_ts.normalize()
    need = max(int(min_stores), int(math.ceil(len(df) * float(min_share))))
    full_need = max(int(min_stores), int(math.ceil(len(df) * 0.10)))
    rows = []
    for month in pd.date_range(first_month, today_ts, freq="MS"):
        end = min((month + pd.offsets.MonthEnd(0)).normalize(), today_ts)
        seen = df[df["day"] <= end]
        if len(seen) >= need:
            rows.append(
                {
                    "date": end,
                    "typical": float(seen["price"].median()),
                    "stores": int(len(seen)),
                    "low_coverage": bool(len(seen) < full_need),
                }
            )
    return pd.DataFrame(rows, columns=cols)


@dataclass
class PriceIndex:
    index: pd.DataFrame  # banner, brand, items, stores, index, vs_typical
    cells: pd.DataFrame  # banner x item: median, typical, pct
    typical: pd.DataFrame  # item: typical price, cheapest/priciest banner


def price_index(prices: dict[int, ProductPrices]) -> PriceIndex:
    cells = []
    typical_rows = []
    for bc, label, emoji in STAPLES:
        pp = prices.get(bc)
        if pp is None or pp.empty:
            continue
        per = pp.chains[["banner", "brand", "stores", "median", "min", "max"]].copy()
        per["barcode"], per["item"], per["typical"] = bc, f"{emoji} {label}", pp.typical
        per["pct"] = (per["median"] / pp.typical - 1) * 100
        cells.append(per)
        typical_rows.append(
            {
                "barcode": bc,
                "item": f"{emoji} {label}",
                "label": label,
                "emoji": emoji,
                "typical": pp.typical,
                "min": float(pp.stores["price"].min()),
                "max": float(pp.stores["price"].max()),
                "stores": int(pp.stores["store_id"].nunique()),
                "chains": int(pp.chains["banner"].nunique()),
                "cheapest": pp.chains.iloc[0]["banner"],
                "cheapest_price": float(pp.chains.iloc[0]["median"]),
                "name_he": pp.name,
            }
        )
    if not cells:
        return PriceIndex(pd.DataFrame(), pd.DataFrame(), pd.DataFrame())
    cells_df = pd.concat(cells, ignore_index=True)
    # Index = geometric mean of (banner median / national typical) over the
    # staples the banner carries, x100. Geometric so a cheap item and a dear
    # one of the same size cancel out.
    cells_df["log_ratio"] = np.log(cells_df["median"] / cells_df["typical"])
    idx = (
        cells_df.groupby(["banner", "brand"])
        .agg(
            items=("barcode", "nunique"), stores=("stores", "max"), log_ratio=("log_ratio", "mean")
        )
        .reset_index()
    )
    idx = idx[idx["items"] >= INDEX_MIN_ITEMS].copy()
    idx["index"] = np.exp(idx["log_ratio"]) * 100
    idx["vs_typical"] = idx["index"] - 100
    idx = idx.sort_values("index", ignore_index=True).drop(columns="log_ratio")
    cells_df = cells_df[cells_df["banner"].isin(idx["banner"])]
    return PriceIndex(idx, cells_df, pd.DataFrame(typical_rows))


# ===========================================================================
#  Pipeline health
# ===========================================================================


PIPELINE_COPY = "pipeline.json"


def _aged(rows: list[dict]) -> list[dict]:
    """Count each feed's hours from now, not from when a saved copy was taken."""
    now = pd.Timestamp.now(tz="UTC")
    out = []
    for row in rows:
        ts = pd.to_datetime(row.get("lastUpdate"), utc=True, errors="coerce")
        hours = (now - ts).total_seconds() / 3600 if pd.notna(ts) else row.get("hoursSinceUpdate")
        out.append({**row, "hoursSinceUpdate": hours})
    return out


@cached(TTL_HEALTH, maxsize=2)
def _pipeline_raw() -> dict:
    """The live pipeline status. The service is slow at times and then answers 502-504; then the
    copy saved on the last good answer is served instead, marked with `_saved_at`."""
    try:
        raw = client().pipeline()
    except OSMNotFound:
        raise
    except OSMError:
        saved = _disk_read(PIPELINE_COPY, None)
        if not isinstance(saved, dict) or "raw" not in saved:
            raise
        log.warning("pipeline status is slow; serving the copy saved at %s", saved.get("saved_at"))
        return {**saved["raw"], "_saved_at": saved.get("saved_at")}
    try:
        _disk_write(
            PIPELINE_COPY, {"saved_at": pd.Timestamp.now(tz="UTC").isoformat(), "raw": raw}
        )
    except OSError as err:
        log.warning("could not save the pipeline status copy (%s)", err)
    return raw


def pipeline() -> tuple[dict, pd.DataFrame]:
    raw = _pipeline_raw()
    rows = raw.get("chainStatuses") or []
    if raw.get("_saved_at"):
        rows = _aged(rows)
    df = pd.DataFrame(rows)
    if df.empty:
        return raw, df
    df = df.rename(
        columns={
            "chainId": "chain_id",
            "lastUpdate": "last_update",
            "hoursSinceUpdate": "hours",
            "PromoListingCount": "promo_rows",
            "productListingCount": "price_rows",
            "storeCount": "stores",
            "isStale": "stale",
        }
    )
    df["last_update"] = pd.to_datetime(df["last_update"], utc=True, errors="coerce")
    ch = chains_df().set_index("chain_id")
    df["banner"] = df["chain_id"].map(ch["banner"]).fillna(df.get("chainName", ""))
    df["brand"] = df["chain_id"].map(ch["brand"]).fillna(df.get("chainName", ""))
    df["listings_now"] = df["chain_id"].map(ch["listings"]).fillna(0).astype(int)
    df["hours"] = pd.to_numeric(df["hours"], errors="coerce")
    df["is_live"] = df["chain_id"].map(ch["is_live"]).fillna(False).astype(bool)
    df["is_real"] = df["chain_id"].map(ch["is_real"]).fillna(False).astype(bool)
    df["status"] = np.select(
        [df["last_update"].isna(), df["hours"] <= 26, df["hours"] <= 72],
        ["No data", "Fresh", "Late"],
        default="Stale",
    )
    return raw, df.sort_values("hours", na_position="last", ignore_index=True)


_SITE_NAMES = {
    "yayno_bitan_and_carrefour": "Carrefour (Yeinot Bitan)",
    "victory_new_source": "Victory",
    "salach_dabach": "Salach Dabach",
    "shefa_barcart_ashem": "Shefa Birkat Hashem",
    "het_cohen_new_source": "Het Cohen",
    "mahsani_ashuk_new_source": "Mahsanei HaShuk",
    "fresh_market_and_super_dosh": "Fresh Market & Super Dosh",
    "city_market_shops": "City Market shops",
    "city_market_kiryatgat": "City Market Kiryat Gat",
    "maayan_2000": "Maayan 2000",
    "zol_vebegadol": "Zol VeBegadol",
    "shuk_ahir": "Shuk HaIr",
    "meshmat_yosef_1": "Meshnat Yosef 1",
    "meshmat_yosef_2": "Meshnat Yosef 2",
    "super_pharm": "Super-Pharm",
    "good_pharm": "Good Pharm",
    "wolt": "Wolt Market",
    "yellow": "Paz Yellow",
    "polizer": "Politzer",
    "keshet": "Keshet Teamim",
    "netiv_hased": "Netiv HaHesed",
}


def site_label(site: str) -> str:
    return _SITE_NAMES.get(site) or site.replace("_new_source", "").replace("_", " ").title()


def _window(hours: int) -> tuple[str, str]:
    end = pd.Timestamp.now(tz="UTC").floor("10min")
    start = end - pd.Timedelta(hours=hours)
    fmt = "%Y-%m-%dT%H:%M:%SZ"
    return start.strftime(fmt), end.strftime(fmt)


@cached(TTL_TIMELINE, maxsize=8)
def _files_timeline_raw(start: str, end: str, bucket: int) -> dict:
    return client().processing_timeline(start, end, bucket)


@cached(TTL_TIMELINE, maxsize=8)
def _rows_timeline_raw(start: str, end: str, bucket: int) -> dict:
    return client().row_timeline(start, end, bucket)


def files_timeline(hours: int = 48, bucket: int = 60) -> pd.DataFrame:
    raw = _files_timeline_raw(*_window(hours), bucket)
    rows = [
        {
            "site": site_label(t.get("extractedFromSite", "")),
            "start": b.get("bucketStart"),
            "files": int(b.get("fileCount") or 0),
        }
        for t in raw.get("timelines") or []
        for b in t.get("buckets") or []
    ]
    df = pd.DataFrame(rows)
    if not df.empty:
        df["start"] = pd.to_datetime(df["start"], utc=True).dt.tz_convert(ISRAEL_TZ)
    return df


def rows_timeline(hours: int = 48, bucket: int = 60) -> pd.DataFrame:
    raw = _rows_timeline_raw(*_window(hours), bucket)
    rows = [
        {
            "site": site_label(t.get("extractedFromSite", "")),
            "start": b.get("bucketStart"),
            "loaded": int(b.get("totalLoadedFromFile") or 0),
            "published": int(b.get("totalPublishedRecords") or 0),
        }
        for t in raw.get("timelines") or []
        for b in t.get("buckets") or []
    ]
    df = pd.DataFrame(rows)
    if not df.empty:
        df["start"] = pd.to_datetime(df["start"], utc=True).dt.tz_convert(ISRAEL_TZ)
    return df


# ===========================================================================
#  Background warmer
# ===========================================================================

_warmer_started = False
_warmer_lock = threading.Lock()


def start_warmer() -> None:
    """Keep reference data and the staples' prices warm, so no visitor waits
    for them. Idempotent: one thread per process."""
    global _warmer_started
    with _warmer_lock:
        if _warmer_started:
            return
        _warmer_started = True

    def loop() -> None:
        while True:
            # Each step on its own: one slow upstream must not stop the others from warming.
            for step in (_chains_and_stores, lambda: staples_prices(block=True), _pipeline_raw):
                try:
                    step()
                except Exception:  # never let the warmer die
                    log.exception("warmer step failed")
            time.sleep(1800)

    threading.Thread(target=loop, name="osm-warmer", daemon=True).start()
