"""Supermarket chains/stores/prices from ziondata-core, file as safety net (B4).

Basket Map (apps/supermarket2) is read-only: it serves the cache files the
Supermarket Explorer app (apps/supermarkets) collects -- ``chains.json``
(the upstream chain directory with every store embedded) and one
``xchain_<barcode>.json`` per priced product -- and refuses every other
upstream call (see apps/supermarket2/api/app/bridge.py). This adapter sits
on that seam: it can build documents in exactly those two file shapes from
ziondata-core instead, so every downstream transform (brand/banner naming,
live-feed cut-off, outlier removal, medians) runs unchanged.

    ZIONDATA_STORES_SOURCE=file    (default) the files, exactly as before;
                                   core is never called.
    ZIONDATA_STORES_SOURCE=shadow  serve the files, fetch core at most once
                                   per TTL per resource, log how they differ.
    ZIONDATA_STORES_SOURCE=core    serve core, validated; on any failure
                                   serve the last good core document, else
                                   the file. A visitor never sees an error
                                   because core is down.

Core routes (B4, ziondata-core PR #7 reconciled with this seam).
Every answer is the usual meta envelope with the rows mirrored under a
legacy key, like /v1/towns. The adapter asks for the unfiltered
directory/prices (real_only=false, live_only=false,
include_outliers=true): core's defaults exclude placeholder/dead
feeds and outliers for direct consumers, but this seam must mirror
the cache files exactly and let the data layer filter, as today.

    GET /v1/supermarkets/chains?limit=1000&real_only=false
        {data: [chain...], chains: [...], count, total, truncated, meta}
        chain = {chain_id, chain_code, sub_chain_code, name_he,
                 sub_name_he, store_count, listings, observed_at,
                 feed_at, promo_rows}
        Every feed, including the code-0 and empty placeholder feeds the
        file carries: downstream decides what is a real retailer, and the
        coverage check below compares like with like. ``feed_at`` is the
        newest price-file time for the feed (the pipeline's lastUpdate),
        not when the directory record was observed; without it a live
        chain reads as dead (see data.py, 2026-12-26).
    GET /v1/supermarkets/stores?limit=10000&live_only=false&real_only=false
        {data: [store...], stores: [...], count, total, truncated, meta}
        store = {store_id, chain_id, store_number, name, address, city,
                 postal_code, location_precision, last_seen,
                 lat, lon, area_id}   (last three optional, may be null;
                 Basket Map still derives pins from its town/filled-location
                 files, so core must never guess them)
    GET /v1/supermarkets/prices?barcode=<digits>&live_only=false&include_outliers=true
        {data: [row...], prices: [...], barcode, name, manufacturer,
         count, total, truncated, meta}
        row = {store_id, chain_id, store_name, store_number, city,
               price, unit_price, last_changed}
        Current shelf prices only, one row per store. A barcode core has
        not collected answers 404, like the file seam's "not collected".

Core is reached only through the vendored client
(``shared/ziondata_client.py``). Env: ``ZIONDATA_CORE_URL``,
``ZION_API_TOKEN``, ``ZIONDATA_CLIENT_CACHE_DIR`` (client's last-good disk
cache), ``ZIONDATA_STORES_TTL_S`` (default 3600), ``ZIONDATA_STORES_TIMEOUT_S``
(default 10).

Validation, before a core document may replace the file: meta not
failed/partial/stale, not truncated, count covers total, no duplicate ids,
every store's chain present, positive finite prices, and -- when a file
document exists to compare against -- at least 70% of its chains, stores
and (per barcode) price rows, mirroring data.py's _plausible_chains rule
that a much shorter answer is an upstream fault, not news. With no file
to compare, absolute floors apply instead.
"""

from __future__ import annotations

import copy
import logging
import math
import os
import statistics
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

try:  # imported as shared.stores (the normal route)
    from shared.ziondata_client import ZiondataClient
except ImportError:  # shared/ itself on sys.path
    from ziondata_client import ZiondataClient  # type: ignore[no-redef]

log = logging.getLogger(__name__)

MODES = ("file", "shadow", "core")
DEFAULT_TTL_S = 3600.0
RETRY_S = 60.0  # after a core failure, do not wait on it again this long
CHAINS_LIMIT = 1000  # feeds, not brands; a few dozen at B4 time
STORES_LIMIT = 10000  # stores; about 2.5k at B4 time
MIN_COVERAGE = 0.7  # of the file document, per resource
MIN_PRICE_COVERAGE = 0.5  # price rows churn more than the directory
MIN_CHAINS = 20  # floors when there is no file to compare against
MIN_STORES = 500
# How old core data may get before the client's fallback calls it stale:
# the file TTLs these documents replace (reference 6 h, prices 4 h).
DIRECTORY_STALE_AFTER_S = 6 * 3600
PRICES_STALE_AFTER_S = 4 * 3600


class StoresValidationError(ValueError):
    """A core answer that must not replace the file document."""


def source_mode(environ: dict | None = None) -> str:
    """The configured source; anything unknown reads as ``file`` (fail safe)."""
    raw = (environ if environ is not None else os.environ).get("ZIONDATA_STORES_SOURCE", "file")
    mode = str(raw).strip().lower()
    return mode if mode in MODES else "file"


def _env_float(environ: dict, name: str, default: float) -> float:
    try:
        value = float(environ.get(name, ""))
    except (TypeError, ValueError):
        return default
    return value if math.isfinite(value) and value > 0 else default


def _payload(result: Any) -> dict:
    payload = getattr(result, "payload", result)
    if not isinstance(payload, dict):
        raise StoresValidationError("core answer is not an object")
    return payload


def _check_meta(result: Any, payload: dict, what: str) -> dict:
    meta = getattr(result, "meta", None) or payload.get("meta") or {}
    status = meta.get("status") if isinstance(meta, dict) else None
    if status in ("failed", "partial", "stale"):
        raise StoresValidationError(f"core {what} meta status is {status}")
    return meta if isinstance(meta, dict) else {}


def _rows(result: Any, key: str, what: str) -> list[dict]:
    """The row list of a core answer, envelope-checked."""
    payload = _payload(result)
    _check_meta(result, payload, what)
    rows = payload.get(key)
    if rows is None and isinstance(payload.get("data"), list):
        rows = payload["data"]
    if not isinstance(rows, list) or not rows:
        raise StoresValidationError(f"core {what} answer is empty")
    if payload.get("truncated"):
        raise StoresValidationError(f"core {what} answer is truncated")
    total, count = payload.get("total"), payload.get("count")
    if isinstance(total, int) and isinstance(count, int) and count < total:
        raise StoresValidationError(f"core {what} answer has {count} of {total} rows")
    if not all(isinstance(row, dict) for row in rows):
        raise StoresValidationError(f"core {what} row is not an object")
    return rows


def _id(row: dict, key: str, what: str) -> str:
    value = row.get(key)
    if value is None or str(value).strip() == "":
        raise StoresValidationError(f"core {what} row has no {key}")
    return str(value)


def _int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _finite(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def _text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


# ---------------------------------------------------------------------------
# The file documents, read back into comparable pieces
# ---------------------------------------------------------------------------


def _file_directory(doc: Any) -> tuple[dict[str, dict], dict[str, dict]]:
    """chains.json -> ({chain_id: chain}, {store_id: store}) in core-ish terms."""
    chains: dict[str, dict] = {}
    stores: dict[str, dict] = {}
    for entry in doc if isinstance(doc, list) else []:
        if not isinstance(entry, dict):
            continue
        ch = entry.get("chain") or {}
        chain_id = str(ch.get("id"))
        chains[chain_id] = {
            "chain_id": chain_id,
            "name_he": _text(ch.get("chainName")),
            "sub_name_he": _text(ch.get("subChainName")),
        }
        for s in entry.get("stores") or []:
            if not isinstance(s, dict):
                continue
            addr = s.get("address") or {}
            stores[str(s.get("id"))] = {
                "store_id": str(s.get("id")),
                "chain_id": chain_id,
                "name": _text(s.get("storeName")),
                "address": _text(addr.get("storeAddress")),
                "city": _text(addr.get("city")),
            }
    return chains, stores


def _file_prices(doc: Any) -> dict[str, float]:
    """xchain_<barcode>.json -> {store_id: price}."""
    out: dict[str, float] = {}
    raw = doc if isinstance(doc, dict) else {}
    for ch in raw.get("chainComparison") or []:
        if not isinstance(ch, dict):
            continue
        for sp in ch.get("storePrices") or []:
            if isinstance(sp, dict) and _finite(sp.get("totalPrice")):
                out[str(sp.get("storeId"))] = float(sp["totalPrice"])
    return out


# ---------------------------------------------------------------------------
# Core answers -> file-shaped documents
# ---------------------------------------------------------------------------


def transform_directory(
    chains_result: Any, stores_result: Any, file_doc: Any = None
) -> tuple[list[dict], dict]:
    """The chains.json document built from core, plus a report.

    Raises StoresValidationError when the core answers as a whole must not
    be served. Store order follows the stores answer; chain order the
    chains answer.
    """
    chain_rows = _rows(chains_result, "chains", "chains")
    store_rows = _rows(stores_result, "stores", "stores")

    chains: dict[str, dict] = {}
    for row in chain_rows:
        chain_id = _id(row, "chain_id", "chains")
        if chain_id in chains:
            raise StoresValidationError(f"core chains answer repeats {chain_id}")
        chains[chain_id] = row
    stores_by_chain: dict[str, list[dict]] = {cid: [] for cid in chains}
    seen_stores: set[str] = set()
    for row in store_rows:
        store_id = _id(row, "store_id", "stores")
        if store_id in seen_stores:
            raise StoresValidationError(f"core stores answer repeats {store_id}")
        seen_stores.add(store_id)
        chain_id = _id(row, "chain_id", "stores")
        if chain_id not in chains:
            raise StoresValidationError(f"core store {store_id} names unknown chain {chain_id}")
        stores_by_chain[chain_id].append(row)

    file_chains, file_stores = _file_directory(file_doc)
    if file_chains:
        if len(chains) < MIN_COVERAGE * len(file_chains):
            raise StoresValidationError(
                f"core has {len(chains)} chains, under {MIN_COVERAGE:.0%} "
                f"of the file's {len(file_chains)}"
            )
        if len(seen_stores) < MIN_COVERAGE * len(file_stores):
            raise StoresValidationError(
                f"core has {len(seen_stores)} stores, under {MIN_COVERAGE:.0%} "
                f"of the file's {len(file_stores)}"
            )
    elif len(chains) < MIN_CHAINS or len(seen_stores) < MIN_STORES:
        raise StoresValidationError(
            f"core directory too small to trust without a file: "
            f"{len(chains)} chains, {len(seen_stores)} stores"
        )

    doc = []
    for chain_id, row in chains.items():
        feed_at = _text(row.get("feed_at")) or None
        observed_at = _text(row.get("observed_at")) or None
        doc.append(
            {
                "chain": {
                    "id": chain_id,
                    "chainCode": _int(row.get("chain_code")),
                    "subChainCode": _int(row.get("sub_chain_code")),
                    "chainName": _text(row.get("name_he")),
                    "subChainName": _text(row.get("sub_name_he")),
                    "storeCount": _int(row.get("store_count"), len(stores_by_chain[chain_id])),
                    # Downstream reads observedAt only as the feed-time
                    # fallback (pipeline.json normally overrides it), and a
                    # directory-observed time can lag the newest price file
                    # by days. Serve the feed time there; keep both raw
                    # values alongside for anyone debugging the seam.
                    "observedAt": feed_at or observed_at,
                    "feedAt": feed_at,
                    "observedAtRaw": observed_at,
                    "promoRows": row.get("promo_rows"),
                },
                "statistics": {
                    "storeCount": _int(row.get("store_count"), len(stores_by_chain[chain_id])),
                    "currentProductListings": _int(row.get("listings")),
                },
                "stores": [
                    {
                        "id": str(s["store_id"]),
                        "storeNumber": s.get("store_number"),
                        "storeName": _text(s.get("name")),
                        "address": {
                            "storeAddress": _text(s.get("address")),
                            "city": _text(s.get("city")),
                            "postalCode": s.get("postal_code"),
                            "locationPrecision": _text(s.get("location_precision")),
                        },
                        "lastObservedAt": _text(s.get("last_seen")) or None,
                    }
                    for s in stores_by_chain[chain_id]
                ],
            }
        )
    report = {
        "core_chains": len(chains),
        "core_stores": len(seen_stores),
        "file_chains": len(file_chains),
        "file_stores": len(file_stores),
        "chains_from_cache": bool(getattr(chains_result, "from_cache", False)),
        "stores_from_cache": bool(getattr(stores_result, "from_cache", False)),
    }
    return doc, report


def transform_prices(barcode: int, prices_result: Any, file_doc: Any = None) -> tuple[dict, dict]:
    """The xchain_<barcode>.json document built from core, plus a report."""
    payload = _payload(prices_result)
    _check_meta(prices_result, payload, "prices")
    data = payload.get("data") if isinstance(payload.get("data"), dict) else {}
    rows = _rows(prices_result, "prices", "prices")
    served_barcode = data.get("barcode", payload.get("barcode"))
    if served_barcode is not None and str(served_barcode) != str(int(barcode)):
        raise StoresValidationError(
            f"core prices answer is for barcode {served_barcode}, not {barcode}"
        )

    by_chain: dict[str, list[dict]] = {}
    seen: set[str] = set()
    for row in rows:
        store_id = _id(row, "store_id", "prices")
        if store_id in seen:
            raise StoresValidationError(f"core prices answer repeats store {store_id}")
        seen.add(store_id)
        price = _finite(row.get("price"))
        if price is None or price <= 0:
            raise StoresValidationError(f"core price for store {store_id} is not positive")
        by_chain.setdefault(_id(row, "chain_id", "prices"), []).append(
            {
                "storeId": store_id,
                "storeName": _text(row.get("store_name")),
                "storeNumber": row.get("store_number"),
                "city": _text(row.get("city")),
                "totalPrice": price,
                "unitPrice": _finite(row.get("unit_price")) or 0,
                "lastUpdated": _text(row.get("last_changed")) or None,
            }
        )

    file_rows = _file_prices(file_doc)
    if file_rows and len(seen) < MIN_PRICE_COVERAGE * len(file_rows):
        raise StoresValidationError(
            f"core has {len(seen)} price rows for {barcode}, under "
            f"{MIN_PRICE_COVERAGE:.0%} of the file's {len(file_rows)}"
        )
    doc = {
        "productName": _text(data.get("name") or payload.get("name")),
        "manufacturer": _text(data.get("manufacturer") or payload.get("manufacturer")),
        "chainComparison": [
            {"chainId": chain_id, "storePrices": store_prices}
            for chain_id, store_prices in by_chain.items()
        ],
    }
    report = {
        "barcode": int(barcode),
        "core_rows": len(seen),
        "core_chains": len(by_chain),
        "file_rows": len(file_rows),
        "from_cache": bool(getattr(prices_result, "from_cache", False)),
    }
    return doc, report


# ---------------------------------------------------------------------------
# Shadow comparison: how core differs from the file, serving neither
# ---------------------------------------------------------------------------


def _field_diffs(file_rows: dict[str, dict], core_rows: dict[str, dict], fields) -> dict:
    diffs = {}
    for field in fields:
        changed = [
            key
            for key in file_rows.keys() & core_rows.keys()
            if _text(file_rows[key].get(field)) != _text(core_rows[key].get(field))
        ]
        diffs[field] = {"count": len(changed), "examples": sorted(changed)[:5]}
    return diffs


def compare_directory(file_doc: Any, chains_result: Any, stores_result: Any) -> dict:
    """Directory diff summary. Raises on a globally unusable core answer."""
    chain_rows = _rows(chains_result, "chains", "chains")
    store_rows = _rows(stores_result, "stores", "stores")
    core_chains = {str(r.get("chain_id")): r for r in chain_rows}
    core_stores = {str(r.get("store_id")): r for r in store_rows}
    file_chains, file_stores = _file_directory(file_doc)
    return {
        "file_chains": len(file_chains),
        "core_chains": len(core_chains),
        "chains_missing_from_core": sorted(file_chains.keys() - core_chains.keys()),
        "chains_extra_in_core": sorted(core_chains.keys() - file_chains.keys()),
        "file_stores": len(file_stores),
        "core_stores": len(core_stores),
        "stores_missing_from_core": sorted(file_stores.keys() - core_stores.keys()),
        "stores_extra_in_core": sorted(core_stores.keys() - file_stores.keys()),
        "chain_diffs": _field_diffs(file_chains, core_chains, ("name_he", "sub_name_he")),
        "store_diffs": _field_diffs(file_stores, core_stores, ("name", "address", "city")),
        "stores_in_other_chain": sum(
            1
            for sid in file_stores.keys() & core_stores.keys()
            if file_stores[sid]["chain_id"] != str(core_stores[sid].get("chain_id"))
        ),
    }


def compare_prices(barcode: int, file_doc: Any, prices_result: Any) -> dict:
    """Price diff summary for one barcode. Raises on an unusable answer."""
    rows = _rows(prices_result, "prices", "prices")
    core = {
        str(r.get("store_id")): float(r["price"])
        for r in rows
        if _finite(r.get("price")) and float(r["price"]) > 0
    }
    file_rows = _file_prices(file_doc)
    both = file_rows.keys() & core.keys()
    deltas = [abs(core[sid] - file_rows[sid]) for sid in both]
    return {
        "barcode": int(barcode),
        "file_rows": len(file_rows),
        "core_rows": len(core),
        "stores_missing_from_core": sorted(file_rows.keys() - core.keys()),
        "stores_extra_in_core": sorted(core.keys() - file_rows.keys()),
        "price_diffs": sum(1 for d in deltas if d > 0.005),
        "median_file": round(statistics.median(file_rows.values()), 2) if file_rows else None,
        "median_core": round(statistics.median(core.values()), 2) if core else None,
        "max_delta": round(max(deltas), 2) if deltas else None,
    }


def _fetched_at(result: Any) -> float | None:
    """Epoch seconds core says it fetched the data, when it says."""
    meta = getattr(result, "meta", None) or _payload(result).get("meta") or {}
    for key in ("source_time", "fetched_at"):
        value = meta.get(key) if isinstance(meta, dict) else None
        if isinstance(value, str):
            try:
                parsed = datetime.fromisoformat(value)
            except ValueError:
                continue
            if parsed.tzinfo is not None:
                return parsed.astimezone(UTC).timestamp()
    return None


# ---------------------------------------------------------------------------
# The adapter: mode, cache, throttling, fallback
# ---------------------------------------------------------------------------


class StoresAdapter:
    """One process's stores source: mode, cache, throttling, fallback.

    ``fallback`` callables return the file document, or None when there is
    no usable file copy. Documents are the file shapes described above.
    Sources: ``file``, ``shadow-file``, ``core``, ``last-good``, ``none``
    (core and file both unavailable; the caller keeps its old refusal).
    """

    def __init__(
        self,
        client: Any = None,
        *,
        environ: dict | None = None,
        clock: Callable[[], float] = time.monotonic,
        retry_s: float = RETRY_S,
    ):
        self._client = client
        self._environ = environ
        self._clock = clock
        self._retry_s = retry_s
        self._lock = threading.Lock()
        # key -> (expires_at, doc) for the last good validated core
        # document; kept past expiry as the fallback.
        self._cache: dict[Any, tuple[float, Any]] = {}
        self._next_try: dict[Any, float] = {}
        self._shadow_next: dict[Any, float] = {}
        self._fetched_at: dict[Any, float] = {}
        self._warned_unknown_mode = False

    @property
    def environ(self) -> dict:
        return self._environ if self._environ is not None else os.environ

    def mode(self) -> str:
        raw = str(self.environ.get("ZIONDATA_STORES_SOURCE", "file")).strip().lower()
        if raw not in MODES:
            if not self._warned_unknown_mode:
                self._warned_unknown_mode = True
                log.warning(
                    "ZIONDATA_STORES_SOURCE=%r is not file|shadow|core; serving the file", raw
                )
            return "file"
        return raw

    def _ttl_s(self) -> float:
        return min(_env_float(self.environ, "ZIONDATA_STORES_TTL_S", DEFAULT_TTL_S), 86400.0)

    def _get_client(self) -> Any:
        if self._client is None:
            timeout = _env_float(self.environ, "ZIONDATA_STORES_TIMEOUT_S", 10.0)
            # Env (URL, token, cache dir) is read by the client itself.
            self._client = ZiondataClient(timeout_s=timeout)
        return self._client

    # -- core fetches -------------------------------------------------------

    def _fetch_directory(self, file_doc: Any) -> tuple[list[dict], dict]:
        client = self._get_client()
        chains = client.get(
            "/v1/supermarkets/chains",
            params={"limit": CHAINS_LIMIT, "real_only": "false"},
            stale_after_s=DIRECTORY_STALE_AFTER_S,
        )
        stores = client.get(
            "/v1/supermarkets/stores",
            params={"limit": STORES_LIMIT, "live_only": "false", "real_only": "false"},
            stale_after_s=DIRECTORY_STALE_AFTER_S,
        )
        doc, report = transform_directory(chains, stores, file_doc)
        fetched = _fetched_at(stores) or _fetched_at(chains)
        if fetched is not None:
            self._fetched_at["directory"] = fetched
        return doc, report

    def _fetch_prices(self, barcode: int, file_doc: Any) -> tuple[dict, dict]:
        result = self._get_client().get(
            "/v1/supermarkets/prices",
            params={"barcode": int(barcode), "live_only": "false",
                    "include_outliers": "true"},
            stale_after_s=PRICES_STALE_AFTER_S,
        )
        doc, report = transform_prices(barcode, result, file_doc)
        fetched = _fetched_at(result)
        if fetched is not None:
            self._fetched_at[("prices", int(barcode))] = fetched
        return doc, report

    # -- serving ------------------------------------------------------------

    def chains(self, fallback: Callable[[], Any]) -> tuple[Any, str]:
        """The chains.json document and where it came from."""
        return self._serve("directory", fallback, self._fetch_directory, self._shadow_directory)

    def prices(self, barcode: int, fallback: Callable[[], Any]) -> tuple[Any, str]:
        """The xchain document for one barcode and where it came from."""
        barcode = int(barcode)
        return self._serve(
            ("prices", barcode),
            fallback,
            lambda file_doc: self._fetch_prices(barcode, file_doc),
            lambda file_doc: self._shadow_prices(barcode, file_doc),
        )

    def fetched_at(self, key: Any = "directory") -> float | None:
        """When core fetched the served document, for honest price dating."""
        return self._fetched_at.get(key)

    def _serve(self, key, fallback, fetch, shadow) -> tuple[Any, str]:
        mode = self.mode()
        if mode == "file":
            doc = fallback()
            return doc, "file" if doc is not None else "none"
        if mode == "shadow":
            doc = fallback()
            if doc is not None:
                self._shadow(key, lambda: shadow(doc))
            return doc, "shadow-file" if doc is not None else "none"
        return self._core(key, fallback, fetch)

    def _core(self, key, fallback, fetch) -> tuple[Any, str]:
        with self._lock:
            now = self._clock()
            hit = self._cache.get(key)
            if hit and now < hit[0]:
                return copy.deepcopy(hit[1]), "core"
            if now < self._next_try.get(key, 0.0):
                if hit:
                    return copy.deepcopy(hit[1]), "last-good"
                doc = fallback()
                return doc, "file" if doc is not None else "none"
            file_doc = fallback()
            try:
                doc, report = fetch(file_doc)
            except Exception as err:
                self._next_try[key] = self._clock() + self._retry_s
                log.warning(
                    "stores %s: core unusable (%s: %s); falling back",
                    key,
                    type(err).__name__,
                    err,
                )
                if hit:
                    log.warning("stores %s: serving the last good core document", key)
                    return copy.deepcopy(hit[1]), "last-good"
                return file_doc, "file" if file_doc is not None else "none"
            self._cache[key] = (self._clock() + self._ttl_s(), doc)
            log.info("stores %s served from core: %s", key, report)
            return copy.deepcopy(doc), "core"

    def _shadow(self, key, compare) -> dict | None:
        # Claim the slot, then fetch outside the lock: shadow observes the
        # site, it must not make other requests wait on core.
        with self._lock:
            now = self._clock()
            if now < self._shadow_next.get(key, 0.0):
                return None
            self._shadow_next[key] = now + self._ttl_s()
        try:
            summary = compare()
        except Exception as err:
            with self._lock:
                self._shadow_next[key] = self._clock() + self._retry_s
            log.warning(
                "stores shadow %s: core compare failed (%s: %s); file served",
                key,
                type(err).__name__,
                err,
            )
            return None
        log.info("stores shadow %s: %s; file served", key, summary)
        return summary

    def _shadow_directory(self, file_doc: Any) -> dict:
        client = self._get_client()
        return compare_directory(
            file_doc,
            client.get(
                "/v1/supermarkets/chains",
                params={"limit": CHAINS_LIMIT, "real_only": "false"},
                stale_after_s=DIRECTORY_STALE_AFTER_S,
            ),
            client.get(
                "/v1/supermarkets/stores",
                params={"limit": STORES_LIMIT, "live_only": "false",
                        "real_only": "false"},
                stale_after_s=DIRECTORY_STALE_AFTER_S,
            ),
        )

    def _shadow_prices(self, barcode: int, file_doc: Any) -> dict:
        return compare_prices(
            barcode,
            file_doc,
            self._get_client().get(
                "/v1/supermarkets/prices",
                params={"barcode": barcode, "live_only": "false",
                        "include_outliers": "true"},
                stale_after_s=PRICES_STALE_AFTER_S,
            ),
        )

    def pipeline(self) -> dict | None:
        """The pipeline-status document built from core chains, or None.

        Only in core mode, and only once a directory document has been
        fetched: feed freshness (feed_at, promo rows) is part of the
        chains answer, so Basket Map need not keep reading the Explorer's
        pipeline.json copy for it. None keeps the caller's old behaviour.
        """
        if self.mode() != "core":
            return None
        with self._lock:
            hit = self._cache.get("directory")
        if not hit:
            return None
        rows = []
        for entry in hit[1]:
            ch = entry.get("chain") or {}
            stats = entry.get("statistics") or {}
            rows.append(
                {
                    "chainId": ch.get("id"),
                    "chainName": ch.get("chainName", ""),
                    "lastUpdate": ch.get("feedAt") or ch.get("observedAt"),
                    "PromoListingCount": ch.get("promoRows"),
                    "productListingCount": stats.get("currentProductListings"),
                    "storeCount": stats.get("storeCount"),
                }
            )
        return {"status": "healthy", "chainStatuses": rows}


_default = StoresAdapter()


def chains_doc(
    fallback: Callable[[], Any], *, adapter: StoresAdapter | None = None
) -> tuple[Any, str]:
    return (adapter or _default).chains(fallback)


def prices_doc(
    barcode: int, fallback: Callable[[], Any], *, adapter: StoresAdapter | None = None
) -> tuple[Any, str]:
    return (adapter or _default).prices(barcode, fallback)
