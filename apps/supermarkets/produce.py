"""
Fresh fruit and vegetables: price per kg at every store, and how it moves.

Loose produce has no shared barcode: each chain sells "avocado" under its own
internal code, priced per kg. So the produce data is collected in two steps:

1. Discovery (weekly): search one store of each big grocery chain for every
   produce word ("תפוז", "עגבני", ...) and keep the product records whose
   name is that fruit or vegetable (not juice, jam or crisps).
2. Pricing (every few hours): price all those records at every store with
   /products/compare-prices. Asking for recent history too (current_only
   =false) gives each store's previous price, so we can tell which prices
   are falling, which is how a crop coming into season shows up.

Only the fresh item counts: the search also finds pickles, salads, tins and
frozen bags named after the fruit or vegetable ("מלפפון במלח", "חציל במיונז"), and
fresh_names.is_fresh leaves those out before any price is worked out.

Each pricing run also appends a daily snapshot, so a price history builds up
from the day the app started. The same run rebuilds the days before that from the
older price records the chains' files still hold (current_only=false), so the
history reaches back as far as those records go, not just to the first snapshot.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import data as D
import numpy as np
import pandas as pd
from categories import PRODUCE, PRODUCE_BY_KEY, PRODUCE_QUERIES, match_produce
from config import CACHE_DIR, ISRAEL_TZ, OUTLIER_LOW
from fresh_names import is_fresh
from osm_client import OSMClient, OSMError

log = logging.getLogger(__name__)

RECORDS_FILE = os.path.join(CACHE_DIR, "produce_records.json")
PRICES_FILE = os.path.join(CACHE_DIR, "produce_prices.parquet")
HISTORY_FILE = os.path.join(CACHE_DIR, "produce_history.json")
DISCOVER_EVERY_H = 24 * 7
PRICE_EVERY_H = 6
JOB_PARALLEL = 4
MAX_PAGES = 4
PER_KG_RANGE = (0.9, 250.0)  # sanity range for a kilo of produce, ₪
PER_UNIT_RANGE = (0.9, 80.0)
# Chains that sell loose produce, one store searched each. Pharmacies,
# fuel-station shops and delivery-only feeds are left out.
GROCERY_BRANDS = (
    "Shufersal",
    "Rami Levy",
    "Carrefour",
    "Victory",
    "Yohananof",
    "Tiv Taam",
    "Fresh Market",
    "City Market",
    "Osher Ad",
    "Hazi Hinam",
    "Keshet Teamim",
    "Stop Market",
    "Politzer",
    "Salach Dabach",
    "King Store",
    "Netiv HaHesed",
    "Super Yuda",
    "Zol VeBegadol",
)
ORGANIC = re.compile(r"אורגני|ביו\b|BIO", re.IGNORECASE)
# Loose (from a bin, by weight) and packed produce are priced very differently, so a
# deal is only compared with the same kind of pack. Names mark the kind when they can.
LOOSE = re.compile(r"תפזורת|לפי משקל")
PACKED = re.compile(r"ארוז|מארז|מגשית|שקית|אריזה")
# A net weight or volume in the name ("500 גרם", "1 ק\"ג") means a pre-weighed pack.
WEIGHED = re.compile(r"\d\s*(?:גרם|גר(?![א-ת])|ג׳|ג'|ק\"ג|ק״ג|קג|מ\"ל|מ״ל|ליטר)")
# Rebuilding past days from older price records: at most this many days back, and a day
# counts only when at least this share of today's stores (and HISTORY_MIN_STORES) had a
# price on record by then. Further back, too few stores have one for a fair median.
HISTORY_BACKFILL_DAYS = 365
HISTORY_MIN_COVERAGE = 0.5
HISTORY_MIN_STORES = 3
HISTORY_KEEP_DAYS = 400
LIKE_FOR_LIKE_MIN_CHAINS = 3  # a pack kind needs this many chains to set a typical price
# A shelf price under this share of the Ministry's wholesale price for the same item and
# unit is a unit or pack mix-up, not a deal. Between this and 1.0 the deal is kept.
MARKET_FLOOR = 0.6


# ===========================================================================
#  Job status (read by the pages to show progress)
# ===========================================================================


@dataclass
class Status:
    state: str = "idle"  # idle | discovering | pricing | error
    step: str = ""
    done: int = 0
    total: int = 0
    error: str = ""

    @property
    def progress(self) -> float:
        return self.done / self.total if self.total else 0.0


STATUS = Status()
_LOCK = threading.Lock()


def _age_h(path: str) -> float | None:
    try:
        return (time.time() - os.path.getmtime(path)) / 3600
    except OSError:
        return None


def _job_client() -> OSMClient:
    return OSMClient(max_parallel=JOB_PARALLEL)


# ===========================================================================
#  Step 1: discovery
# ===========================================================================


def _basis(item: dict) -> tuple[str, float] | None:
    """('kg', kilos) or ('unit', units) that one shelf price buys."""
    if str(item.get("isWeighted")) in ("1", "True", "true"):
        return "kg", 1.0
    uom = str(item.get("unitOfMeasure") or "").upper().replace('"', "").strip()
    try:
        qty = float(item.get("productQuantity") or 0)
    except (TypeError, ValueError):
        qty = 0.0
    if not uom:
        return None
    if "KG" in uom or "קג" in uom or "קילו" in uom:
        return ("kg", qty) if 0 < qty <= 25 else ("kg", 1.0)
    if re.search(r"\bG\b|גר", uom):
        return ("kg", qty / 1000) if 20 <= qty <= 25000 else None
    if re.search(r"\bU\b|יח", uom):
        return "unit", max(qty, 1.0) if qty <= 50 else 1.0
    return None


def _pick_stores() -> list[dict]:
    chains, stores = D.chains_df(), D.stores_df()
    live = chains[chains["is_live"] & chains["brand"].isin(GROCERY_BRANDS)]
    picks = []
    for brand, grp in live.groupby("brand"):
        top = grp.sort_values("listings", ascending=False).iloc[0]
        cand = stores[(stores["chain_id"] == top["chain_id"]) & (stores["city"] != "")]
        if cand.empty:
            continue
        cand = cand.sort_values("last_seen", ascending=False)
        picks.append(
            {"brand": brand, "chain_id": top["chain_id"], "store_id": cand.iloc[0]["store_id"]}
        )
    return picks


# A run that lost more than this share of its requests is thrown away, so an upstream
# outage cannot replace good files with empty or half-empty ones.
MAX_FAILED_SHARE = 0.1


class IncompleteRun(RuntimeError):
    """The upstream failed too often for this run's output to be saved."""


def _check_complete(what: str, failed: int, total: int) -> None:
    if total and failed > MAX_FAILED_SHARE * total:
        raise IncompleteRun(f"{what}: {failed} of {total} requests failed, keeping the old file")


def past_deadline(deadline: float | None) -> bool:
    """A deadline is a time.monotonic() stamp handed down by jobs.py, so a job
    that is grinding against a failing upstream stops starting new work once
    its budget is used up. Nothing is killed: calls already in flight finish
    under their own timeouts, which bounds the overshoot."""
    return deadline is not None and time.monotonic() >= deadline


# Circuit breaker for a fan-out stage: once this many units have been tried
# and most of them failed (or so many failed that the run is already past
# MAX_FAILED_SHARE and could never be saved), the rest are not started.
# Without it a down upstream is ground through every term, each with its own
# retries, and the jobs behind this one wait for all of it.
BREAKER_MIN_TRIED = 16
BREAKER_FAILED_SHARE = 0.5


class RunGate:
    """Cooperative deadline + circuit breaker for one fan-out stage.

    Workers call admit() before starting a unit of work and note() with its
    outcome; the stage then calls check(total), which raises IncompleteRun
    when the breaker tripped, the deadline cut the stage short, or the
    failure share is past MAX_FAILED_SHARE as before."""

    def __init__(self, what: str, deadline: float | None = None):
        self.what = what
        self.deadline = deadline
        self.tried = 0
        self.failed = 0
        self.skipped = 0
        self._lock = threading.Lock()

    def _tripped(self, total: int) -> bool:
        return self.tried >= BREAKER_MIN_TRIED and (
            self.failed > BREAKER_FAILED_SHARE * self.tried
            or self.failed > MAX_FAILED_SHARE * total
        )

    def admit(self, total: int) -> bool:
        with self._lock:
            if past_deadline(self.deadline) or self._tripped(total):
                self.skipped += 1
                return False
            return True

    def note(self, failed: bool) -> None:
        with self._lock:
            self.tried += 1
            self.failed += bool(failed)

    def check(self, total: int) -> None:
        # Any skipped unit means the stage did not cover its input, so the
        # result must not replace the old file. Latch on skipped rather than
        # re-testing _tripped: in-flight successes landing after the breaker
        # refused the rest can dilute the failure share back under the
        # threshold, which would otherwise write a near-empty file.
        if self.skipped:
            if past_deadline(self.deadline):
                raise IncompleteRun(
                    f"{self.what}: time budget used up after {self.tried} of {total}, "
                    "keeping the old file"
                )
            raise IncompleteRun(
                f"{self.what}: {self.failed} of {self.tried} tried failed "
                "(upstream failing), stopping early, keeping the old file"
            )
        if self._tripped(total):
            raise IncompleteRun(
                f"{self.what}: {self.failed} of {self.tried} tried failed "
                "(upstream failing), keeping the old file"
            )
        _check_complete(self.what, self.failed, total)


def _search_store(
    client: OSMClient, store_id: str, query: str, deadline: float | None = None
) -> list[dict]:
    out = []
    for page in range(MAX_PAGES):
        for attempt in range(3):
            try:
                res = client.search(query, limit=100, offset=page * 100, store_id=store_id)
                break
            except OSMError:
                if attempt == 2 or past_deadline(deadline):
                    raise
                time.sleep(2 + attempt * 3)
        out += res.get("items") or []
        if not res.get("has_more"):
            break
    return out


def discover(deadline: float | None = None) -> dict:
    """Search each chain's store for every produce word. Writes RECORDS_FILE."""
    client = _job_client()
    picks = _pick_stores()
    tasks = [(p, q) for p in picks for q in PRODUCE_QUERIES]
    STATUS.state, STATUS.step, STATUS.done, STATUS.total = (
        "discovering",
        "Finding produce at each chain",
        0,
        len(tasks),
    )
    records: dict[str, dict] = {}
    lock = threading.Lock()
    gate = RunGate("produce discovery", deadline)

    def one(task):
        pick, query = task
        if not gate.admit(len(tasks)):
            with lock:
                STATUS.done += 1
            return
        try:
            items = _search_store(client, pick["store_id"], query, deadline)
            gate.note(False)
        except OSMError:
            gate.note(True)
            items = []
        found = []
        for it in items:
            prod = match_produce(it.get("productName", ""))
            basis = _basis(it) if prod else None
            if prod is None or basis is None:
                continue
            found.append((it, prod, basis))
        with lock:
            for it, prod, basis in found:
                rec = records.setdefault(
                    it["id"],
                    {
                        "id": it["id"],
                        "barcode": int(it.get("productBarcode") or 0),
                        "key": prod.key,
                        "name": it.get("productName", "").strip(),
                        "basis": basis[0],
                        "amount": basis[1],
                        "brands": [],
                    },
                )
                if pick["brand"] not in rec["brands"]:
                    rec["brands"].append(pick["brand"])
            STATUS.done += 1

    with ThreadPoolExecutor(JOB_PARALLEL) as ex:
        list(ex.map(one, tasks))
    gate.check(len(tasks))
    if not records:
        raise IncompleteRun("produce discovery found nothing, keeping the old file")
    payload = {
        "built_at": D.now_il().isoformat(),
        "stores": picks,
        "records": _keep_fresh(records.values(), "discovery"),
    }
    os.makedirs(CACHE_DIR, exist_ok=True)
    tmp = RECORDS_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)
    os.replace(tmp, RECORDS_FILE)
    log.info("produce discovery: %d records from %d chains", len(records), len(picks))
    return payload


def _load_records() -> dict | None:
    try:
        with open(RECORDS_FILE, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _keep_fresh(records, stage: str) -> list[dict]:
    """The records that are plain fresh produce. Pickles, salads, tins and frozen bags
    are left out before they are priced, which saves a store lookup for each. The
    names left out are logged, most common first, so a fresh name the allow-list drops
    by mistake shows up in the log."""
    kept: list[dict] = []
    left_out: Counter[str] = Counter()
    for rec in records:
        if is_fresh(rec["key"], rec["name"]):
            kept.append(rec)
        else:
            left_out[rec["name"]] += 1
    if left_out:
        top = ", ".join(f"{name} (×{n})" for name, n in left_out.most_common(8))
        log.info(
            "produce fresh filter (%s): kept %d, left out %d; most often: %s",
            stage,
            len(kept),
            sum(left_out.values()),
            top,
        )
    return kept


# ===========================================================================
#  Step 2: pricing
# ===========================================================================


def _is_internal(barcode: int) -> bool:
    """Chain-internal codes are reused by other chains for other things."""
    s = str(barcode)
    return (
        barcode < 100_000_000
        or s.startswith("7290000000")
        or s.startswith("999")
        or s.startswith("2")
    )


def _batches(records: list[dict], size: int = 20) -> list[list[dict]]:
    """Batches with no repeated barcode, so answers map back unambiguously."""
    batches: list[list[dict]] = []
    for rec in records:
        for b in batches:
            if len(b) < size and all(r["barcode"] != rec["barcode"] for r in b):
                b.append(rec)
                break
        else:
            batches.append([rec])
    return batches


def price(deadline: float | None = None) -> pd.DataFrame:
    """Price every discovered record at every store. Writes PRICES_FILE."""
    payload = _load_records() or discover(deadline)
    # A records file written before the fresh-only rule still holds processed products.
    records = _keep_fresh(payload["records"], "pricing")
    client = _job_client()
    chains = D.chains_df().set_index("chain_id")
    live = set(chains.index[chains["is_live"]])
    batches = _batches(records)
    STATUS.state, STATUS.step, STATUS.done, STATUS.total = (
        "pricing",
        "Pricing produce at every store",
        0,
        len(batches),
    )
    rows: list[dict] = []
    lock = threading.Lock()
    gate = RunGate("produce pricing", deadline)

    def one(batch: list[dict]):
        if not gate.admit(len(batches)):
            with lock:
                STATUS.done += 1
            return
        res = None
        for attempt in range(3):
            try:
                res = client.compare_prices([r["id"] for r in batch], current_only=False)
                break
            except OSMError:
                if attempt == 2 or past_deadline(deadline):
                    break
                time.sleep(2 + attempt * 4)
        gate.note(res is None)
        by_bc = {r["barcode"]: r for r in batch}
        out = []
        for comp in (res or {}).get("comparisons") or []:
            rec = by_bc.get(int(comp.get("productBarcode") or 0))
            if rec is None:
                continue
            internal = _is_internal(rec["barcode"])
            for ch in comp.get("chainComparison") or []:
                cid = ch.get("chainId")
                if cid not in live:
                    continue
                if internal and chains.at[cid, "brand"] not in rec["brands"]:
                    continue
                for sp in ch.get("storePrices") or []:
                    p = float(sp.get("totalPrice") or 0)
                    if p <= 0:
                        continue
                    out.append(
                        {
                            "key": rec["key"],
                            "barcode": rec["barcode"],
                            "name": rec["name"],
                            "basis": rec["basis"],
                            "amount": rec["amount"],
                            "chain_id": cid,
                            "store_id": sp.get("storeId"),
                            "shelf": p,
                            "current": bool(sp.get("isCurrent")),
                            "updated": sp.get("lastUpdated"),
                        }
                    )
        with lock:
            rows.extend(out)
            STATUS.done += 1

    with ThreadPoolExecutor(JOB_PARALLEL) as ex:
        list(ex.map(one, batches))
    gate.check(len(batches))
    clean = _clean_rows(pd.DataFrame(rows))
    df = _summarise_clean(clean)
    if df.empty:
        raise IncompleteRun("produce pricing found no prices, keeping the old file")
    os.makedirs(CACHE_DIR, exist_ok=True)
    tmp = PRICES_FILE + ".tmp"
    df.to_parquet(tmp, index=False)
    os.replace(tmp, PRICES_FILE)
    _append_history(df, clean)
    _frame_cache.clear()
    log.info("produce pricing: %d store prices", len(df))
    return df


def _fresh_only(df: pd.DataFrame) -> pd.DataFrame:
    """Rows whose product is the fresh fruit or vegetable, not a jar, tin, salad or
    frozen bag of it."""
    if df.empty:
        return df
    keep = [is_fresh(k, n) for k, n in zip(df["key"], df["name"].astype(str), strict=True)]
    return df[keep]


def _clean_rows(raw: pd.DataFrame) -> pd.DataFrame:
    """Every price record (current and earlier) of the fresh items, with its price
    per kg or per unit, inside the sanity range, oldest first."""
    # Before the outlier guard in _summarise_clean: with salads and pickles in, eggplant's
    # median came out at ₪28 a kilo and the real ₪5 eggplants were thrown out as outliers.
    raw = _fresh_only(raw)
    if raw.empty:
        return pd.DataFrame()
    raw = raw.copy()
    raw["updated"] = pd.to_datetime(raw["updated"], utc=True, errors="coerce")
    raw = raw.dropna(subset=["updated"])
    raw["price"] = raw["shelf"] / raw["amount"].where(raw["amount"] > 0, 1.0)
    lo_kg, hi_kg = PER_KG_RANGE
    lo_u, hi_u = PER_UNIT_RANGE
    ok = np.where(
        raw["basis"] == "kg", raw["price"].between(lo_kg, hi_kg), raw["price"].between(lo_u, hi_u)
    )
    raw = raw[ok].drop_duplicates(["barcode", "chain_id", "store_id", "updated", "shelf"])
    return raw.sort_values("updated")


def _summarise_rows(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per (product, chain, store): the current price per kg (or per
    unit), the previous price and the price 30 days ago."""
    return _summarise_clean(_clean_rows(raw))


def _summarise_clean(raw: pd.DataFrame) -> pd.DataFrame:
    if raw.empty:
        return pd.DataFrame()
    cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=30)
    out = []
    for (bc, cid, sid), g in raw.groupby(["barcode", "chain_id", "store_id"], sort=False):
        cur = g[g["current"]]
        if cur.empty:
            continue
        now_row = cur.iloc[-1]
        before = g[g["updated"] < now_row["updated"]]
        prev = before.iloc[-1] if not before.empty else None
        old = g[g["updated"] <= cutoff]
        p30 = (
            old.iloc[-1]["price"]
            if not old.empty
            else (now_row["price"] if now_row["updated"] <= cutoff else np.nan)
        )
        out.append(
            {
                "key": now_row["key"],
                "barcode": bc,
                "name": now_row["name"],
                "basis": now_row["basis"],
                "chain_id": cid,
                "store_id": sid,
                "price": round(float(now_row["price"]), 3),
                "updated": now_row["updated"],
                "prev_price": round(float(prev["price"]), 3) if prev is not None else np.nan,
                "prev_updated": prev["updated"] if prev is not None else pd.NaT,
                "price_30d": round(float(p30), 3) if np.isfinite(p30) else np.nan,
            }
        )
    df = pd.DataFrame(out)
    # Drop unit mix-ups: a store price far from the item's median.
    med = df.groupby(["key", "basis"])["price"].transform("median")
    return df[(df["price"] >= med * 0.3) & (df["price"] <= med * 3.5)].reset_index(drop=True)


def _snapshot(std: pd.DataFrame) -> dict[str, dict]:
    """One day's entry per item and basis, from the everyday varieties' store prices:
    the typical store price, the cheapest chain's typical price, and the store count."""
    snap = {}
    for (key, basis), g in std.groupby(["key", "basis"]):
        by_chain = g.groupby("chain_id")["price"].median()
        snap[f"{key}|{basis}"] = {
            "typical": round(float(g["price"].median()), 2),
            "cheapest_chain": round(float(by_chain.min()), 2),
            "stores": int(len(g)),
            # Per-chain medians, so day-of-week patterns per chain can be
            # measured later (weekday.py). Older snapshots lack this.
            "chains": {str(c): round(float(v), 2) for c, v in by_chain.items()},
        }
    return snap


def _rebuild_days(
    clean: pd.DataFrame,
    df: pd.DataFrame,
    today: pd.Timestamp,
    *,
    days: int = HISTORY_BACKFILL_DAYS,
) -> dict[str, dict[str, dict]]:
    """Past days' entries rebuilt from the older price records in `clean`.

    For each day before today, each store's price is its latest record on or before
    that day (a price holds until the store changes it), for the same everyday variety
    that today's snapshot uses at that chain. A day is kept for an item only when enough
    of today's stores already had a price on record, so the median is not a handful of
    stores. Entries carry "rebuilt": True."""
    if clean.empty or df.empty:
        return {}
    std = _standard(df)
    if std.empty:
        return {}
    pick = std[["key", "basis", "chain_id", "barcode"]].drop_duplicates()
    today_stores = std.groupby(["key", "basis"])["store_id"].nunique()
    rec = clean.merge(pick, on=["key", "basis", "chain_id", "barcode"])
    if rec.empty:
        return {}
    rec = rec.assign(
        day=rec["updated"].dt.tz_convert(ISRAEL_TZ).dt.tz_localize(None).dt.normalize()
    )
    # The last price each store set on each day.
    rec = rec.sort_values("updated").drop_duplicates(
        ["key", "basis", "chain_id", "barcode", "store_id", "day"], keep="last"
    )
    today = pd.Timestamp(today).normalize()
    first = max(rec["day"].min(), today - pd.Timedelta(days=days))
    ids = ["key", "basis", "chain_id", "barcode", "store_id"]
    gid = rec.groupby(ids, sort=False).ngroup().to_numpy()
    meta = rec[ids].assign(_g=gid).drop_duplicates("_g").sort_values("_g")
    meta = meta.drop(columns="_g").reset_index(drop=True)
    # Days as whole numbers (days since 1970), so units and time zones can't get in the way.
    days_of = rec["day"].to_numpy().astype("datetime64[D]").astype(np.int64)
    prices_of = rec["price"].to_numpy(dtype=float)
    first_n = int(np.datetime64(first.date(), "D").astype(np.int64))
    # Each store's price as of the day before the window, then rolled forward a day at a
    # time: a price holds until the store sets a new one. Within a day each store has one
    # record (its last), see above.
    state = np.full(len(meta), np.nan)
    before = days_of < first_n
    if before.any():
        last = pd.Series(prices_of[before]).groupby(gid[before]).last()
        state[last.index.to_numpy()] = last.to_numpy()
    day_idx = {int(d): np.flatnonzero(days_of == d) for d in np.unique(days_of[~before])}
    out: dict[str, dict[str, dict]] = {}
    for day in pd.date_range(first, today - pd.Timedelta(days=1), freq="D"):
        idx = day_idx.get(int(np.datetime64(day.date(), "D").astype(np.int64)))
        if idx is not None:
            state[gid[idx]] = prices_of[idx]
        have = ~np.isnan(state)
        if not have.any():
            continue
        asof = meta[have].assign(price=state[have])
        # The same unit guard as the live prices: a store far from the item's median.
        med = asof.groupby(["key", "basis"])["price"].transform("median")
        day_rows = asof[(asof["price"] >= med * 0.3) & (asof["price"] <= med * 3.5)]
        n = day_rows.groupby(["key", "basis"])["store_id"].nunique()
        need = (today_stores * HISTORY_MIN_COVERAGE).clip(lower=HISTORY_MIN_STORES)
        ok = n[n >= need.reindex(n.index)].index
        if len(ok) == 0:
            continue
        keep = day_rows.set_index(["key", "basis"]).index.isin(ok)
        snap = _snapshot(day_rows[keep])
        for v in snap.values():
            v["rebuilt"] = True
        out[day.strftime("%Y-%m-%d")] = snap
    return out


def _merge_history(
    hist: dict, today: str, snap: dict, rebuilt: dict, keep_days: int = HISTORY_KEEP_DAYS
) -> dict:
    """Today's snapshot replaces today's entry. Rebuilt entries fill in past days but
    never replace a day's recorded (live) entry for that item."""
    hist = dict(hist)
    for day, items in rebuilt.items():
        if day >= today:
            continue
        cur = dict(hist.get(day, {}))
        for k, v in items.items():
            old = cur.get(k)
            if old is None or old.get("rebuilt"):
                cur[k] = v
        hist[day] = cur
    hist[today] = snap
    for day in sorted(hist)[:-keep_days]:
        hist.pop(day)
    return hist


def _append_history(df: pd.DataFrame, clean: pd.DataFrame | None = None) -> None:
    if df.empty:
        return
    try:
        with open(HISTORY_FILE, encoding="utf-8") as f:
            hist = json.load(f)
    except (OSError, ValueError):
        hist = {}
    now = D.now_il()
    today = now.strftime("%Y-%m-%d")
    snap = _snapshot(_standard(df))
    rebuilt = {}
    if clean is not None:
        try:
            rebuilt = _rebuild_days(clean, df, now.tz_localize(None))
        except Exception:  # the live snapshot must still be written
            log.exception("produce history: rebuilding past days failed")
    hist = _merge_history(hist, today, snap, rebuilt)
    tmp = HISTORY_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(hist, f, ensure_ascii=False)
    os.replace(tmp, HISTORY_FILE)


# ===========================================================================
#  Background refresh
# ===========================================================================


def refresh(force: bool = False, deadline: float | None = None) -> None:
    """Rediscover weekly, reprice every few hours. Safe to call often."""
    if not _LOCK.acquire(blocking=False):
        return
    try:
        rec_age = _age_h(RECORDS_FILE)
        if force or rec_age is None or rec_age > DISCOVER_EVERY_H:
            try:
                discover(deadline)
            except Exception:
                if _load_records() is None or past_deadline(deadline):
                    raise
                log.exception("produce discovery failed; pricing with the last product list")
        price_age = _age_h(PRICES_FILE)
        if force or price_age is None or price_age > PRICE_EVERY_H or (rec_age is None):
            price(deadline)
        STATUS.state, STATUS.error = "idle", ""
    except Exception as exc:  # keep the thread alive; show the error
        log.exception("produce refresh failed")
        STATUS.state, STATUS.error = "error", str(exc)
    finally:
        _LOCK.release()


def is_building() -> bool:
    return _LOCK.locked()


def built_age() -> float | None:
    return _age_h(PRICES_FILE)


# ===========================================================================
#  Reading: frames for the pages
# ===========================================================================

_frame_cache: dict[str, object] = {}


def prices() -> pd.DataFrame:
    """Store-level produce prices joined to the store directory (empty until
    the first pricing run finishes)."""
    try:
        mtime = os.path.getmtime(PRICES_FILE)
    except OSError:
        return pd.DataFrame()
    hit = _frame_cache.get("prices")
    if hit is not None and hit[0] == mtime:
        return hit[1]
    # Files written before the fresh-only rule still hold processed products.
    df = _fresh_only(pd.read_parquet(PRICES_FILE))
    st = D.stores_df()[
        [
            "store_id",
            "store_name",
            "address",
            "city",
            "city_en",
            "store_en",
            "area_id",
            "brand",
            "banner",
            "dot_lat",
            "dot_lon",
            "feed_at",
            "products",
            "is_live",
        ]
    ]
    df = df.merge(st, on="store_id", how="left")
    ch = D.chains_df().set_index("chain_id")
    # A feed that has stopped publishing (see LIVE_FEED_DAYS) no longer counts toward
    # prices, "cheapest at" or the deals, even if the price file was built before it went quiet.
    df = df[df["chain_id"].map(ch["is_live"]).fillna(False).astype(bool)].copy()
    df["brand"] = df["brand"].fillna(df["chain_id"].map(ch["brand"]))
    df["banner"] = df["banner"].fillna(df["chain_id"].map(ch["banner"]))
    df["organic"] = df["name"].str.contains(ORGANIC)
    df["item"] = df["key"].map(lambda k: PRODUCE_BY_KEY[k].en)
    df["kind"] = df["key"].map(lambda k: PRODUCE_BY_KEY[k].kind)
    _frame_cache["prices"] = (mtime, df)
    return df


def _standard(df: pd.DataFrame) -> pd.DataFrame:
    """The everyday variety of each item at each chain: the non-organic
    product that the most of the chain's stores sell. Comparing these
    avoids pitting one chain's organic cherry tomatoes against another's
    plain ones."""
    d = df[~df["name"].str.contains(ORGANIC)] if "organic" not in df else df[~df["organic"]]
    if d.empty:
        return d
    cover = (
        d.groupby(["key", "basis", "chain_id", "barcode"])
        .agg(n=("store_id", "nunique"), med=("price", "median"))
        .reset_index()
    )
    # Among the varieties most of the chain's stores carry (at least 40% as
    # widely as its most common one), the cheapest: the loose, everyday kind
    # rather than a packed premium one.
    top_n = cover.groupby(["key", "basis", "chain_id"])["n"].transform("max")
    cover = cover[cover["n"] >= top_n * 0.4]
    best = cover.sort_values("med").drop_duplicates(["key", "basis", "chain_id"])
    return d.merge(
        best[["key", "basis", "chain_id", "barcode"]], on=["key", "basis", "chain_id", "barcode"]
    )


def standard() -> pd.DataFrame:
    df = prices()
    return _standard(df) if not df.empty else df


def main_basis(std: pd.DataFrame) -> pd.DataFrame:
    """Per item, keep the basis most stores price it by (kg for most produce,
    unit for lettuce, herbs, pineapple)."""
    if std.empty:
        return std
    n = std.groupby(["key", "basis"])["store_id"].nunique().rename("n").reset_index()
    pick = n.sort_values("n", ascending=False).drop_duplicates("key")[["key", "basis"]]
    return std.merge(pick, on=["key", "basis"])


def summary() -> pd.DataFrame:
    """One row per produce item: typical price, cheapest chain, 30-day move."""
    std = main_basis(standard())
    if std.empty:
        return pd.DataFrame()
    month = D.now_il().month
    rows = []
    for key, g in std.groupby("key"):
        p = PRODUCE_BY_KEY[key]
        by_brand = g.groupby("brand")["price"].median().sort_values()
        cheapest_store = g.loc[g["price"].idxmin()]
        both = g.dropna(subset=["price_30d"])
        move = (
            (both["price"] / both["price_30d"] - 1) * 100
            if not both.empty
            else pd.Series(dtype=float)
        )
        recent = g[
            (g["updated"] >= pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=21))
            & g["prev_price"].notna()
        ]
        cuts = int((recent["price"] < recent["prev_price"]).sum())
        rises = int((recent["price"] > recent["prev_price"]).sum())
        rows.append(
            {
                "key": key,
                "item": p.en,
                "he": p.he,
                "emoji": p.emoji,
                "kind": p.kind,
                "label": p.label,
                "basis": g["basis"].iloc[0],
                "typical": float(g["price"].median()),
                "cheapest_brand": by_brand.index[0],
                "cheapest_brand_price": float(by_brand.iloc[0]),
                "dearest_brand": by_brand.index[-1],
                "dearest_brand_price": float(by_brand.iloc[-1]),
                "min": float(g["price"].min()),
                "cheapest_store": cheapest_store["store_name"],
                "cheapest_store_banner": cheapest_store["banner"],
                "cheapest_store_city": cheapest_store["city"],
                "stores": int(g["store_id"].nunique()),
                "chains": int(g["brand"].nunique()),
                # Most stores keep a price for weeks, so a median would read 0%;
                # a trimmed mean shows the drift across all of them.
                "move_30d": float(_trimmed_mean(move)) if len(move) >= 5 else np.nan,
                "move_n": int(len(move)),
                "cuts_21d": cuts,
                "rises_21d": rises,
                # Of the stores that changed the price in the last three weeks:
                # % raising minus % cutting (-100 = every change was a cut).
                "net_move": (rises - cuts) / (rises + cuts) * 100 if rises + cuts >= 8 else np.nan,
                "in_season": month in p.months,
                "year_round": len(p.months) == 12,
                "months": p.months,
            }
        )
    out = pd.DataFrame(rows)
    return out.sort_values(["kind", "typical"], ignore_index=True)


def _trimmed_mean(x: pd.Series, cut: float = 0.05) -> float:
    x = x.clip(-60, 60).sort_values()
    k = int(len(x) * cut)
    return float(x.iloc[k : len(x) - k].mean()) if len(x) > 2 * k else float(x.mean())


def brand_matrix() -> pd.DataFrame:
    """Median price per item and chain (everyday variety, main basis)."""
    std = main_basis(standard())
    if std.empty:
        return pd.DataFrame()
    m = (
        std.groupby(["key", "brand"])
        .agg(price=("price", "median"), stores=("store_id", "nunique"))
        .reset_index()
    )
    typical = std.groupby("key")["price"].median().rename("typical")
    m = m.merge(typical, on="key")
    m["vs_typical"] = (m["price"] / m["typical"] - 1) * 100
    m["item"] = m["key"].map(lambda k: PRODUCE_BY_KEY[k].label)
    return m


def varieties(key: str) -> pd.DataFrame:
    df = prices()
    if df.empty:
        return df
    g = df[df["key"] == key]
    return (
        g.groupby(["name", "brand", "basis", "organic"])
        .agg(price=("price", "median"), low=("price", "min"), stores=("store_id", "nunique"))
        .reset_index()
        .sort_values(["basis", "price"], ignore_index=True)
    )


def history() -> pd.DataFrame:
    try:
        with open(HISTORY_FILE, encoding="utf-8") as f:
            hist = json.load(f)
    except (OSError, ValueError):
        return pd.DataFrame()
    rows = []
    for day, snap in hist.items():
        for k, v in snap.items():
            key, basis = k.split("|")
            rows.append(
                {"date": pd.Timestamp(day), "key": key, "basis": basis, "rebuilt": False, **v}
            )
    return pd.DataFrame(rows)


def _pack_kind(name: object) -> str:
    text = str(name)
    if LOOSE.search(text):
        return "loose"
    if PACKED.search(text) or WEIGHED.search(text):
        return "packed"
    return "unmarked"


def _with_typical(std: pd.DataFrame) -> pd.DataFrame:
    """Adds `typical` (the item's price for its pack kind) and `_chains` (how many chains
    sell that kind). Each chain counts once: the typical is the median of the chains' own
    medians. A median over store rows lets one chain with many stores set it alone."""
    per_chain = std.groupby(["key", "_kind", "chain_id"])["price"].median().rename("chain_med")
    by_kind = per_chain.reset_index().groupby(["key", "_kind"])
    typical = by_kind["chain_med"].median().rename("typical").reset_index()
    chains = by_kind["chain_id"].nunique().rename("_chains").reset_index()
    base = std.drop(columns=[c for c in ("typical", "_chains") if c in std.columns])
    return base.merge(typical, on=["key", "_kind"], how="left").merge(
        chains, on=["key", "_kind"], how="left"
    )


def deals(min_off: float = 30.0) -> pd.DataFrame:
    """Store prices at least `min_off`% under the item's typical price, and
    big recent price cuts."""
    std = main_basis(standard())
    if std.empty:
        return pd.DataFrame()
    # Like-for-like: a store price is compared only with the typical price of the same
    # kind of pack, and only where enough chains sell that kind to set one. (Processed
    # products are already gone: prices() keeps fresh produce only.)
    std = _with_typical(std.assign(_kind=std["name"].map(_pack_kind)))
    d = std[std["_chains"] >= LIKE_FOR_LIKE_MIN_CHAINS].copy()
    # Unit guard: a price below OUTLIER_LOW of the typical is almost always a unit
    # mix-up (per kilo against per item, say), not a deal. The price check drops the same.
    d = d[d["price"] >= d["typical"] * OUTLIER_LOW].copy()
    # Market check: items with a wholesale twin must not sell far under the wholesale price.
    from wholesale import market_floor  # noqa: PLC0415 (the wholesale module reads its cache)

    floor = market_floor()
    if not floor.empty:
        d = d.merge(floor, on=["key", "basis"], how="left")
        d = d[d["wholesale"].isna() | (d["price"] >= d["wholesale"] * MARKET_FLOOR)].drop(
            columns="wholesale"
        )
    d["off"] = (1 - d["price"] / d["typical"]) * 100
    d["cut"] = (1 - d["price"] / d["prev_price"]) * 100
    recent = d["updated"] >= pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=14)
    hits = d[(d["off"] >= min_off) | (recent & (d["cut"] >= min_off))].copy()
    hits["item"] = hits["key"].map(lambda k: PRODUCE_BY_KEY[k].label)
    return hits.sort_values("off", ascending=False, ignore_index=True)


__all__ = [
    "PRODUCE",
    "STATUS",
    "refresh",
    "prices",
    "summary",
    "brand_matrix",
    "varieties",
    "history",
    "deals",
    "is_building",
    "built_age",
    "standard",
    "main_basis",
]
