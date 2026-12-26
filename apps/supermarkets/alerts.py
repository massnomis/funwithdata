"""Basket price alerts: which sales matter for a basket, in which area and aisles.

Three rules, all over the basket's packaged products:

* deal: a chain's promotion on the item saves at least the watch's threshold
  (default 10%) against its shelf price. Only item deals, and only ones not ended.
* typical: a store's price is at least 15% under the national typical price. The
  store's price must be confirmed by other stores (catalog.MIN_AGREE within
  catalog.AGREE_BAND), no deeper than catalog.CONFIRMED_MAX_OFF, and recent.
* drop: a store's price fell at least 5% since the last hourly check (saved watches
  only; the live panel on the Basket page has no earlier prices to compare with).

The sanity rules are the ones catalog.store_deals uses. A watch names a basket code
(nav.py ?b= format), an area (towns, municipal areas, or within N km of a town),
optional aisles (categories.categorize on the product name) and a threshold.

Saved watches live in cache/alerts/watches.json and only the owner can make them
(an owner key from secrets.toml in the page URL). The hourly job in jobs.py calls
check_watches(), which adds new sales to a feed in cache/alerts/state.json. The feed
is shown on the Basket page to the owner only. Nothing is sent anywhere.
"""

from __future__ import annotations

import functools
import hmac
import json
import logging
import math
import os
import pickle
import threading
import time
import tomllib
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime

import catalog as C
import data as D
import nav
import numpy as np
import pandas as pd
from categories import CATEGORY_ORDER, categorize
from config import APP_DIR, CACHE_DIR, norm_city

log = logging.getLogger(__name__)

ALERTS_DIR = os.path.join(CACHE_DIR, "alerts")
AISLE_DIR = os.path.join(ALERTS_DIR, "aisles")  # one snapshot file per aisle
WATCHES_FILE = os.path.join(ALERTS_DIR, "watches.json")
STATE_FILE = os.path.join(ALERTS_DIR, "state.json")
SECRETS_FILE = os.path.join(APP_DIR, ".streamlit", "secrets.toml")

DEAL_MIN_OFF = 10.0  # default threshold: a chain deal must save at least this much
TYPICAL_MIN_OFF = 15.0  # a store price this far under the national typical
DROP_MIN_PCT = 5.0  # a store price that fell this much since the last check
THRESHOLD_RANGE = (5.0, 50.0)
MAX_WATCHES = 50
FEED_KEEP = 200  # newest sales kept for the owner's list
SALES_PRODUCTS_MAX = 40  # an aisle with no basket: its best sellers, by number of stores
AISLE_MIN_PRICED = 0.8  # a snapshot is saved only when this share of its products priced
AISLE_CHAINS = 8  # promotions for an aisle are checked at this many biggest chains (not all 16)
AISLE_REFRESH_SEC = 3 * 3600  # the background job rebuilds every aisle this often
KEEP_KNOWN_DAYS = 45  # a sale already listed is not listed again for this long


# ---------------------------------------------------------------------------
# Area and aisle filters
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Area:
    """Empty means anywhere in Israel."""

    towns: tuple[str, ...] = ()
    area_ids: tuple[str, ...] = ()
    near_town: str = ""
    near_km: float = 0.0

    @property
    def is_everywhere(self) -> bool:
        return not (self.towns or self.area_ids or (self.near_town and self.near_km > 0))

    def describe(self) -> str:
        if self.is_everywhere:
            return "anywhere in Israel"
        parts = []
        if self.towns:
            parts.append(", ".join(self.towns))
        if self.area_ids:
            parts.append("areas " + ", ".join(self.area_ids))
        if self.near_town and self.near_km > 0:
            parts.append(f"within {self.near_km:g} km of {self.near_town}")
        return "; ".join(parts)

    def to_dict(self) -> dict:
        return {
            "towns": list(self.towns),
            "area_ids": list(self.area_ids),
            "near_town": self.near_town,
            "near_km": self.near_km,
        }

    @classmethod
    def from_dict(cls, d: dict) -> Area:
        return cls(
            tuple(str(t) for t in d.get("towns") or ()),
            tuple(str(a) for a in d.get("area_ids") or ()),
            str(d.get("near_town") or ""),
            float(d.get("near_km") or 0.0),
        )


def _km(lat0: float, lon0: float, lat: pd.Series, lon: pd.Series) -> pd.Series:
    la = pd.to_numeric(lat, errors="coerce").to_numpy(dtype=float)
    lo = pd.to_numeric(lon, errors="coerce").to_numpy(dtype=float)
    p1, p2 = math.radians(lat0), np.radians(la)
    dphi = p2 - p1
    dlam = np.radians(lo - lon0)
    h = np.sin(dphi / 2) ** 2 + math.cos(p1) * np.cos(p2) * np.sin(dlam / 2) ** 2
    return pd.Series(6371.0 * 2 * np.arcsin(np.sqrt(h)), index=lat.index)


def area_mask(stores: pd.DataFrame, area: Area) -> pd.Series:
    """Which store rows lie in the area."""
    if area.is_everywhere:
        return pd.Series(True, index=stores.index)
    mask = pd.Series(False, index=stores.index)
    if area.towns:
        mask |= stores["city"].isin(area.towns)
    if area.area_ids:
        mask |= stores["area_id"].astype(str).isin(area.area_ids)
    if area.near_town and area.near_km > 0:
        centre = D.city_coords().get(norm_city(area.near_town))
        if centre:
            mask |= (
                _km(centre[0], centre[1], stores["lat"], stores["lon"]) <= area.near_km
            ).fillna(False)
    return mask.fillna(False).astype(bool)


def aisle_of(pp: D.ProductPrices) -> str:
    return categorize(pp.name)


# ---------------------------------------------------------------------------
# The rules
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Group:
    """A basket line: one packaged product, or several that any of which will do."""

    label: str
    barcodes: tuple[int, ...]


def groups_of(items: list[dict]) -> list[Group]:
    """Packaged lines of a basket. Produce is priced by the kilo, so it is not watched."""
    return [
        Group(str(it.get("label") or it.get("id")), tuple(int(b) for b in it.get("barcodes") or ()))
        for it in items
        if it.get("kind") == "product" and it.get("barcodes")
    ]


@dataclass(frozen=True)
class Sale:
    rule: str  # "deal" | "typical" | "drop"
    key: str  # stable: the same sale is not announced twice
    item: str
    barcode: int
    aisle: str
    store: str
    city: str
    price: float
    was: float
    off: float
    text: str
    chain: str = ""  # chain_id, for merging a chain's deals on several items
    towns: tuple[str, ...] = ()


def _places(towns) -> str:
    names = sorted({str(c) for c in towns if str(c).strip()})
    if not names:
        return ""
    more = f" +{len(names) - 3}" if len(names) > 3 else ""
    return ", ".join(names[:3]) + more


def _store_label(row) -> str:
    banner = str(getattr(row, "banner", "") or "")
    name = str(getattr(row, "store_name", "") or "")
    return f"{banner} · {name}" if banner and name and name != banner else (banner or name)


def checked_stores(pp: D.ProductPrices, now: pd.Timestamp) -> pd.DataFrame:
    """Every store's price with the sanity flags catalog.store_deals uses: how many
    stores agree on it, how far under typical it is, and whether it is recent."""
    s = pp.stores
    if s.empty or not np.isfinite(pp.typical) or pp.typical <= 0:
        return pd.DataFrame()
    s = s.copy()
    s["barcode"] = pp.barcode
    s["agree"] = C._agreeing_stores(s)
    s["off"] = (1 - s["price"] / pp.typical) * 100
    s["recent"] = s["last_changed"] >= now - pd.Timedelta(days=C.MAX_PRICE_AGE_DAYS)
    return s


def _deal_sales(label, bc, aisle, stores, promos, threshold, now) -> list[Sale]:
    if promos is None or promos.empty:
        return []
    p = promos[promos["item_deal"].astype(bool)]
    p = p[p["saving_pct"].between(threshold, C.CONFIRMED_MAX_OFF)]
    ends = pd.to_datetime(p["ends"], utc=True, errors="coerce")
    p = p[ends.isna() | (ends > now)]
    out = []
    for r in p.itertuples():
        here = stores[stores["chain_id"] == r.chain_id]
        if here.empty:
            continue
        towns = tuple(sorted({str(c) for c in here["city"] if str(c).strip()}))
        where = _places(towns)
        out.append(
            Sale(
                rule="deal",
                key=f"deal|{bc}|{r.chain_id}|{r.deal}|{float(r.per_unit):.2f}",
                item=label,
                barcode=int(bc),
                aisle=aisle,
                store=str(r.banner),
                city=where,
                price=float(r.per_unit),
                was=float(r.shelf),
                off=float(r.saving_pct),
                text=(
                    f"{label}: ₪{r.per_unit:.2f} at {r.banner} on promotion "
                    f"({r.saving_pct:.0f}% under the shelf ₪{r.shelf:.2f})"
                    + (f" · {where}" if where else "")
                ),
                chain=str(r.chain_id),
                towns=towns,
            )
        )
    return out


def _lowest(values) -> float:
    """The lowest finite value, or NaN when there is none."""
    vals = [v for v in values if not math.isnan(v)]
    return min(vals) if vals else float("nan")


def _merge_chain_deals(sales: list[Sale]) -> list[Sale]:
    """One chain's deals on several basket items, in the same area, make one sale: a
    single line that names the items. Other rules pass through unchanged."""
    by_chain: dict[str, list[Sale]] = {}
    out: list[Sale] = []
    for s in sales:
        if s.rule == "deal":
            by_chain.setdefault(s.chain, []).append(s)
        else:
            out.append(s)
    for chain, group in by_chain.items():
        group.sort(key=lambda s: s.item)
        names = ", ".join(dict.fromkeys(s.item for s in group))
        bcs = sorted({s.barcode for s in group})
        top = max(group, key=lambda s: s.off)
        towns = tuple(sorted({t for s in group for t in s.towns}))
        where = _places(towns)
        n = len(bcs)
        out.append(
            Sale(
                rule="deal",
                key=f"deal|{chain}|" + ".".join(str(b) for b in bcs),
                item=names,
                barcode=0,
                aisle=top.aisle,
                store=top.store,
                city=where,
                # the lowest deal price and the lowest shelf price of the group
                price=_lowest(s.price for s in group),
                was=_lowest(s.was for s in group),
                off=top.off,
                text=(
                    f"{top.store} chain deal on {n} item{'s' if n != 1 else ''}: {names}"
                    f" (up to {top.off:.0f}% off)" + (f" · {where}" if where else "")
                ),
                chain=chain,
                towns=towns,
            )
        )
    return out


def _typical_sales(label, bc, aisle, stores, typical) -> list[Sale]:
    s = stores[
        (stores["agree"] >= C.MIN_AGREE)
        & stores["off"].between(TYPICAL_MIN_OFF, C.CONFIRMED_MAX_OFF)
        & stores["recent"].astype(bool)
    ]
    return [
        Sale(
            rule="typical",
            key=f"typical|{bc}|{r.store_id}|{float(r.price):.2f}",
            item=label,
            barcode=int(bc),
            aisle=aisle,
            store=_store_label(r),
            city=str(r.city),
            price=float(r.price),
            was=float(typical),
            off=float(r.off),
            text=(
                f"{label}: ₪{r.price:.2f} at {_store_label(r)}, {r.off:.0f}% under the "
                f"typical ₪{typical:.2f}" + (f" · {r.city}" if r.city else "")
            ),
        )
        for r in s.itertuples()
    ]


def _drop_sales(label, bc, aisle, stores, prev_prices: dict) -> list[Sale]:
    out = []
    for r in stores[stores["recent"].astype(bool)].itertuples():
        prev = prev_prices.get(str(r.store_id))
        if not prev or prev <= 0:
            continue
        drop = (prev - float(r.price)) / prev * 100
        if DROP_MIN_PCT <= drop <= C.CONFIRMED_MAX_OFF:
            out.append(
                Sale(
                    rule="drop",
                    key=f"drop|{bc}|{r.store_id}|{float(r.price):.2f}",
                    item=label,
                    barcode=int(bc),
                    aisle=aisle,
                    store=_store_label(r),
                    city=str(r.city),
                    price=float(r.price),
                    was=float(prev),
                    off=float(drop),
                    text=(
                        f"{label}: ₪{r.price:.2f} at {_store_label(r)}, down {drop:.0f}% "
                        f"since the last check (was ₪{prev:.2f})"
                    ),
                )
            )
    return out


def find_sales(
    groups: list[Group],
    prices: dict[int, D.ProductPrices],
    promos: dict[int, pd.DataFrame],
    area: Area,
    aisles: set[str] | frozenset[str],
    threshold: float,
    now: pd.Timestamp,
    last: dict | None = None,
    aisle_map: dict[int, str] | None = None,
) -> list[Sale]:
    """Every sale on the basket's packaged items at stores in the area, in the chosen
    aisles. `last` maps barcode -> store -> the price at the last check; pass it to
    include the drop rule. Biggest saving first."""
    out: list[Sale] = []
    for g in groups:
        for bc in g.barcodes:
            pp = prices.get(bc)
            if pp is None or pp.empty:
                continue
            aisle = aisle_map[bc] if aisle_map and bc in aisle_map else aisle_of(pp)
            if aisles and aisle not in aisles:
                continue
            checked = checked_stores(pp, now)
            if checked.empty:
                continue
            local = checked[area_mask(checked, area)]
            if local.empty:
                continue
            out += _deal_sales(g.label, bc, aisle, local, promos.get(bc), threshold, now)
            out += _typical_sales(g.label, bc, aisle, local, pp.typical)
            if last is not None:
                out += _drop_sales(g.label, bc, aisle, local, last.get(str(bc), {}))
    out = _merge_chain_deals(out)
    out.sort(key=lambda s: s.off, reverse=True)
    seen, unique = set(), []
    for s in out:
        if s.key not in seen:
            seen.add(s.key)
            unique.append(s)
    return unique


BACKGROUND_WORKERS = 2  # of the client's 6 request slots


def promos_for(
    prices: dict[int, D.ProductPrices], workers: int = 6, max_chains: int = 16
) -> dict[int, pd.DataFrame]:
    """Current chain promotions per barcode, at the `max_chains` biggest chains. A failed
    lookup counts as no promotions."""

    def one(item: tuple[int, D.ProductPrices]) -> tuple[int, pd.DataFrame]:
        bc, pp = item
        try:
            # one product at a time (the background job) also means few chains at a time
            return bc, D.product_promotions(
                pp, max_chains=max_chains, workers=6 if workers > 1 else BACKGROUND_WORKERS
            )
        except Exception:  # keep the page or the job alive
            log.exception("promotions for %s failed", bc)
            return bc, pd.DataFrame()

    if not prices:
        return {}
    with ThreadPoolExecutor(max(1, min(workers, len(prices)))) as ex:
        return dict(ex.map(one, list(prices.items())))


def best_seller_barcodes(aisles) -> list[int]:
    """The best-selling products of each chosen aisle: up to SALES_PRODUCTS_MAX per
    aisle, most stores first (catalog.products() is the aisle catalogue)."""
    prods = C.products()
    if prods.empty or not aisles:
        return []
    out: list[int] = []
    for aisle in aisles:
        top = prods[prods["category"] == aisle].sort_values("stores", ascending=False)
        out += [int(b) for b in top["barcode"].head(SALES_PRODUCTS_MAX)]
    return list(dict.fromkeys(out))


def live_sales(
    groups: list[Group],
    prices: dict[int, D.ProductPrices],
    promos: dict[int, pd.DataFrame],
    towns: list[str] | tuple[str, ...],
    aisles: set[str] | frozenset[str],
    now: pd.Timestamp,
) -> list[Sale]:
    """The Basket page's 'Sales near you': the deal and typical rules, at the towns
    picked there, with the default 10% threshold."""
    return find_sales(
        groups, prices, promos, Area(towns=tuple(towns)), aisles, DEAL_MIN_OFF, now, last=None
    )


# ---------------------------------------------------------------------------
# Saved watches and state (cache/alerts/)
# ---------------------------------------------------------------------------


def _read_json(path: str, default):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def _write_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def load_watches() -> list[dict]:
    data = _read_json(WATCHES_FILE, [])
    if not isinstance(data, list):
        return []
    return [w for w in data if isinstance(w, dict) and w.get("id")]


_state_lock = threading.RLock()  # watches and feed are read, changed and saved


def _locked(fn):
    @functools.wraps(fn)
    def inner(*args, **kwargs):
        with _state_lock:
            return fn(*args, **kwargs)

    return inner


@_locked
def add_watch(*, name: str, code: str, area: Area, aisles, threshold: float) -> dict:
    watches = load_watches()
    if len(watches) >= MAX_WATCHES:
        raise ValueError(f"at most {MAX_WATCHES} watches")
    if not groups_of(nav.decode(code)):
        raise ValueError("the basket has no packaged products to watch")
    lo, hi = THRESHOLD_RANGE
    watch = {
        "id": uuid.uuid4().hex[:10],
        "name": (name or "").strip()[:60] or "Basket alert",
        "code": code,
        "area": area.to_dict(),
        "aisles": sorted({str(a) for a in aisles}),
        "threshold": min(hi, max(lo, float(threshold))),
        "created": datetime.now(UTC).isoformat(timespec="minutes"),
    }
    watches.append(watch)
    _write_json(WATCHES_FILE, watches)
    return watch


@_locked
def delete_watch(watch_id: str) -> bool:
    watches = load_watches()
    kept = [w for w in watches if w["id"] != watch_id]
    if len(kept) == len(watches):
        return False
    _write_json(WATCHES_FILE, kept)
    return True


def _load_state() -> dict:
    s = _read_json(STATE_FILE, {})
    if not isinstance(s, dict):
        s = {}
    return {
        "last": s.get("last") if isinstance(s.get("last"), dict) else {},
        "known": s.get("known") if isinstance(s.get("known"), dict) else {},
        "feed": s.get("feed") if isinstance(s.get("feed"), list) else [],
        "checked": s.get("checked"),
    }


def _save_state(state: dict) -> None:
    _write_json(STATE_FILE, state)


def load_feed() -> list[dict]:
    """Sales found by the saved watches, newest first. Each has key, line, watch, at, seen."""
    feed = _load_state()["feed"]
    return sorted(
        (e for e in feed if isinstance(e, dict)), key=lambda e: str(e.get("at", "")), reverse=True
    )


def load_checked() -> str | None:
    return _load_state()["checked"]


def unseen_count() -> int:
    return sum(1 for e in load_feed() if not e.get("seen"))


@_locked
def mark_all_seen() -> int:
    """The owner has read the list: clear every 'new' marker. Returns how many changed."""
    state = _load_state()
    changed = 0
    for e in state["feed"]:
        if isinstance(e, dict) and not e.get("seen"):
            e["seen"] = True
            changed += 1
    if changed:
        _save_state(state)
    return changed


def remember(last: dict, prices: dict[int, D.ProductPrices]) -> None:
    """Keep every store's price as the reference for the next check."""
    for bc, pp in prices.items():
        if pp.empty:
            continue
        last[str(bc)] = {
            str(sid): float(p)
            for sid, p in zip(pp.stores["store_id"], pp.stores["price"], strict=False)
        }


def _prune_known(known: dict, now: datetime) -> None:
    cutoff = now.timestamp() - KEEP_KNOWN_DAYS * 86400
    for key in list(known):
        try:
            when = datetime.fromisoformat(known[key]).timestamp()
        except (TypeError, ValueError):
            when = 0.0
        if when < cutoff:
            del known[key]


# ---------------------------------------------------------------------------
# The hourly check
# ---------------------------------------------------------------------------


def check_watches(
    now: datetime | None = None,
    *,
    price_fetch=None,
    promo_fetch=None,
) -> dict:
    """One pass over every saved watch. Each sale not listed before goes to the feed
    as new. Prices are remembered for the drop rule. Nothing leaves the machine."""
    now = now or datetime.now(UTC)
    if now.tzinfo is None:
        now = now.replace(tzinfo=UTC)
    watches = load_watches()
    if not watches:
        return {"watches": 0, "new": 0}
    price_fetch = price_fetch or D.many_product_prices
    promo_fetch = promo_fetch or promos_for
    ts = pd.Timestamp(now)
    at = now.isoformat(timespec="minutes")

    state = _load_state()
    plans = [
        (
            w,
            groups_of(nav.decode(str(w.get("code") or ""))),
            Area.from_dict(w.get("area") or {}),
            frozenset(str(a) for a in w.get("aisles") or ()),
            float(w.get("threshold") or DEAL_MIN_OFF),
        )
        for w in watches
    ]
    barcodes = sorted({bc for _, gs, *_ in plans for g in gs for bc in g.barcodes})
    prices = price_fetch(barcodes) if barcodes else {}
    promos = promo_fetch(prices) if prices else {}

    feed = [e for e in state["feed"] if isinstance(e, dict)]
    new = 0
    for w, groups, area, aisles, threshold in plans:
        for s in find_sales(groups, prices, promos, area, aisles, threshold, ts, state["last"]):
            key = f"{w['id']}|{s.key}"
            if key in state["known"]:
                continue
            state["known"][key] = at
            feed.append(
                {"key": key, "line": s.text, "watch": w.get("name", ""), "at": at, "seen": False}
            )
            new += 1
    remember(state["last"], prices)
    _prune_known(state["known"], now)
    state["feed"] = sorted(feed, key=lambda e: str(e.get("at", "")))[-FEED_KEEP:]
    state["checked"] = at
    with _state_lock:
        # the chains took a while: keep what the owner marked as read meanwhile
        seen = {e.get("key") for e in _load_state()["feed"] if isinstance(e, dict) and e.get("seen")}
        for e in state["feed"]:
            if e.get("key") in seen:
                e["seen"] = True
        _save_state(state)
    return {"watches": len(watches), "new": new}


# ---------------------------------------------------------------------------
# Aisle snapshots: the empty-basket sales view reads these, prepared in the background
# ---------------------------------------------------------------------------

_building: set[str] = set()
_building_lock = threading.Lock()


def _aisle_path(aisle: str) -> str | None:
    """The snapshot file for an aisle; None for anything that is not a known aisle key."""
    if aisle not in CATEGORY_ORDER:
        return None
    return os.path.join(AISLE_DIR, f"{aisle}.pkl")


def build_aisle(aisle: str, now: datetime | None = None) -> int:
    """Price the aisle's best sellers and check their promotions at the biggest
    AISLE_CHAINS chains, then save the snapshot. Returns the number of products saved
    (0 when the catalogue has none for this aisle yet, in which case nothing is written)."""
    now = now or datetime.now(UTC)
    if _aisle_path(aisle) is None:
        raise ValueError(f"unknown aisle {aisle!r}")
    barcodes = best_seller_barcodes([aisle])
    if not barcodes:
        return 0
    prices = D.many_product_prices(barcodes, workers=BACKGROUND_WORKERS)
    if len(prices) < AISLE_MIN_PRICED * len(barcodes):
        # most price lookups failed (for example, no chain token): keep the old snapshot
        log.warning("aisle %s: priced %d of %d, not saving", aisle, len(prices), len(barcodes))
        return 0
    promos = promos_for(prices, workers=1, max_chains=AISLE_CHAINS)
    failed = sum(p.attrs.get("failed", 0) for p in promos.values())
    asked = sum(p.attrs.get("asked", 0) for p in promos.values())
    if failed > 0.1 * asked and load_aisle(aisle) is not None:
        log.warning("aisle %s: %d of %d promotion lookups failed, not saving", aisle, failed, asked)
        return 0
    items = {
        bc: {
            "name": pp.name,
            "typical": float(pp.typical),
            "stores": pp.stores,
            "promos": promos.get(bc, pd.DataFrame()),
        }
        for bc, pp in prices.items()
        if not pp.empty
    }
    if not items:
        return 0
    os.makedirs(AISLE_DIR, exist_ok=True)
    path = _aisle_path(aisle)
    tmp = f"{path}.tmp"
    with open(tmp, "wb") as f:
        pickle.dump({"at": now.isoformat(timespec="minutes"), "aisle": aisle, "items": items}, f)
    os.replace(tmp, path)
    return len(items)


def load_aisle(aisle: str) -> dict | None:
    """The saved snapshot for an aisle, or None when it has not been prepared yet."""
    path = _aisle_path(aisle)
    if path is None:
        return None
    try:
        with open(path, "rb") as f:
            snap = pickle.load(f)
    except (OSError, EOFError, pickle.UnpicklingError, AttributeError, ValueError):
        return None
    return snap if isinstance(snap, dict) and "items" in snap else None


AISLE_RETRY_SEC = 15 * 60
_aisle_failed_at: dict[str, float] = {}


def request_aisle(aisle: str) -> bool:
    """Start preparing one aisle in a background thread, unless it is already being
    prepared. Returns True when a build was started."""
    with _building_lock:
        if aisle in _building:
            return False
        if time.monotonic() - _aisle_failed_at.get(aisle, float("-inf")) < AISLE_RETRY_SEC:
            return False
        _building.add(aisle)

    def run() -> None:
        try:
            if build_aisle(aisle) == 0:
                _aisle_failed_at[aisle] = time.monotonic()
        except Exception:  # the page keeps working; a later request tries again
            _aisle_failed_at[aisle] = time.monotonic()
            log.exception("preparing aisle %s failed", aisle)
        finally:
            with _building_lock:
                _building.discard(aisle)

    threading.Thread(target=run, name=f"aisle-{aisle}", daemon=True).start()
    return True


def refresh_aisles(deadline: float | None = None) -> dict[str, int]:
    """Rebuild every aisle's snapshot. Called by the background job. Past the
    deadline (jobs.py's budget) no new aisle is started, so this thread stops
    competing with the other jobs for a failing upstream; the aisles it did
    not reach keep their old snapshots until the next run."""
    done: dict[str, int] = {}
    for aisle in CATEGORY_ORDER:
        if deadline is not None and time.monotonic() >= deadline:
            log.warning("aisle sales: time budget used up after %d aisles, stopping", len(done))
            break
        try:
            done[aisle] = build_aisle(aisle)
        except Exception:
            log.exception("preparing aisle %s failed", aisle)
            done[aisle] = -1
    return done


def aisle_sales(
    snaps: dict[str, dict],
    towns,
    aisles,
    now: pd.Timestamp,
) -> list[Sale]:
    """Sales on the snapshot products of the chosen aisles, at stores in the towns
    picked (or anywhere). Reads only the snapshots: no network."""
    groups: list[Group] = []
    prices: dict[int, D.ProductPrices] = {}
    promos: dict[int, pd.DataFrame] = {}
    aisle_map: dict[int, str] = {}
    for aisle, snap in snaps.items():
        for bc, it in snap["items"].items():
            if bc in prices:
                continue
            prices[bc] = D.ProductPrices(
                int(bc), it["name"], "", it["stores"], pd.DataFrame(), it["typical"], pd.DataFrame()
            )
            promos[bc] = it["promos"]
            aisle_map[bc] = aisle
            groups.append(Group(it["name"], (int(bc),)))
    return find_sales(
        groups,
        prices,
        promos,
        Area(towns=tuple(towns)),
        frozenset(aisles),
        DEAL_MIN_OFF,
        now,
        last=None,
        aisle_map=aisle_map,
    )


# ---------------------------------------------------------------------------
# Owner access and settings
# ---------------------------------------------------------------------------


def secrets() -> dict:
    try:
        with open(SECRETS_FILE, "rb") as f:
            return tomllib.load(f)
    except (OSError, tomllib.TOMLDecodeError):
        return {}


def owner_key_ok(given) -> bool:
    """True when the URL's owner key matches alerts_owner_key in secrets.toml. With no
    key configured, nobody is the owner."""
    key = str(secrets().get("alerts_owner_key") or "")
    if not key or not given:
        return False
    return hmac.compare_digest(str(given).encode(), key.encode())


__all__ = [
    "Area",
    "Group",
    "Sale",
    "add_watch",
    "area_mask",
    "AISLE_CHAINS",
    "AISLE_MIN_PRICED",
    "aisle_sales",
    "best_seller_barcodes",
    "build_aisle",
    "load_aisle",
    "refresh_aisles",
    "request_aisle",
    "check_watches",
    "checked_stores",
    "delete_watch",
    "find_sales",
    "groups_of",
    "live_sales",
    "load_checked",
    "load_feed",
    "load_watches",
    "owner_key_ok",
    "promos_for",
    "mark_all_seen",
    "remember",
    "secrets",
    "unseen_count",
]
