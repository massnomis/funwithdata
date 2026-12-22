"""Basket price alerts: which sales matter to a basket, near a visitor's towns.

A watch is a saved basket (its nav code), an area (towns, municipal areas and/or
stores within N km of a town), optional aisles and a minimum saving in percent.
Three rules decide what alerts. Store rules use the same sanity checks as
catalog.store_deals (confirmed by other stores, recent, not typo-deep):

  deal           a chain's item deal saves at least DEAL_MIN_PCT, at a store in the area
  under_typical  a store's price is at least TYPICAL_MIN_PCT under the national typical
  drop           a store's price fell at least DROP_MIN_PCT since the previous check

The Basket page shows the live sales panel (sales()); saved watches are checked
hourly by refresh(), which keeps the last prices and the alert feed in
cache/alerts/state.json. Alerts are shown on the site only; nothing is sent anywhere.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import math
import os
import threading
import time
import uuid
from dataclasses import dataclass

import numpy as np
import pandas as pd

import catalog
import data as D
import nav
from config import CACHE_DIR, norm_city

log = logging.getLogger(__name__)

DEAL_MIN_PCT = 10.0
TYPICAL_MIN_PCT = 15.0
DROP_MIN_PCT = 5.0
CHECK_EVERY_SEC = 3600
FEED_MAX = 500
SEEN_MAX = 20000
EARTH_KM = 6371.0
SALES_PRODUCTS_MAX = 40  # aisle-only panel: the best sellers of the chosen aisles

ALERTS_DIR = os.path.join(CACHE_DIR, "alerts")
_lock = threading.RLock()


def _path(name: str) -> str:
    return os.path.join(ALERTS_DIR, name)


# ---------------------------------------------------------------------------
# Owner access
# ---------------------------------------------------------------------------


def owner_key() -> str:
    """The owner key from .streamlit/secrets.toml (alerts_owner_key); "" if unset."""
    try:
        import streamlit as st

        return str(st.secrets.get("alerts_owner_key", "") or "")
    except Exception:  # no secrets file, or running outside Streamlit
        return ""


def owner_ok(given: str | None, key: str) -> bool:
    """True only when a key is configured and `given` matches it exactly."""
    if not key or not given:
        return False
    return hmac.compare_digest(str(given).encode(), key.encode())


def is_owner() -> bool:
    import streamlit as st

    return owner_ok(str(st.query_params.get("owner", "")), owner_key())


# ---------------------------------------------------------------------------
# Watches and areas
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Area:
    towns: tuple[str, ...] = ()  # town names, as the stores list them
    area_ids: tuple[str, ...] = ()  # municipal areas
    near_town: str = ""
    near_km: float = 0.0

    @property
    def everywhere(self) -> bool:
        return not (self.towns or self.area_ids or (self.near_town and self.near_km > 0))

    def to_dict(self) -> dict:
        return {
            "towns": list(self.towns),
            "area_ids": list(self.area_ids),
            "near_town": self.near_town,
            "near_km": self.near_km,
        }

    @staticmethod
    def from_dict(d: dict) -> Area:
        return Area(
            tuple(d.get("towns") or ()),
            tuple(d.get("area_ids") or ()),
            str(d.get("near_town") or ""),
            float(d.get("near_km") or 0.0),
        )


@dataclass(frozen=True)
class Watch:
    id: str
    name: str
    code: str  # the basket's share code (nav.encode)
    area: Area
    aisles: tuple[str, ...] = ()
    min_pct: float = 0.0

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "code": self.code,
            "area": self.area.to_dict(),
            "aisles": list(self.aisles),
            "min_pct": self.min_pct,
        }

    @staticmethod
    def from_dict(d: dict) -> Watch:
        return Watch(
            str(d["id"]),
            str(d.get("name") or "Watch"),
            str(d.get("code") or ""),
            Area.from_dict(d.get("area") or {}),
            tuple(d.get("aisles") or ()),
            float(d.get("min_pct") or 0.0),
        )


def basket_barcodes(code: str) -> list[int]:
    """Product barcodes in a basket code (produce is not priced per barcode)."""
    out: list[int] = []
    for it in nav.decode(code):
        if it["kind"] == "product":
            out.extend(int(b) for b in it["barcodes"])
    return sorted(set(out))


def load_watches() -> list[Watch]:
    try:
        with open(_path("watches.json"), encoding="utf-8") as f:
            return [Watch.from_dict(d) for d in json.load(f)]
    except (OSError, ValueError, KeyError):
        return []


def add_watch(
    name: str, code: str, area: Area, aisles: tuple[str, ...] = (), min_pct: float = 0.0
) -> Watch:
    if area.everywhere:
        raise ValueError("A watch needs an area: towns, municipal areas or a radius.")
    if not basket_barcodes(code):
        raise ValueError("A watch needs at least one product in the basket.")
    with _lock:
        w = Watch(uuid.uuid4().hex[:12], name.strip()[:60] or "Watch", code, area, aisles, min_pct)
        watches = load_watches() + [w]
        _write_json(_path("watches.json"), [x.to_dict() for x in watches])
    return w


# ---------------------------------------------------------------------------
# Stored state (last prices, alert feed)
# ---------------------------------------------------------------------------


def _write_json(path: str, data) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    os.replace(tmp, path)


def load_state() -> dict:
    try:
        with open(_path("state.json"), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def feed() -> list[dict]:
    return list(load_state().get("feed", []))


def mark_all_seen() -> None:
    with _lock:
        state = load_state()
        for a in state.get("feed", []):
            a["seen"] = True
        _write_json(_path("state.json"), state)


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------


@dataclass
class Snapshot:
    """One barcode's current prices and chain deals."""

    barcode: int
    name: str
    category: str
    typical: float
    stores: pd.DataFrame  # store_id chain_id banner store_name city city_key area_id lat lon price last_changed
    promos: pd.DataFrame  # chain_id banner deal saving_pct item_deal ends


def snapshot(barcode: int, pp: D.ProductPrices, promos: pd.DataFrame, category: str) -> Snapshot:
    stores = pp.stores.copy() if not pp.empty else pd.DataFrame()
    if not stores.empty:
        stores["barcode"] = barcode
    return Snapshot(
        int(barcode),
        pp.name,
        category,
        float(pp.typical),
        stores,
        promos if promos is not None else pd.DataFrame(),
    )


def distance_km(lat, lon, lat0: float, lon0: float):
    """Great-circle distance from (lat0, lon0) in km; NaN coordinates give NaN."""
    la = np.radians(pd.to_numeric(lat, errors="coerce").astype(float))
    lo = np.radians(pd.to_numeric(lon, errors="coerce").astype(float))
    p0, l0 = math.radians(lat0), math.radians(lon0)
    h = np.sin((la - p0) / 2) ** 2 + np.cos(la) * math.cos(p0) * np.sin((lo - l0) / 2) ** 2
    return 2 * EARTH_KM * np.arcsin(np.sqrt(np.clip(h, 0, 1)))


def in_area(stores: pd.DataFrame, area: Area, coords: dict | None = None) -> pd.Series:
    if area.everywhere:
        return pd.Series(True, index=stores.index)
    m = pd.Series(False, index=stores.index)
    keys = {norm_city(t) for t in area.towns}
    if keys:
        m |= stores["city_key"].isin(keys)
    if area.area_ids:
        m |= stores["area_id"].isin(list(area.area_ids))
    if area.near_town and area.near_km > 0:
        c = (coords if coords is not None else D.city_coords()).get(norm_city(area.near_town))
        if c:
            m |= distance_km(stores["lat"], stores["lon"], c[0], c[1]) <= area.near_km
    return m.fillna(False).astype(bool)


def _floor(rule_pct: float, min_pct: float) -> float:
    return max(rule_pct, min_pct)


def _alert(
    watch_id: str,
    kind: str,
    snap: Snapshot,
    row: pd.Series,
    pct: float,
    detail: str,
    now: pd.Timestamp,
) -> dict:
    price = float(row["price"])
    sid = str(row.get("store_id", ""))
    raw = f"{watch_id}|{kind}|{snap.barcode}|{sid}|{price:.2f}"
    return {
        "id": hashlib.sha1(raw.encode()).hexdigest()[:16],
        "watch_id": watch_id,
        "kind": kind,
        "barcode": snap.barcode,
        "name": snap.name,
        "aisle": snap.category,
        "store_id": sid,
        "store": str(row.get("store_name", "") or ""),
        "banner": str(row.get("banner", "") or ""),
        "city": str(row.get("city", "") or ""),
        "price": round(price, 2),
        "typical": round(snap.typical, 2),
        "pct": round(float(pct), 1),
        "detail": detail,
        "found_at": now.isoformat(),
        "seen": False,
    }


def price_key(barcode: int, store_id: str) -> str:
    return f"{int(barcode)}|{store_id}"


def find_alerts(
    snaps: list[Snapshot],
    watch: Watch,
    prev: dict[str, float] | None,
    now: pd.Timestamp,
    coords: dict | None = None,
) -> list[dict]:
    """Alerts for one watch. `prev` holds last check's prices (price_key -> price);
    None means there was no earlier check, so the drop rule stays quiet."""
    out: list[dict] = []
    aisles = set(watch.aisles)
    recent_from = now - pd.Timedelta(days=catalog.MAX_PRICE_AGE_DAYS)
    for snap in snaps:
        if aisles and snap.category not in aisles:
            continue
        if snap.stores.empty:
            continue
        st = snap.stores.copy()
        st["barcode"] = snap.barcode
        st["agree"] = catalog._agreeing_stores(st)
        st["off"] = (1 - st["price"] / snap.typical) * 100
        st["last_changed"] = pd.to_datetime(st["last_changed"], utc=True, errors="coerce")
        st["recent"] = st["last_changed"] >= recent_from
        st["sane"] = (
            (st["agree"] >= catalog.MIN_AGREE)
            & (st["off"] <= catalog.CONFIRMED_MAX_OFF)
            & st["recent"]
        )
        local = st[in_area(st, watch.area, coords)]
        if local.empty:
            continue

        # Chain item deals at a store in the area.
        pr = snap.promos
        if pr is not None and not pr.empty:
            ends = pd.to_datetime(pr["ends"], utc=True, errors="coerce")
            ended = ends.isna() | (ends >= now)
            deals = pr[
                pr["item_deal"].astype(bool)
                & ended
                & (pr["saving_pct"] >= _floor(DEAL_MIN_PCT, watch.min_pct))
                & (pr["saving_pct"] <= catalog.CONFIRMED_MAX_OFF)
            ]
            for _, d in deals.iterrows():
                cs = local[(local["chain_id"] == d["chain_id"]) & local["recent"]]
                if cs.empty:
                    continue
                best = cs.loc[cs["price"].idxmin()]
                n = len(cs)
                detail = f"{d.get('deal') or 'Deal'} · saves {d['saving_pct']:.0f}% at {n} store(s) in your area"
                out.append(_alert(watch.id, "deal", snap, best, d["saving_pct"], detail, now))

        # Store price well under the national typical price.
        if math.isfinite(snap.typical):
            low = local[local["sane"] & (local["off"] >= _floor(TYPICAL_MIN_PCT, watch.min_pct))]
            for _, row in low.iterrows():
                detail = f"₪{row['price']:.2f} vs typical ₪{snap.typical:.2f}"
                out.append(_alert(watch.id, "under_typical", snap, row, row["off"], detail, now))

        # Price dropped since the last check.
        if prev is not None:
            floor = _floor(DROP_MIN_PCT, watch.min_pct)
            for _, row in local[local["sane"]].iterrows():
                old = prev.get(price_key(snap.barcode, str(row["store_id"])))
                if not old or row["price"] >= old:
                    continue
                drop = (1 - row["price"] / old) * 100
                if drop >= floor:
                    detail = f"Down from ₪{old:.2f} to ₪{row['price']:.2f}"
                    out.append(_alert(watch.id, "drop", snap, row, drop, detail, now))
    return out


def sales(
    snaps: list[Snapshot],
    area: Area,
    aisles: tuple[str, ...] = (),
    min_pct: float = 0.0,
    now: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """The live panel: deal and under-typical sales in an area (no drop rule)."""
    watch = Watch("panel", "panel", "", area, tuple(aisles), min_pct)
    rows = find_alerts(snaps, watch, None, now or pd.Timestamp.now(tz="UTC"))
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows).drop_duplicates("id")
    return df.sort_values(["pct"], ascending=False, ignore_index=True)


# ---------------------------------------------------------------------------
# Data gathering (shared by the panel and the hourly job)
# ---------------------------------------------------------------------------


def aisle_map() -> dict[int, str]:
    prods = catalog.products()
    if prods.empty:
        return {}
    return {int(b): str(c) for b, c in zip(prods["barcode"], prods["category"], strict=False)}


def gather(barcodes: list[int]) -> list[Snapshot]:
    """Current prices and chain deals for these barcodes, as Snapshots."""
    if not barcodes:
        return []
    cats = aisle_map()
    pps = D.many_product_prices(list(barcodes))
    out = []
    for bc, pp in pps.items():
        try:
            promos = D.product_promotions(pp)
        except Exception:  # a failed deal lookup should not hide the prices
            log.exception("promotions for %s failed", bc)
            promos = pd.DataFrame()
        out.append(snapshot(bc, pp, promos, cats.get(int(bc), "other")))
    return out


def panel_barcodes(items: list[dict], aisles: tuple[str, ...]) -> list[int]:
    """Barcodes for the sales panel: the basket's products, narrowed to the chosen
    aisles; with no basket, the best sellers of the chosen aisles."""
    cats = aisle_map()
    bcs = sorted({b for it in items if it["kind"] == "product" for b in it["barcodes"]})
    if bcs:
        return [b for b in bcs if not aisles or cats.get(b, "other") in aisles]
    if not aisles:
        return []
    prods = catalog.products()
    if prods.empty:
        return []
    top = prods[prods["category"].isin(aisles)].head(SALES_PRODUCTS_MAX)
    return [int(b) for b in top["barcode"]]


# ---------------------------------------------------------------------------
# Hourly job
# ---------------------------------------------------------------------------


def refresh(now: float | None = None) -> None:
    """Check every watch once an hour; record new alerts; keep last prices."""
    ts = time.time() if now is None else now
    with _lock:
        state = load_state()
        last = state.get("checked_at")
        if last is not None and ts - float(last) < CHECK_EVERY_SEC:
            return
        watches = load_watches()
    if not watches:
        with _lock:
            _write_json(_path("state.json"), {**load_state(), "checked_at": ts})
        return

    codes = sorted({b for w in watches for b in basket_barcodes(w.code)})
    snaps = {s.barcode: s for s in gather(codes)}
    stamp = pd.Timestamp.now(tz="UTC")
    coords = D.city_coords()

    with _lock:
        state = load_state()
        prev = state.get("prices") if "checked_at" in state else None
        seen = set(state.get("seen", []))
        fresh: list[dict] = []
        for w in watches:
            wsnaps = [snaps[b] for b in basket_barcodes(w.code) if b in snaps]
            for a in find_alerts(wsnaps, w, prev, stamp, coords):
                if a["id"] not in seen:
                    seen.add(a["id"])
                    fresh.append(a)

        # Keep last prices only for stores that some watch can see.
        kept: dict[str, float] = {}
        for s in snaps.values():
            if s.stores.empty:
                continue
            seen_here = pd.Series(False, index=s.stores.index)
            for w in watches:
                seen_here |= in_area(s.stores, w.area, coords)
            for _, row in s.stores[seen_here].iterrows():
                kept[price_key(s.barcode, str(row["store_id"]))] = float(row["price"])

        state["checked_at"] = ts
        state["prices"] = kept
        state["feed"] = (fresh + list(state.get("feed", [])))[:FEED_MAX]
        state["seen"] = list(seen)[-SEEN_MAX:]
        _write_json(_path("state.json"), state)
    log.info("alerts: %d watches, %d new", len(watches), len(fresh))


__all__ = [
    "Area",
    "Watch",
    "Snapshot",
    "snapshot",
    "find_alerts",
    "sales",
    "gather",
    "panel_barcodes",
    "refresh",
    "is_owner",
    "owner_ok",
    "owner_key",
    "add_watch",
    "load_watches",
    "feed",
    "mark_all_seen",
    "basket_barcodes",
]
