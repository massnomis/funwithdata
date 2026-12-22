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
check_watches(); quiet hours (22:00-07:00 Israel time) hold alerts for the morning;
nothing is sent unless a delivery backend is configured in notifier.py.
"""

from __future__ import annotations

import hmac
import json
import logging
import math
import os
import tomllib
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import catalog as C
import data as D
import nav
import notifier
import numpy as np
import pandas as pd
from categories import categorize
from config import APP_DIR, CACHE_DIR, ISRAEL_TZ, norm_city

log = logging.getLogger(__name__)

ALERTS_DIR = os.path.join(CACHE_DIR, "alerts")
WATCHES_FILE = os.path.join(ALERTS_DIR, "watches.json")
STATE_FILE = os.path.join(ALERTS_DIR, "state.json")
SECRETS_FILE = os.path.join(APP_DIR, ".streamlit", "secrets.toml")
SITE_URL = "https://supermarkets.ziondata.link"

DEAL_MIN_OFF = 10.0  # default threshold: a chain deal must save at least this much
TYPICAL_MIN_OFF = 15.0  # a store price this far under the national typical
DROP_MIN_PCT = 5.0  # a store price that fell this much since the last check
THRESHOLD_RANGE = (5.0, 50.0)
MAX_WATCHES = 50
MAX_PENDING = 200
QUIET_START, QUIET_END = 22, 7  # hours in Israel time: no sending from 22:00 to 07:00
KEEP_SENT_DAYS = 45
LOG_KEEP = 100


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
            mask |= (_km(centre[0], centre[1], stores["lat"], stores["lon"]) <= area.near_km).fillna(
                False
            )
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


def _places(df: pd.DataFrame) -> str:
    names = sorted({str(c) for c in df["city"] if str(c).strip()})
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
        where = _places(here)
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
            aisle = aisle_of(pp)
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
    out.sort(key=lambda s: s.off, reverse=True)
    seen, unique = set(), []
    for s in out:
        if s.key not in seen:
            seen.add(s.key)
            unique.append(s)
    return unique


def promos_for(prices: dict[int, D.ProductPrices], workers: int = 6) -> dict[int, pd.DataFrame]:
    """Current chain promotions per barcode. A failed lookup counts as no promotions."""

    def one(item: tuple[int, D.ProductPrices]) -> tuple[int, pd.DataFrame]:
        bc, pp = item
        try:
            return bc, D.product_promotions(pp)
        except Exception:  # keep the page or the job alive
            log.exception("promotions for %s failed", bc)
            return bc, pd.DataFrame()

    if not prices:
        return {}
    with ThreadPoolExecutor(max(1, min(workers, len(prices)))) as ex:
        return dict(ex.map(one, list(prices.items())))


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
        "created": datetime.now(timezone.utc).isoformat(timespec="minutes"),
    }
    watches.append(watch)
    _write_json(WATCHES_FILE, watches)
    return watch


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
        "sent": s.get("sent") if isinstance(s.get("sent"), dict) else {},
        "pending": s.get("pending") if isinstance(s.get("pending"), list) else [],
        "log": s.get("log") if isinstance(s.get("log"), list) else [],
        "checked": s.get("checked"),
    }


def _save_state(state: dict) -> None:
    _write_json(STATE_FILE, state)


def load_state() -> dict:
    """For the owner's Alerts page."""
    return _load_state()


def remember(last: dict, prices: dict[int, D.ProductPrices]) -> None:
    """Keep every store's price as the reference for the next check."""
    for bc, pp in prices.items():
        if pp.empty:
            continue
        last[str(bc)] = {
            str(sid): float(p) for sid, p in zip(pp.stores["store_id"], pp.stores["price"])
        }


def quiet_now(now: datetime) -> bool:
    hour = now.astimezone(ZoneInfo(ISRAEL_TZ)).hour
    return hour >= QUIET_START or hour < QUIET_END


def _prune_sent(sent: dict, now: datetime) -> None:
    cutoff = now.timestamp() - KEEP_SENT_DAYS * 86400
    for key in list(sent):
        try:
            when = datetime.fromisoformat(sent[key]).timestamp()
        except (TypeError, ValueError):
            when = 0.0
        if when < cutoff:
            del sent[key]


def digest(pending: list[dict]) -> tuple[str, str]:
    title = f"Basket sales: {len(pending)} new"
    body = "\n".join(f"- {p['line']} [{p['watch']}]" for p in pending[:30])
    return title, body + f"\n\n{SITE_URL}/basket"


# ---------------------------------------------------------------------------
# The hourly check
# ---------------------------------------------------------------------------


def check_watches(
    now: datetime | None = None,
    *,
    price_fetch=None,
    promo_fetch=None,
    send=None,
    cfg: dict | None = None,
) -> dict:
    """One pass over every saved watch. New sales are queued, sent as one digest in
    the day window, and never announced twice. Prices are remembered for the drop rule
    whether or not anything is sent."""
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    watches = load_watches()
    if not watches:
        return {"watches": 0, "new": 0, "status": "no watches"}
    price_fetch = price_fetch or D.many_product_prices
    promo_fetch = promo_fetch or promos_for
    send = send or notifier.send
    cfg = secrets() if cfg is None else cfg
    ts = pd.Timestamp(now)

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

    pending = list(state["pending"])
    queued = {p["key"] for p in pending}
    new = 0
    for w, groups, area, aisles, threshold in plans:
        for s in find_sales(groups, prices, promos, area, aisles, threshold, ts, state["last"]):
            key = f"{w['id']}|{s.key}"
            if key in state["sent"] or key in queued:
                continue
            queued.add(key)
            pending.append(
                {"key": key, "line": s.text, "watch": w.get("name", ""), "at": now.isoformat(timespec="minutes")}
            )
            new += 1
    remember(state["last"], prices)
    pending = pending[-MAX_PENDING:]
    _prune_sent(state["sent"], now)

    status = "nothing new"
    if quiet_now(now):
        status = "quiet hours"
    elif pending:
        title, body = digest(pending)
        result = send(cfg, title, body)
        status = result.status
        state["log"] = (
            state["log"]
            + [
                {
                    "at": now.isoformat(timespec="minutes"),
                    "status": result.status,
                    "detail": result.detail,
                    "count": len(pending),
                    "lines": [p["line"] for p in pending[:10]],
                }
            ]
        )[-LOG_KEEP:]
        if result.status in ("sent", "off"):  # "off": logged, never repeated later
            for p in pending:
                state["sent"][p["key"]] = now.isoformat(timespec="minutes")
            pending = []
    state["pending"] = pending
    state["checked"] = now.isoformat(timespec="minutes")
    _save_state(state)
    return {"watches": len(watches), "new": new, "status": status, "pending": len(pending)}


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
    "check_watches",
    "checked_stores",
    "delete_watch",
    "find_sales",
    "groups_of",
    "live_sales",
    "load_state",
    "load_watches",
    "owner_key_ok",
    "promos_for",
    "quiet_now",
    "remember",
    "secrets",
]
