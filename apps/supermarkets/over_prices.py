"""Price history, more chains and promotions from over.org.il's open price API.

over.org.il keeps its own copy of the files every food chain must publish under the Food
Act, for 33 chains, with each store's price "states" (a price, the day it was first seen
and the day it stopped). How far back a product's record goes depends on the product and
the chain, so the page reads the start from the data itself. The endpoints used here are open GET endpoints with no key or sign-in:
- /api/prices/products?q=      search by name or barcode, with the chains that sell it
- /api/prices/history?item_code=  price states per store and a per-chain timeline
- /api/prices/promotions?item_code=  promotions the chains published for the item

Calls go from the Streamlit server only, and every answer is cached.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime

import pandas as pd
import requests
import streamlit as st

BASE = "https://www.over.org.il"
USER_AGENT = "funwithdata-supermarkets/1.0 (ziondata.link)"


class OverError(RuntimeError):
    pass


def retry_after_seconds(value: str | None) -> float:
    """Seconds to wait for a 429. Retry-After is either seconds or an HTTP date (RFC 7231);
    anything unreadable waits 5 s. The wait is capped at 10 s."""
    try:
        seconds = float(value) if value else 5.0
    except ValueError:
        try:
            when = parsedate_to_datetime(value)
            if when.tzinfo is None:
                when = when.replace(tzinfo=UTC)
            seconds = (when - datetime.now(UTC)).total_seconds()
        except (TypeError, ValueError):
            seconds = 5.0
    if seconds != seconds:  # NaN
        seconds = 5.0
    return min(10.0, max(0.0, seconds))


def _get(path: str, params: dict, slow: bool = False) -> dict:
    """GET one endpoint. A slow endpoint gets 90 s to start answering (the price history
    takes 30 to 50 s on over.org.il) and is not asked again after a timeout, so a visitor
    waits at most about a minute and a half, not three times that."""
    read = 90 if slow else 30
    for attempt in range(3):
        try:
            r = requests.get(
                BASE + path, params=params, timeout=(10, read), headers={"User-Agent": USER_AGENT}
            )
        except requests.RequestException as exc:
            if attempt == 2 or (slow and isinstance(exc, requests.Timeout)):
                raise OverError(str(exc)) from exc
            time.sleep(1 + attempt)
            continue
        if r.status_code == 429:
            time.sleep(retry_after_seconds(r.headers.get("Retry-After")))
            continue
        if r.status_code >= 500:
            time.sleep(1 + attempt)
            continue
        if r.status_code != 200:
            raise OverError(f"HTTP {r.status_code}")
        try:
            return r.json()
        except ValueError as exc:
            raise OverError("over.org.il sent an unreadable answer") from exc
    raise OverError("over.org.il is busy")


@st.cache_data(ttl=6 * 3600, max_entries=64, show_spinner=False)
def fetch(path: str, params: tuple, slow: bool = False) -> dict:
    return _get(path, dict(params), slow=slow)


def search(q: str, limit: int = 20) -> list[dict]:
    if len(q.strip()) < 2:
        return []
    page = fetch("/api/prices/products", (("q", q.strip()[:60]), ("limit", limit))) or {}
    if not isinstance(page.get("items"), list):
        raise OverError("over.org.il product search answer had no items list")
    return page["items"]


def history(item_code: str) -> dict:
    return (
        fetch("/api/prices/history", (("item_code", item_code), ("limit", 2000)), slow=True) or {}
    )


def promotions(item_code: str) -> pd.DataFrame:
    page = fetch("/api/prices/promotions", (("item_code", item_code), ("limit", 200))) or {}
    frame = pd.DataFrame(page.get("promotions") or [])
    if frame.empty:
        return frame
    if "discounted_price" not in frame:
        raise OverError("over.org.il promotions lost their discounted_price field")
    frame["discounted_price"] = pd.to_numeric(frame["discounted_price"], errors="coerce")
    return frame


def current_by_chain(states: list[dict]) -> pd.DataFrame:
    """Each chain's current shelf price across its stores: cheapest, typical, dearest."""
    frame = pd.DataFrame(states)
    if frame.empty:
        return pd.DataFrame(columns=["chain_name", "stores", "min", "median", "max"])
    if "last_seen_date" in frame:
        frame = frame[frame["last_seen_date"].fillna("").eq("")].copy()
    if "item_price" not in frame or "chain_name" not in frame:
        raise OverError("over.org.il price states lost their price or chain field")
    frame["price"] = pd.to_numeric(frame["item_price"], errors="coerce")
    frame = frame[frame["price"] > 0]
    out = (
        frame.groupby("chain_name")["price"]
        .agg(stores="size", min="min", median="median", max="max")
        .reset_index()
        .sort_values("median")
    )
    return out


def timeline_steps(timeline: list[dict], today: str) -> pd.DataFrame:
    """The per-chain timeline as step lines: each change holds until the next, then today."""
    frame = pd.DataFrame(timeline)
    if frame.empty:
        return pd.DataFrame(columns=["chain", "date", "price", "band"])
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame = frame.dropna(subset=["date"]).sort_values(["chain", "date"])
    rows = []
    for chain, part in frame.groupby("chain"):
        part = part.reset_index(drop=True)
        for i, r in part.iterrows():
            end = part.loc[i + 1, "date"] if i + 1 < len(part) else pd.Timestamp(today)
            for band in ("min_price", "max_price"):
                rows.append({"chain": chain, "date": r["date"], "price": r[band], "band": band})
                rows.append({"chain": chain, "date": end, "price": r[band], "band": band})
    return pd.DataFrame(rows)


def record_start(steps: pd.DataFrame) -> pd.Timestamp | None:
    """The first day in a product's timeline, or None when it has none. The page states
    this instead of a fixed start date, because some products go back further than others."""
    if steps is None or steps.empty or "date" not in steps:
        return None
    first = pd.to_datetime(steps["date"], errors="coerce").min()
    return None if pd.isna(first) else first


def in_town(item_code: str, city: str, top: int = 10) -> dict:
    """Each chain's price for the item in one town, and the cheapest stores there."""
    page = (
        fetch(
            "/api/prices/compare", (("item_code", item_code), ("city", city.strip()), ("top", top))
        )
        or {}
    )
    items = page.get("items") or []
    if not items:
        return {"chains": pd.DataFrame(), "stores": pd.DataFrame(), "store_count": 0}
    item = items[0]
    chains = pd.DataFrame(item.get("chains") or [])
    stores = pd.DataFrame(item.get("cheapest_stores") or [])
    return {"chains": chains, "stores": stores, "store_count": item.get("store_count", 0)}
