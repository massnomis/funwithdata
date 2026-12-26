"""Client for over.org.il's open price API: shelf price history and promotions.

A port of the Streamlit app's over_prices.py without its Streamlit caching. Answers are
kept in memory for six hours. Calls go from this server only.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any

import pandas as pd
import requests

BASE = "https://www.over.org.il"
USER_AGENT = "supermarket2-api/0.1 (open price history)"
TTL_SECONDS = 6 * 3600


class OverError(RuntimeError):
    pass


def retry_after_seconds(value: str | None) -> float:
    """Seconds to wait for a 429: a number of seconds or an HTTP date; capped at 10 s."""
    try:
        seconds = float(value) if value else 5.0
    except ValueError:
        try:
            when = parsedate_to_datetime(value)  # type: ignore[arg-type]
            if when.tzinfo is None:
                when = when.replace(tzinfo=UTC)
            seconds = (when - datetime.now(UTC)).total_seconds()
        except (TypeError, ValueError):
            seconds = 5.0
    if seconds != seconds:  # NaN
        seconds = 5.0
    return min(10.0, max(0.0, seconds))


def _get(path: str, params: dict, slow: bool = False) -> dict:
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
        return r.json()
    raise OverError("over.org.il is busy")


_cache: dict[tuple, tuple[float, Any]] = {}


def fetch(path: str, params: tuple, slow: bool = False) -> dict:
    key = (path, params)
    hit = _cache.get(key)
    if hit and time.monotonic() - hit[0] < TTL_SECONDS:
        return hit[1]
    value = _get(path, dict(params), slow=slow)
    _cache[key] = (time.monotonic(), value)
    return value


def search(q: str, limit: int = 20) -> list[dict]:
    if len(q.strip()) < 2:
        return []
    page = fetch("/api/prices/products", (("q", q.strip()), ("limit", limit))) or {}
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
    frame = pd.DataFrame(states)
    if frame.empty:
        return pd.DataFrame(columns=["chain_name", "stores", "min", "median", "max"])
    frame = frame[
        frame.get("last_seen_date", pd.Series("", index=frame.index)).fillna("").eq("")
    ].copy()
    if "item_price" not in frame or "chain_name" not in frame:
        raise OverError("over.org.il price states lost their price or chain field")
    frame["price"] = pd.to_numeric(frame["item_price"], errors="coerce")
    frame = frame[frame["price"] > 0]
    return (
        frame.groupby("chain_name")["price"]
        .agg(stores="size", min="min", median="median", max="max")
        .reset_index()
        .sort_values("median")
    )


def timeline_steps(timeline: list[dict], today: str) -> pd.DataFrame:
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
