"""Day-of-week produce prices per chain, from our own collected history.

Daily produce snapshots record each chain's median price per item
(produce_history.json "chains"). This compares Friday/Saturday with
Monday/Tuesday per chain and item, then takes the median across items.

Honesty rules: rebuilt (carry-forward) days are excluded — Saturday there
is usually Friday's record re-dated. An item counts only with enough
distinct days on each side, a chain only with enough items and distinct
weeks, and only the recent window counts. Below that, or under a 1%
effect, nothing is shown. Per-chain medians only exist from when this
landed, so evidence builds over the coming weeks.
"""

from __future__ import annotations

import json
import os

import pandas as pd
from config import CACHE_DIR

HISTORY_FILE = os.path.join(CACHE_DIR, "produce_history.json")
WEEKEND = (4, 5)  # Friday, Saturday (Monday=0)
EARLY_WEEK = (0, 1)  # Monday, Tuesday
WINDOW_DAYS = 120
MIN_ITEM_DAYS_EACH = 4  # per item, distinct days on each side
MIN_ITEMS = 8
MIN_WEEKS = 4  # distinct weeks with data on both sides
MIN_EFFECT_PCT = 1.0

_cache: dict[str, tuple[float, pd.DataFrame]] = {}


def load_chain_history(path: str = HISTORY_FILE) -> pd.DataFrame:
    """Long frame date/item/chain_id/price, live snapshots only, mtime-cached."""
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        return pd.DataFrame(columns=["date", "item", "chain_id", "price"])
    hit = _cache.get(path)
    if hit and hit[0] == mtime:
        return hit[1]
    try:
        with open(path, encoding="utf-8") as f:
            hist = json.load(f)
    except (OSError, ValueError):
        return pd.DataFrame(columns=["date", "item", "chain_id", "price"])
    rows = []
    for day, snap in hist.items():
        for item, v in snap.items():
            if v.get("rebuilt"):
                continue
            for chain_id, price in (v.get("chains") or {}).items():
                rows.append(
                    {"date": day, "item": item, "chain_id": str(chain_id), "price": price}
                )
    df = pd.DataFrame(rows, columns=["date", "item", "chain_id", "price"])
    if not df.empty:
        df["date"] = pd.to_datetime(df["date"])
        df = df[df["date"] > df["date"].max() - pd.Timedelta(days=WINDOW_DAYS)]
    _cache[path] = (mtime, df)
    return df


def weekend_effect(df: pd.DataFrame) -> pd.DataFrame:
    """Per chain weekend-vs-early-week %, only where evidence is enough."""
    cols = ["chain_id", "weekend_pct", "items", "weeks", "since", "until"]
    if df.empty:
        return pd.DataFrame(columns=cols)
    dow = getattr(df["date"].dt, "day_of_week", None)
    d = df.assign(dow=dow if dow is not None else df["date"].dt.dayofweek)
    wk, ew = d[d["dow"].isin(WEEKEND)], d[d["dow"].isin(EARLY_WEEK)]
    if wk.empty or ew.empty:
        return pd.DataFrame(columns=cols)

    def side(frame, name):
        g = frame.groupby(["chain_id", "item"])
        return pd.DataFrame(
            {name: g["price"].median(), f"{name}_days": g["date"].nunique()}
        )

    both = side(wk, "wk").join(side(ew, "ew"), how="inner").reset_index()
    both = both[
        (both["ew"] > 0)
        & (both["wk_days"] >= MIN_ITEM_DAYS_EACH)
        & (both["ew_days"] >= MIN_ITEM_DAYS_EACH)
    ]
    if both.empty:
        return pd.DataFrame(columns=cols)
    both["pct"] = (both["wk"] / both["ew"] - 1) * 100
    # Distinct ISO weeks per chain with data on both sides.
    def weeks(frame):
        iso = frame["date"].dt.isocalendar()
        return set(zip(iso["year"], iso["week"], strict=False))

    wk_weeks = wk.groupby("chain_id").apply(weeks, include_groups=False)
    ew_weeks = ew.groupby("chain_id").apply(weeks, include_groups=False)
    span = d.groupby("chain_id")["date"].agg(since="min", until="max")
    out = (
        both.groupby("chain_id")["pct"]
        .agg(weekend_pct="median", items="count")
        .join(span)
        .reset_index()
    )
    out["weeks"] = [
        len(wk_weeks.get(c, set()) & ew_weeks.get(c, set())) for c in out["chain_id"]
    ]
    ok = (out["items"] >= MIN_ITEMS) & (out["weeks"] >= MIN_WEEKS)
    return out[ok][cols].sort_values("weekend_pct", ascending=False).reset_index(drop=True)


def note_for_chain(effects: pd.DataFrame, chain_id: object, label: str) -> str | None:
    """Shopper note for the winning store's own chain, or None if thin/small."""
    if effects.empty:
        return None
    mine = effects[effects["chain_id"] == str(chain_id)]
    if mine.empty:
        return None
    row = mine.iloc[0]
    pct = float(row["weekend_pct"])
    if abs(pct) < MIN_EFFECT_PCT:
        return None
    direction = "more" if pct > 0 else "less"
    return (
        f"Day-of-week check, from our own price history: {label} produce has "
        f"cost about {abs(pct):.1f}% {direction} on Friday/Saturday than on "
        f"Monday/Tuesday (median across {int(row['items'])} items, "
        f"{int(row['weeks'])} weeks, {row['since']:%d %b}–{row['until']:%d %b}). "
        "That is produce only, not the whole basket."
    )
