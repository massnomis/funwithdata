"""Bargains: store prices far under the typical price that other stores back up.

Mirrors the Streamlit deals page (views/deals.py `_bargains`) without its UI.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..bridge import catalog as C

COLUMNS = [
    "barcode",
    "name",
    "name_en",
    "category",
    "price",
    "typical",
    "off",
    "save",
    "banner",
    "brand",
    "store_name",
    "store_en",
    "city",
    "city_en",
    "address",
    "feed_at",
    "products",
    "agree",
    "area_id",
    "store_id",
    "unit",
    "kind",
    "updated",
]


def bargains(min_off: float = 10.0) -> pd.DataFrame:
    from ..bridge import produce as P

    parts: list[pd.DataFrame] = []
    sd = C.store_deals()
    if not sd.empty:
        sd = sd[sd["confirmed"]].assign(unit="/unit", kind="product")
        sd = sd.rename(columns={"last_changed": "updated"})
        parts.append(sd.reindex(columns=COLUMNS))

    pdeals = P.deals(min_off=min_off)
    if not pdeals.empty:
        pdeals = pdeals.assign(agree=C._agreeing_stores(pdeals))
        pdeals = pdeals[
            (pdeals["agree"] >= C.MIN_AGREE)
            & (pdeals["off"] <= C.CONFIRMED_MAX_OFF)
            & (
                pdeals["updated"]
                >= pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=C.MAX_PRICE_AGE_DAYS)
            )
        ]
    if not pdeals.empty:
        pdeals = pdeals.assign(
            category=pdeals["kind"],
            save=pdeals["typical"] - pdeals["price"],
            unit=np.where(pdeals["basis"] == "kg", "/kg", "/unit"),
            kind="produce",
            name_en=pdeals["item"],
        )
        parts.append(pdeals.reindex(columns=COLUMNS))

    if not parts:
        return pd.DataFrame(columns=COLUMNS)
    df = pd.concat(parts, ignore_index=True)
    df = df[df["off"] >= min_off]
    return df.sort_values("off", ascending=False, ignore_index=True)
