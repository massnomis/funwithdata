"""Page registry (so pages can link to each other) and the visitor's basket.

A basket item is a dict:
    {"id": "p:7290004131074", "label": "Milk 3%", "qty": 1.0,
     "kind": "product" | "produce", "barcodes": [...], "key": "tomato"}
A product item with several barcodes means "any of these" (each store is
charged for the cheapest one it lists). A produce item is priced per kilo
(or per unit) at every store from the produce data.

The basket is mirrored into the page address (?b=...) so it can be shared
or bookmarked.
"""

from __future__ import annotations

import math
import uuid

import streamlit as st
from categories import PRODUCE_BY_KEY

PAGES: dict[str, st.Page] = {}


def page(name: str) -> st.Page:
    return PAGES[name]


# --- basket (per visitor session) -------------------------------------------


QTY_MIN, QTY_MAX = 0.25, 50.0  # the basket's own input limits (kilos or units)


def _qty(value) -> float:
    """A quantity inside the basket's limits. Shared links and CSV files can carry
    nan, inf or huge numbers, which would make the totals nonsense."""
    try:
        qty = float(value or 1)
    except (TypeError, ValueError):
        return 1.0
    if not math.isfinite(qty):
        return 1.0
    return min(QTY_MAX, max(QTY_MIN, qty))


def _norm(it: dict) -> dict:
    """Accept the old {'barcode', 'label', 'qty'} shape too."""
    kind = it.get("kind") or ("produce" if it.get("key") else "product")
    barcodes = [
        int(b) for b in (it.get("barcodes") or ([it["barcode"]] if it.get("barcode") else []))
    ]
    if kind == "produce":
        iid = it.get("id") or f"f:{it['key']}"
    else:
        iid = it.get("id") or ("p:" + ".".join(str(b) for b in barcodes))
    return {
        "id": iid,
        "label": str(it.get("label") or iid),
        "qty": _qty(it.get("qty")),
        "kind": kind,
        "barcodes": barcodes,
        "key": it.get("key"),
    }


def basket() -> list[dict]:
    items = st.session_state.setdefault("basket", [])
    if items and any("kind" not in it for it in items):
        items[:] = [_norm(it) for it in items]
    return items


# Each distinct barcode costs a price lookup and up to 16 promotion lookups, so a
# shared link or an imported file must not be able to ask for thousands.
MAX_LINES = 60
MAX_PER_LINE = 40
MAX_BARCODES = 150


def _bounded(items: list[dict]) -> list[dict]:
    out, seen = [], set()
    for it in items[:MAX_LINES]:
        codes = [b for b in it.get("barcodes") or [] if 0 < b < 10**14][:MAX_PER_LINE]
        if it["kind"] != "produce":
            if not codes or len(seen | set(codes)) > MAX_BARCODES:
                continue
            seen |= set(codes)
        out.append({**it, "barcodes": codes, "label": it["label"][:80]})
    return out


def set_basket(items: list[dict]) -> None:
    st.session_state["basket"] = _bounded([_norm(it) for it in items])


def _merge(item: dict) -> None:
    items = basket()
    for it in items:
        if it["id"] == item["id"]:
            it["qty"] = _qty(float(it["qty"]) + float(item["qty"]))
            return
    items[:] = _bounded([*items, item])


def basket_add(barcode: int, label: str, qty: float = 1) -> None:
    _merge(_norm({"barcodes": [int(barcode)], "label": label, "qty": qty}))


def basket_add_any(barcodes: list[int], label: str, qty: float = 1) -> None:
    """One line that any of these products satisfies."""
    _merge(
        _norm(
            {
                "barcodes": sorted({int(b) for b in barcodes}),
                "label": label,
                "qty": qty,
                "id": "a:" + uuid.uuid4().hex[:8] if len(barcodes) > 1 else None,
            }
        )
    )


def basket_add_produce(key: str, label: str, qty: float) -> None:
    _merge(_norm({"kind": "produce", "key": key, "label": label, "qty": qty}))


def basket_clear() -> None:
    st.session_state["basket"] = []


# --- share link ---------------------------------------------------------------

_SEP_ITEM, _SEP_FIELD = "~", "|"


def _safe(text: str) -> str:
    return str(text).replace(_SEP_ITEM, "-").replace(_SEP_FIELD, "/")[:48]


def encode(items: list[dict]) -> str:
    parts = []
    for it in items:
        qty = f"{float(it['qty']):g}"
        if it["kind"] == "produce":
            parts.append(_SEP_FIELD.join(["f", it["key"], qty]))
        else:
            parts.append(
                _SEP_FIELD.join(
                    ["p", ",".join(str(b) for b in it["barcodes"]), qty, _safe(it["label"])]
                )
            )
    return _SEP_ITEM.join(parts)


def decode(text: str) -> list[dict]:
    out = []
    for part in (text or "").split(_SEP_ITEM):
        f = part.split(_SEP_FIELD)
        if len(f) < 3:
            continue
        try:
            qty = float(f[2])
            label = f[3] if len(f) > 3 else ""
            if f[0] == "f":
                p = PRODUCE_BY_KEY.get(f[1])
                if p is not None:
                    out.append(
                        _norm(
                            {"kind": "produce", "key": f[1], "qty": qty, "label": label or p.label}
                        )
                    )
            elif f[0] == "p":
                bcs = [int(b) for b in f[1].split(",") if b.strip().isdigit()]
                if bcs:
                    out.append(
                        _norm(
                            {
                                "barcodes": bcs,
                                "qty": qty,
                                "label": label or str(bcs[0]),
                                "id": ("a:" + uuid.uuid4().hex[:8]) if len(bcs) > 1 else None,
                            }
                        )
                    )
        except (ValueError, KeyError):
            continue
    return out


def sync_url() -> None:
    """Load a shared basket from ?b= on a visitor's first page view; after that
    keep the address bar in step with the basket."""
    if not st.session_state.get("_basket_url_loaded"):
        st.session_state["_basket_url_loaded"] = True
        shared = st.query_params.get("b")
        if shared:
            items = decode(shared)
            if items:
                set_basket(items)
                return
    enc = encode(basket())
    if enc:
        if st.query_params.get("b") != enc:
            st.query_params["b"] = enc
    elif "b" in st.query_params:
        del st.query_params["b"]


# --- the visitor's town (per session) ----------------------------------------


def home_town() -> str:
    """The town key the visitor last chose, or "" for all of Israel."""
    return st.session_state.get("home_town", "")


def set_home_town(city_key: str) -> None:
    st.session_state["home_town"] = city_key or ""
