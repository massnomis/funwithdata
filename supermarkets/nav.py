"""Page registry (so pages can link to each other) and the visitor's basket."""
from __future__ import annotations

import streamlit as st

from config import STAPLES

PAGES: dict[str, st.Page] = {}


def page(name: str) -> st.Page:
    return PAGES[name]


# --- basket (per visitor session) -------------------------------------------

def basket() -> list[dict]:
    return st.session_state.setdefault("basket", [])


def basket_add(barcode: int, label: str, qty: int = 1) -> None:
    items = basket()
    for it in items:
        if int(it["barcode"]) == int(barcode):
            it["qty"] = int(it["qty"]) + int(qty)
            return
    items.append({"barcode": int(barcode), "label": label, "qty": int(qty)})


def basket_load_staples() -> None:
    st.session_state["basket"] = [{"barcode": bc, "label": f"{emoji} {label}", "qty": 1}
                                  for bc, label, emoji in STAPLES]


def basket_clear() -> None:
    st.session_state["basket"] = []
