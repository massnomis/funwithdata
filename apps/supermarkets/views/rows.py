"""Tappable everyday-item price rows: the Overview shows them, and pages still collecting
their own data offer them instead of an empty screen."""

from __future__ import annotations

import data as D
import nav
import streamlit as st
import ui
from config import CHAIN_MIN_STORES, STAPLES


def _usual_cheapest(pp: D.ProductPrices) -> tuple[str, float] | None:
    """The chain with the lowest usual (median) price, among chains with enough stores,
    so one corner shop doesn't decide it. The product page ranks chains the same way."""
    summary = D.banner_summary(pp.stores, pp.typical)
    if summary.empty:
        return None
    big = summary[summary["stores"] >= CHAIN_MIN_STORES]
    best = (big if not big.empty else summary).iloc[0]
    return str(best["banner"]), float(best["median"])


def _staple_row(bc: int, label: str, emoji: str, pp: D.ProductPrices | None) -> None:
    best = _usual_cheapest(pp) if pp is not None and not pp.empty else None
    if best:
        sub = f"Typical {ui.ils(pp.typical)}"
        price = f"<span class='tag'>{ui.ils(best[1])}</span><small>{ui.esc(best[0])}</small>"
    else:
        sub, price = "No current prices", ""
    with st.container(key=f"row_{bc}"):
        ui.render_html(
            ui.markup(
                f"<div class='row'><span class='emo'>{ui.esc(emoji)}</span>"
                f"<span class='nm'>{ui.esc(label)}<small>{sub}</small></span>"
                f"<span class='p'>{price}</span><span class='go'>›</span></div>"
            )
        )
        st.page_link(
            nav.page("prices"),
            label=f"Compare prices for {label}",
            query_params={"barcode": str(bc)},
        )


def staple_list(staples: dict) -> None:

    def rows(items) -> None:
        for col, half in zip(
            st.columns(2, gap="large"), (items[: len(items) // 2], items[len(items) // 2 :]), strict=True
        ):
            with col:
                for bc, label, emoji in half:
                    _staple_row(bc, label, emoji, staples.get(bc))

    with st.container(key="staples"):
        rows(STAPLES[:8])
        with st.expander(f"Show all {len(STAPLES)} everyday items"):
            rows(STAPLES[8:])


def meanwhile() -> None:
    """Real prices under a "still collecting" notice. Nothing if they aren't warm yet."""
    try:
        staples = D.staples_prices(block=False)
    except Exception:  # a bonus panel must not break the page
        return
    if not staples:
        return
    ui.section("Meanwhile: everyday prices", "Yellow is the usual price at the cheapest chain.")
    staple_list(staples)
