"""Owner only: the saved basket price alerts, and what the hourly check has found.

Visitors who don't have the owner key in the address see a note instead. Nothing here
sends anything; the job in jobs.py does that."""

from __future__ import annotations

import alerts as AL
import nav
import pandas as pd
import streamlit as st
import ui
from categories import category_name


def render() -> None:
    ui.page_intro(
        "Basket alerts",
        "Saved watches on baskets, and what the hourly check has found. Owner only.",
    )
    if not AL.owner_key_ok(st.query_params.get("owner")):
        st.info("This page is for the site owner.", icon=":material/lock:")
        return

    watches = AL.load_watches()
    ui.section("Saved watches")
    if not watches:
        st.info(
            "No alerts yet. Build a basket on the Basket page and use Save as a price alert.",
            icon=":material/notifications:",
        )
    for w in watches:
        items = nav.decode(str(w.get("code") or ""))
        area = AL.Area.from_dict(w.get("area") or {})
        aisles = ", ".join(category_name(a) for a in w.get("aisles") or []) or "every aisle"
        c1, c2 = st.columns([6, 1], vertical_alignment="center")
        c1.markdown(
            f"**{w.get('name', 'Basket alert')}** · {len(items)} items · {area.describe()} · "
            f"{aisles} · chain deals from {float(w.get('threshold') or 10):g}% off"
        )
        if c2.button("Delete", key=f"del_{w['id']}", icon=":material/delete:"):
            AL.delete_watch(w["id"])
            st.rerun()

    state = AL.load_state()
    ui.section("Checks and messages")
    st.caption(
        f"Last check: {state.get('checked') or 'never'} · waiting to send: "
        f"{len(state.get('pending') or [])}"
    )
    log = state.get("log") or []
    if not log:
        st.info("No alert has been checked into the log yet.")
        return
    rows = [
        {
            "at": e.get("at", ""),
            "status": e.get("status", ""),
            "detail": e.get("detail", ""),
            "count": e.get("count", 0),
            "lines": " | ".join(e.get("lines") or []),
        }
        for e in reversed(log[-50:])
    ]
    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True,
        column_config={
            "at": "When (UTC)",
            "status": "Status",
            "detail": "Detail",
            "count": st.column_config.NumberColumn("New", format="%d"),
            "lines": st.column_config.TextColumn("Sales", width="large"),
        },
    )
