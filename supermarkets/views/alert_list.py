"""Alerts: sales that match saved basket watches, newest first. Owner only."""

from __future__ import annotations

import alerts
import pandas as pd
import streamlit as st
import ui
from categories import category_name
from config import ISRAEL_TZ


def render() -> None:
    ui.page_intro(
        "Alerts",
        "Sales that match your saved basket watches, newest first. Only the site owner sees this page.",
    )
    if not alerts.is_owner():
        st.info("This page is for the site owner.", icon=":material/lock:")
        return

    rows = alerts.feed()
    new = sum(1 for a in rows if not a.get("seen"))
    c1, c2 = st.columns([3, 1], vertical_alignment="bottom")
    c1.markdown(f"**{new}** new of {len(rows)} alert{'s' if len(rows) != 1 else ''}")
    if c2.button(
        "Mark all as seen",
        disabled=new == 0,
        key="al_mark_seen",
        icon=":material/done_all:",
        width="stretch",
    ):
        alerts.mark_all_seen()
        st.rerun()

    watches = alerts.load_watches()
    if watches:
        st.caption("Watches: " + ", ".join(w.name for w in watches))
    if not rows:
        st.info(
            "No alerts yet. Each saved watch is checked once an hour.",
            icon=":material/notifications:",
        )
        return

    df = pd.DataFrame(rows)
    df["found"] = pd.to_datetime(df["found_at"], utc=True).dt.tz_convert(ISRAEL_TZ)
    df = df.sort_values("found", ascending=False, kind="stable", ignore_index=True)
    df["status"] = df["seen"].map({False: "New", True: ""})
    df["aisle_name"] = df["aisle"].map(category_name)
    df["kind_label"] = df["kind"].map(
        {"deal": "Chain deal", "under_typical": "Under typical", "drop": "Price drop"}
    )
    st.dataframe(
        df[
            [
                "status",
                "found",
                "kind_label",
                "name",
                "aisle_name",
                "detail",
                "banner",
                "city",
                "price",
                "pct",
            ]
        ],
        hide_index=True,
        column_config={
            "status": st.column_config.TextColumn("", width="small"),
            "found": st.column_config.DatetimeColumn("Found", format="D MMM, HH:mm"),
            "kind_label": "Alert",
            "name": st.column_config.TextColumn("Item", width="medium"),
            "aisle_name": "Aisle",
            "detail": st.column_config.TextColumn("Detail", width="large"),
            "banner": "Chain",
            "city": "Town",
            "price": st.column_config.NumberColumn("Price", format="₪%.2f"),
            "pct": st.column_config.NumberColumn("Saving", format="%.0f%%"),
        },
    )
