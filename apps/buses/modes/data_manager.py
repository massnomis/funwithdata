"""
Data Manager (admin only): see and reset the on-disk schedule cache.

Only listed in the navigation when the server runs with STRIDE_ADMIN=1.
"""

from __future__ import annotations

import logging
import os
from datetime import datetime

import pandas as pd
import streamlit as st
from api_client import StrideAPIError
from config import DISK_CACHE_DIR
from ui_components import (
    get_routes,
    get_stops,
    invalidate_reference_caches,
    israel_today,
    page_intro,
)

log = logging.getLogger(__name__)


def render() -> None:
    page_intro("Data cache", "Schedule files kept on disk, one folder per Israel date.")

    c1, c2, c3 = st.columns(3)
    if c1.button("Reload route list", icon=":material/refresh:", width="stretch"):
        invalidate_reference_caches()
        try:
            n = len(get_routes())
            st.toast(f"Route list reloaded: {n:,} variants.", icon="✅")
        except StrideAPIError:
            log.exception("route list reload failed")
            st.error("Couldn't reload the route list. Try again in a minute.")
    if c2.button("Load today's stops", icon=":material/place:", width="stretch"):
        try:
            st.toast(f"{len(get_stops(israel_today())):,} stops cached.", icon="✅")
        except StrideAPIError:
            log.exception("loading today's stops failed")
            st.error("Couldn't load today's stops. Try again in a minute.")
    if c3.button("Clear memory caches", icon=":material/delete:", width="stretch"):
        st.cache_data.clear()
        st.toast("In-memory caches cleared.", icon="🧹")

    rows = []
    if os.path.isdir(DISK_CACHE_DIR):
        for day in sorted(os.listdir(DISK_CACHE_DIR), reverse=True):
            folder = os.path.join(DISK_CACHE_DIR, day)
            if not os.path.isdir(folder):
                continue
            for name in sorted(os.listdir(folder)):
                path = os.path.join(folder, name)
                rows.append(
                    {
                        "day": day,
                        "file": name,
                        "size (MB)": round(os.path.getsize(path) / 1e6, 2),
                        "modified": datetime.fromtimestamp(os.path.getmtime(path)).strftime(
                            "%Y-%m-%d %H:%M"
                        ),
                    }
                )
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
