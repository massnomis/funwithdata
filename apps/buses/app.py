"""
Zion Transport: Israel's transit, live.

Entry point. Configures the page, then hands off to the pages in `modes/`:
    * Live map           – every vehicle right now (default page)
    * Lines              – look up a line: route, stops, timetable, live vehicles
    * Transfer           – two or three lines on one map, live, with where to change
    * Route planner      – A to B: options from the timetable, and a live-adjusted arrival (prototype)
    * Race               – two trips side by side: who arrives first, live-adjusted or scheduled
    * Busy corridors     – the morning stretches with the most scheduled departures, ranked
    * Busiest corridors  – where scheduled service is densest
    * Unusual delays     – vehicles running late, waiting long or off their route

Run with:  streamlit run app.py
Set STRIDE_ADMIN=1 to also list the cache and raw-API developer tools.
"""

from __future__ import annotations

import os

import i18n
import site_polish
import streamlit as st
from modes import (
    api_explorer,
    busiest_stations,
    busy_corridors,
    data_manager,
    live_traffic,
    network_graph,
    race,
    route_explorer,
    route_planner,
    suspicious_activity,
    transfer_planner,
)
from ui_components import (
    brand_bar,
    footer,
    inject_css,
    language_toggle,
    mobile_menu,
    page_fixes,
    start_reference_warmer,
)

st.set_page_config(
    page_title="Zion Transport · Israel's transit, live",
    page_icon="🚌",
    layout="wide",
    initial_sidebar_state="collapsed",
    menu_items={
        "About": "Live positions and schedules for transit across Israel, from the Open Bus "
        "Stride API by Hasadna (The Public Knowledge Workshop).",
    },
)
# What the page says before its JavaScript runs (site_polish shell): what the
# site shows, where the positions come from and how fresh they are, in the
# same words the footer uses after load. No figure or date is hardcoded
# here: the live page dates positions from the feed itself.
SHELL_TEXT = (
    "Israel's transit, live. See the vehicles on the map right now, look up "
    "a line's route, stops and timetable, plan a trip, and see the busiest "
    "corridors and unusual delays.\n\n"
    "Live positions run a minute or two behind. The page shows when "
    "positions were reported, how many vehicles have not been heard from "
    "recently, and updates automatically. Data: Open Bus Stride API by "
    "Hasadna, Ministry of Transport GTFS.\n\n"
    "Bus Map is the main everyday version. This deeper explorer stays "
    "for lines, transfers, corridors and delays. Bus Map is at "
    "bus2.ziondata.link."
)
site_polish.apply(
    site_polish.Preview(
        title="Zion Transport · Israel's transit, live",
        description="Where Israel's transit is right now, routes and stops for every line, "
        "the busiest routes, and unusual delays.",
        url="https://bus.ziondata.link",
        shell=SHELL_TEXT,
    )
)
# Canonical-site banner: bus2 is the main bus site now (see README.md "Canonical sites").
# This site stays live and is not redirected; remove this line if that decision changes.
inject_css()
# Visible EN / עברית switch for the first-screen chrome; English by default.
lang = language_toggle()
st.info(i18n.t("banner", lang))
start_reference_warmer()


def _live_alias() -> None:
    """/live (the old address of the live map) opens the live map."""
    live_traffic.render()


def _delays_alias() -> None:
    """/suspicious (the old address of Unusual delays) opens the same page."""
    suspicious_activity.render()


# Plain-language categories, same family pattern as the other sites: the everyday
# pages are links in the bar, the rest sit under two menus. Titles and URLs unchanged.
SECTIONS = {
    "": ["home", "lines"],
    "Plan a trip": ["planner", "race", "busy-corridors", "transfer"],
    "Explore the network": ["corridors", "stations", "delays"],
    "Data tools": ["data", "api"],  # only listed when STRIDE_ADMIN=1 (below)
}
# Titles follow the language toggle in the desktop bar; url_path (the page's
# address and identity) never changes.
def _title(english: str) -> str:
    return i18n.page_title(english, lang)


pages = [
    st.Page(
        live_traffic.render,
        title=_title("Live map"),
        icon=":material/map:",
        url_path="home",
        default=True,
    ),
    st.Page(route_explorer.render, title=_title("Lines"), icon=":material/route:", url_path="lines"),
    st.Page(
        transfer_planner.render,
        title=_title("Transfer"),
        icon=":material/transfer_within_a_station:",
        url_path="transfer",
    ),
    st.Page(
        route_planner.render,
        title=_title("Route planner"),
        icon=":material/alt_route:",
        url_path="planner",
    ),
    st.Page(race.render, title=_title("Race"), icon=":material/sports_score:", url_path="race"),
    st.Page(
        busy_corridors.render,
        title=_title("Busy corridors"),
        icon=":material/commute:",
        url_path="busy-corridors",
    ),
    st.Page(
        network_graph.render,
        title=_title("Busiest corridors"),
        icon=":material/hub:",
        url_path="corridors",
    ),
    st.Page(
        busiest_stations.render,
        title=_title("Busiest stations"),
        icon=":material/directions_bus:",
        url_path="stations",
    ),
    st.Page(
        suspicious_activity.render,
        title=_title("Unusual delays"),
        icon=":material/schedule:",
        url_path="delays",
    ),
    # The page used to be called "Suspicious activity" at /suspicious: old links keep working.
    st.Page(_delays_alias, title="Unusual delays", url_path="suspicious", visibility="hidden"),
    st.Page(_live_alias, title="Live map", url_path="live", visibility="hidden"),
]
if os.environ.get("STRIDE_ADMIN") == "1":
    pages += [
        st.Page(
            data_manager.render,
            title=_title("Data cache"),
            icon=":material/storage:",
            url_path="data",
        ),
        st.Page(
            api_explorer.render,
            title=_title("API explorer"),
            icon=":material/terminal:",
            url_path="api",
        ),
    ]

st.logo(
    "data:image/svg+xml;utf8,"
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'>"
    "<rect x='3' y='3' width='18' height='15' rx='4' fill='%234ccb7a'/>"
    "<rect x='6' y='6' width='12' height='6' rx='1.5' fill='%23191919'/>"
    "<circle cx='8' cy='20' r='2' fill='%23efefef'/><circle cx='16' cy='20' r='2' fill='%23efefef'/></svg>",
    size="large",
)

# Streamlit reports the default page's url_path as "" (it is served at the
# root), not the "home" it was created with, so map "" back to "home" or the
# live map drops out of its section and the check below fails every session.
def _path(page) -> str:
    return page.url_path or "home"


by_path = {_path(page): page for page in pages}
grouped = {
    title: [by_path[path] for path in paths if path in by_path]
    for title, paths in SECTIONS.items()
}
# Hidden aliases (/live, /suspicious) ride along unlisted so old links keep working.
grouped[""] += [page for page in pages if page.visibility == "hidden"]
grouped = {
    i18n.section_title(title, lang): group for title, group in grouped.items() if group
}
assert sorted(_path(page) for group in grouped.values() for page in group) == sorted(
    _path(page) for page in pages
), "every page belongs to exactly one section"
nav = st.navigation(grouped, position="top")
brand_bar(lang)
page_fixes()
# Every public page, grouped the same way; the hidden aliases are not listed.
mobile_menu(
    {title: [page for page in group if page.visibility != "hidden"]
     for title, group in grouped.items()},
    nav,
    lang,
)
nav.run()
import trust
trust.about_this_data()
footer(lang)
