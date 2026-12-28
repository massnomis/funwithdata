"""Trust strip, ping-age chip, honesty badges and About-this-data for Zion Transport.

Shared ziondata.link pattern, in plain text (never colour alone):
    Source: X - Data as of: Y - Coverage: Z - Caveat: ...
Everything here is wording only; every number shown comes from the caller.
"""

from __future__ import annotations

SOURCE = "Open Bus Stride API (Hasadna, The Public Knowledge Workshop)"
TIMETABLE_SOURCE = "Ministry of Transport GTFS feed"
DOCS_URL = "https://open-bus-stride-api.hasadna.org.il/docs"
HASADNA_URL = "https://www.hasadna.org.il/"
GTFS_URL = "https://gtfs.mot.gov.il/gtfsfiles/"

# A report younger than this is called Live; anything older says how old it is.
LIVE_WITHIN_S = 120

# Honesty badges: plain words, each meaning exactly one thing on this site.
BADGES = {
    "Live": "a position the vehicle itself reported, with its age shown beside it",
    "Estimated": "worked out from the timetable and the last known positions, not a report",
    "Scheduled": "the planned timetable only, with no live information behind it",
}


def human_age(seconds: float) -> str:
    """Seconds as a short plain duration: '42 s', '3 min', '1 h 5 min'."""
    s = max(0, int(round(seconds)))
    if s < 60:
        return f"{s} s"
    if s < 3600:
        return f"{s // 60} min"
    return f"{s // 3600} h {(s % 3600) // 60} min"


def freshness_chip(age_s: float | None) -> str:
    """Ping-age chip: how old the newest report is, and whether that counts as Live."""
    if age_s is None:
        return "No vehicle report in this view yet"
    if age_s <= LIVE_WITHIN_S:
        return f"Live - newest report {human_age(age_s)} ago"
    return f"Delayed - newest report {human_age(age_s)} ago"


def trust_strip_text(source: str, as_of: str, coverage: str, caveat: str) -> str:
    """The one-line strip: Source, Data as of, Coverage, Caveat."""
    return (
        f"Source: {source} - Data as of: {as_of} - Coverage: {coverage} - Caveat: {caveat}"
    )


def badge_legend() -> str:
    """The badges as plain text, each with its meaning."""
    return " | ".join(f"{name}: {meaning}" for name, meaning in BADGES.items())


# About-this-data: source, vintage, unit, caveats, citation, and what it can't tell you.
ABOUT: tuple[tuple[str, str], ...] = (
    (
        "Source",
        "Vehicle positions come from the Open Bus Stride API by Hasadna (The Public "
        "Knowledge Workshop), which republishes the Ministry of Transport's live feed. "
        "Routes, stops, shapes and English names come from the Ministry's GTFS feed.",
    ),
    (
        "Vintage",
        "A vehicle report arrives about once a minute and can run a minute or two behind. "
        "Every view says how old its newest report is; the page itself checks again every "
        "15 seconds while auto-refresh is on.",
    ),
    (
        "Unit",
        "One row is one vehicle report (point, time, speed where the feed gives it). "
        "Counts are vehicles heard from recently; the timetable is planned trips, not vehicles.",
    ),
    (
        "Caveats",
        "These are the last known positions, not a promise of where a bus is now. "
        "Coverage follows what the feed reports: quiet lines, late nights and Shabbat "
        "can leave an area empty, and an area with no vehicles may mean no service rather "
        "than no data. Estimated times are worked out, not reported.",
    ),
    (
        "Citation",
        f"Open Bus Stride API, Hasadna - {DOCS_URL} ; Ministry of Transport GTFS - {GTFS_URL}",
    ),
    (
        "What this can't tell you",
        "Whether a bus is full, on time by the operator's own standard, or will actually "
        "arrive as estimated. It has no fares, no seat booking and no disruption notices "
        "from the operators; for those, check the operator or the Ministry of Transport.",
    ),
)


def about_this_data() -> None:
    """The About-this-data / How-it-works expander, plus the plain-text badge legend."""
    import streamlit as st

    with st.expander("About this data - How it works"):
        for heading, body in ABOUT:
            st.markdown(f"**{heading}.** {body}")
        st.markdown(f"**Badges.** {badge_legend()}")


def strip(text: str) -> None:
    """Show one trust strip line as a plain caption."""
    import streamlit as st

    st.caption(text)
