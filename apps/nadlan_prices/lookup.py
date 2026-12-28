"""Look up one property: an address or a gush/helka, and see its parcel shape, its sales
history, its statistical area, any land tenders that covered it, and what is around it:
shelters, airport noise, zoning plans and police cases (see surroundings.py).

Every call goes from this Streamlit server to over.org.il's public GET endpoints, never from
the visitor's browser, and each answer is cached for a day:
- /api/nadlan/lookup          address -> parcel, statistical area, deal summary
- /api/nadlan/parcel/{g}/{h}  parcel -> town, point, street addresses
- /api/tables/append_shape_ff3176b1/features   the parcel's polygon (Survey of Israel layer)
- /api/deals/parcel/{g}/{h}   every recorded sale on the parcel
- /api/michrazim/parcel/{g}/{h}  Israel Land Authority tenders that included the parcel
- the map layers and police files listed in surroundings.py
"""

from __future__ import annotations

import altair as alt
import pandas as pd
import present as pr
import pydeck as pdk
import requests
import streamlit as st
import surroundings as around
from pipeline.overapi import Client

LAYER = "/api/tables/append_shape_ff3176b1/features"
# Tender columns worth showing. The bidder and winner names stay out on purpose.
TENDER_COLUMNS = {
    "year": "Year",
    "tender_number": "Tender",
    "settlement": "Town",
    "lot_name": "Lot",
    "purpose": "Use",
    "units": "Homes",
    "winning_amount": "Winning bid ₪",
    "amount_per_unit": "Per home ₪",
    "bids": "Bids",
    "status": "Status",
}
SALE_COLUMNS = {
    "date": "Date",
    "amount": "Price ₪",
    "area_sqm": "m²",
    "rooms": "Rooms",
    "price_per_sqm": "₪ per m²",
    "nature": "Type",
    "year_built": "Built",
    "portion": "Share sold",
    "sub_parcel": "Sub-parcel",
}

# The sales chart leaves out prices per m² that can't be right, so one typo (a whole
# building's price over a 1 m² area, say) doesn't flatten every other point. Such a sale
# stays in the table below the chart. No home in Israel has sold for anywhere near
# ₪300,000 per m²; and on one parcel, a sale 10 times above or below the parcel's median is
# almost always a wrong area or price.
PER_SQM_MAX = 300_000
PER_SQM_SPREAD = 10


def chart_points(frame: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """The (date, price_per_sqm) points worth charting, and how many sales were left out
    as implausible. Missing or non-positive prices per m² are not counted as left out."""
    empty = pd.DataFrame(columns=["date", "price_per_sqm"])
    if frame is None or frame.empty or "price_per_sqm" not in frame:
        return empty, 0
    pts = frame[["date", "price_per_sqm"]].copy()
    pts["date"] = pd.to_datetime(pts["date"], errors="coerce")
    pts["price_per_sqm"] = pd.to_numeric(pts["price_per_sqm"], errors="coerce")
    pts = pts.dropna()
    pts = pts[pts["price_per_sqm"] > 0]
    if pts.empty:
        return empty, 0
    median = float(pts["price_per_sqm"].median())
    keep = pts["price_per_sqm"].le(PER_SQM_MAX)
    keep &= pts["price_per_sqm"].between(median / PER_SQM_SPREAD, median * PER_SQM_SPREAD)
    return pts[keep].reset_index(drop=True), int((~keep).sum())


@st.cache_resource
def _client() -> Client:
    return Client(interval=0.3, max_attempts=3)


@st.cache_data(ttl=86400, show_spinner=False)
def fetch(path: str, params: tuple = ()) -> dict | None:
    return _client().get_json(path, dict(params), timeout=30)


def by_address(city: str, street: str, number: str) -> dict | None:
    page = fetch(
        "/api/nadlan/lookup",
        (
            ("city", city.strip()),
            ("street", street.strip()),
            ("number", number.strip()),
            ("fields", "identity,point,stat_area,deals,match"),
            ("limit", 1),
        ),
    )
    rows = (page or {}).get("data") or []
    if not rows:
        return None
    row = rows[0]
    ident = row.get("identity") or {}
    return {
        "gush": str(ident.get("gush", "")),
        "helka": str(ident.get("helka", "")),
        "town": (ident.get("settlement") or {}).get("name"),
        "town_code": str((ident.get("settlement") or {}).get("code", "")),
        "point": ident.get("point") or row.get("point"),
        "stat_area": row.get("stat_area") or {},
        "deal_summary": row.get("deals") or {},
        "match": row.get("match") or {},
        "caveats": (page or {}).get("caveats") or [],
    }


def by_parcel(gush: str, helka: str) -> list[dict]:
    """A gush/helka pair can exist in more than one town, so this can return several."""
    page = fetch(f"/api/nadlan/parcel/{int(gush)}/{int(helka)}", (("suffix", 0),))
    out = []
    for item in (page or {}).get("data") or []:
        ident = item.get("identity") or {}
        out.append(
            {
                "gush": str(int(gush)),
                "helka": str(int(helka)),
                "town": (ident.get("settlement") or {}).get("name"),
                "town_code": str((ident.get("settlement") or {}).get("code", "")),
                "point": ident.get("point"),
                "addresses": sorted(
                    {
                        " ".join(str(a.get(k) or "") for k in ("street", "number")).strip()
                        for a in ident.get("addresses") or []
                    }
                    - {""}
                ),
                "stat_area": {},
                "deal_summary": {},
                "match": {},
                "caveats": [],
            }
        )
    return out


def pick_parcel_feature(collection: dict | None, gush: str, helka: str) -> dict | None:
    """The layer feature for this gush/helka, suffix 0 first."""
    hits = [
        f
        for f in (collection or {}).get("features") or []
        if str(int(float((f.get("properties") or {}).get("GUSH_NUM") or -1))) == str(gush)
        and str(int(float((f.get("properties") or {}).get("PARCEL") or -1))) == str(helka)
    ]
    hits.sort(key=lambda f: str((f.get("properties") or {}).get("GUSH_SUFFI") or "0") != "0")
    return hits[0] if hits else None


def parcel_shape(point: dict | None, gush: str, helka: str) -> dict | None:
    if not point or point.get("lat") is None:
        return None
    lat, lon, d = float(point["lat"]), float(point["lon"]), 0.003
    page = fetch(
        LAYER,
        (
            ("bbox", f"{lon - d:.6f},{lat - d:.6f},{lon + d:.6f},{lat + d:.6f}"),
            ("columns", "GUSH_NUM,GUSH_SUFFI,PARCEL,LEGAL_AREA,LOCALITY_I"),
            ("limit", 2000),
        ),
    )
    return pick_parcel_feature(page, gush, helka)


# A failed or odd answer for one of these hides only that part of the page.
AROUND_ERRORS = (RuntimeError, requests.RequestException, ValueError, KeyError, TypeError)


def _nearby_shelters(found: dict) -> dict | None:
    try:
        return around.shelters(fetch, found.get("point"))
    except AROUND_ERRORS:
        return None


def _show_around(found: dict, near: dict | None) -> None:
    st.markdown("#### Around this address")
    point = found.get("point")
    if not point or point.get("lat") is None:
        st.caption(
            "The register has no map point for this parcel, so nothing around it can be shown."
        )
        return

    if near is None:
        st.caption("Shelters: over.org.il did not answer just now.")
    else:
        items, r = near["items"], around.SHELTER_RADIUS_M
        if items:
            count = f"{len(items)}{'+' if near['capped'] else ''}"
            nearest = ", ".join(f"{s['m']:,.0f} m" for s in items[:3])
            st.markdown(f"**Shelters within {r} m:** {count}. Nearest: {nearest}.")
        else:
            st.markdown(f"**Shelters within {r} m:** none on the map.")
        st.caption(
            "Points from the Survey of Israel shelter layers, straight-line distance. The layers "
            "give no name, address or size, and they may miss shelters inside buildings."
        )

    try:
        bands = around.airport_noise(fetch, point)
        if bands:
            text = "; ".join(
                f"{b['ldn']} dB Ldn from {b['airfield'] or 'an airfield'}" for b in bands
            )
            st.markdown(f"**Airport noise:** inside the {text} contour.")
        else:
            st.markdown("**Airport noise:** outside every airfield noise contour on the map.")
        st.caption(
            "Airfield noise contours only (day-night level, Ldn). over.org.il has no road or rail noise map."
        )
    except AROUND_ERRORS:
        st.caption("Airport noise: over.org.il did not answer just now.")

    try:
        plans = around.zoning(fetch, point)
        if plans.empty:
            st.markdown("**Zoning:** no digital plan on mavat covers this spot.")
        else:
            st.markdown(f"**Zoning plans that cover this spot:** {plans['Plan'].nunique():,}")
            st.dataframe(
                plans,
                hide_index=True,
                width="stretch",
                column_config={"Plan on mavat": st.column_config.LinkColumn(display_text="Open")},
            )
        st.caption(
            "Only plans mavat has drawn digitally, so older plans in force can be missing. "
            "The plan itself on mavat is what counts."
        )
    except AROUND_ERRORS:
        st.caption("Zoning: over.org.il did not answer just now.")

    try:
        cases = around.crime(fetch, found.get("stat_area"), found.get("town_code", ""))
        years = cases["years"]
        if not years:
            st.caption("Police cases: no town code for this parcel.")
            return
        newest = years[0]
        if cases["level"] == "area":
            where = (
                f"statistical area {cases['area']}" if cases["area"] else "this statistical area"
            )
            line = f"**Police cases in {where}, {newest['year']}:** {newest['total']:,}"
            if newest.get("town_total"):
                line += f" (town: {newest['town_total']:,})"
        else:
            where = pr.town(found.get("town")) or "this town"
            line = f"**Police cases in {where}, {newest['year']}:** {newest['total']:,}"
        st.markdown(line)
        st.dataframe(around.crime_frame(cases), hide_index=True, width="stretch")
        note = (
            "Israel Police open case files, counted per case. The police use the CBS 2011 "
            "statistical areas, and many cases are placed only in a town, so an area's count "
            "is a floor."
        )
        if cases["level"] == "town":
            note += (
                " This parcel has no statistical area here, so the counts are for the whole town."
            )
        st.caption(note)
    except AROUND_ERRORS:
        st.caption("Police cases: over.org.il did not answer just now.")


SALES_PAGE = 200  # over.org.il refuses a larger limit (HTTP 422)
SALES_MAX = 2000  # a whole tower block's sales, at most 10 pages


def sales(gush: str, helka: str, town_code: str = "") -> pd.DataFrame:
    rows: list[dict] = []
    while len(rows) < SALES_MAX:
        page = fetch(
            f"/api/deals/parcel/{int(gush)}/{int(helka)}",
            (("limit", SALES_PAGE), ("offset", len(rows))),
        )
        batch = (page or {}).get("data") or []
        rows.extend(batch)
        total = (page or {}).get("total")
        if len(batch) < SALES_PAGE or (total is not None and len(rows) >= int(total)):
            break
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    if town_code and "settlement_code" in frame:
        same = frame[frame["settlement_code"].astype(str).eq(town_code)]
        frame = same if not same.empty else frame
    return frame.sort_values("date", ascending=False).reset_index(drop=True)


def tenders(gush: str, helka: str) -> pd.DataFrame:
    page = fetch(f"/api/michrazim/parcel/{int(gush)}/{int(helka)}")
    frame = pd.DataFrame((page or {}).get("lots") or [])
    cols = [c for c in TENDER_COLUMNS if c in frame]
    return frame[cols].rename(columns=TENDER_COLUMNS) if cols else frame


def _show(found: dict) -> None:
    g, h = found["gush"], found["helka"]
    st.subheader(f"Parcel {g}/{h}" + (f" · {pr.town(found['town'])}" if found.get("town") else ""))
    sa = found.get("stat_area") or {}
    facts = []
    if sa.get("code"):
        facts.append(f"Statistical area {sa['code']} (CBS {sa.get('division', '')})")
    if sa.get("population"):
        facts.append(f"population {sa['population']:,} ({sa.get('population_year', '')})")
    socio = sa.get("socio") or {}
    if socio.get("eshkol"):
        facts.append(
            f"socio-economic cluster {socio['eshkol']} of 10 ({socio.get('index_year', '')})"
        )
    if found.get("addresses"):
        facts.append("addresses on the parcel: " + ", ".join(found["addresses"][:8]))
    if facts:
        st.caption(" · ".join(facts))

    shape = parcel_shape(found.get("point"), g, h)
    near = _nearby_shelters(found)
    if shape:
        props = shape.get("properties") or {}
        layers = [
            pdk.Layer(
                "GeoJsonLayer",
                data={"type": "FeatureCollection", "features": [shape]},
                filled=False,
                stroked=True,
                get_line_color=[8, 64, 129, 255],
                line_width_min_pixels=4,
            )
        ]
        if near and near["items"]:
            layers.append(
                pdk.Layer(
                    "ScatterplotLayer",
                    data=[{"lat": s["lat"], "lon": s["lon"]} for s in near["items"]],
                    get_position="[lon, lat]",
                    get_fill_color=[214, 59, 59, 255],
                    get_radius=6,
                    radius_min_pixels=4,
                )
            )
        point = found["point"]
        st.pydeck_chart(
            pdk.Deck(
                layers=layers,
                initial_view_state=pdk.ViewState(
                    latitude=float(point["lat"]), longitude=float(point["lon"]), zoom=16.5
                ),
                map_style=None,
            ),
            height=360,
        )
        if props.get("LEGAL_AREA"):
            st.caption(
                f"Parcel {g}/{h} is the thick outline (no fill). "
                f"Registered area {float(props['LEGAL_AREA']):,.0f} m². Shape: Survey of Israel parcel layer."
            )
        if near and near["items"]:
            st.caption("Red dots: shelters on the map.")
    else:
        st.caption("No parcel shape found near this point.")

    _show_around(found, near)

    frame = sales(g, h, found.get("town_code", ""))
    st.markdown(f"**Sales on this parcel:** {len(frame):,}")
    if not frame.empty:
        chart, dropped = chart_points(frame)
        if len(chart) >= 2:
            points = (
                alt.Chart(chart)
                .mark_circle(size=60, opacity=1)
                .encode(
                    x=alt.X("date:T", title="Sale date"),
                    y=alt.Y(
                        "price_per_sqm:Q", title="Price per m² (₪)", scale=alt.Scale(zero=False)
                    ),
                    tooltip=[
                        alt.Tooltip("date:T", title="Sale date"),
                        alt.Tooltip("price_per_sqm:Q", title="Price per m² (₪)", format=",.0f"),
                    ],
                )
                .properties(height=220)
            )
            st.altair_chart(points, width="stretch")
            if dropped:
                st.caption(
                    f"{dropped:,} sale{'s' if dropped != 1 else ''} with a price per m² that can't "
                    "be right (most likely a wrong area or price in the record) "
                    f"{'are' if dropped != 1 else 'is'} left off the chart. "
                    f"{'They are' if dropped != 1 else 'It is'} still in the table."
                )
        cols = [c for c in SALE_COLUMNS if c in frame]
        st.dataframe(frame[cols].rename(columns=SALE_COLUMNS), hide_index=True, width="stretch")

    lots = tenders(g, h)
    if not lots.empty:
        st.markdown(f"**Land Authority tenders that included this parcel:** {len(lots):,}")
        if "Town" in lots:
            lots = lots.assign(Town=[pr.town(t) for t in lots["Town"]])
        st.dataframe(lots, hide_index=True, width="stretch")
    for note in found.get("caveats") or []:
        st.caption(note)


def _example() -> None:
    st.session_state.update(lk_city="Tel Aviv - Yafo", lk_street="דיזנגוף", lk_number="50")


def render() -> None:
    st.markdown(
        "Type an address or a gush and helka to see every recorded sale on the parcel and what is "
        "around it: shelters, airport noise, zoning, police cases and land tenders."
    )
    mode = st.radio("Look up by", ["Address", "Gush and helka"], horizontal=True, key="lk_mode", persist_state="session")
    found = None
    try:
        if mode == "Address":
            st.button("Try an example: Dizengoff 50, Tel Aviv", key="lk_example", on_click=_example)
            c1, c2, c3 = st.columns([2, 2, 1])
            city = c1.text_input("Town (English or Hebrew)", key="lk_city", persist_state="session", placeholder="Tel Aviv - Yafo")
            city = pr.hebrew_town(city)
            street = c2.text_input("Street (Hebrew)", key="lk_street", persist_state="session", placeholder="דיזנגוף")
            number = c3.text_input("Number", key="lk_number", persist_state="session", placeholder="50")
            if city and street and number:
                found = by_address(city, street, number)
                if found is None:
                    st.info("No parcel found for that address. Try the town's official spelling.")
        else:
            c1, c2 = st.columns(2)
            gush = c1.text_input("Gush", key="lk_gush", persist_state="session")
            helka = c2.text_input("Helka", key="lk_helka", persist_state="session")
            if gush.strip().isdigit() and helka.strip().isdigit():
                options = by_parcel(gush.strip(), helka.strip())
                if not options:
                    st.info("The register has no parcel with that gush and helka.")
                elif len(options) == 1:
                    found = options[0]
                else:
                    labels = [
                        pr.town(o["town"]) if o.get("town") else o["town_code"] for o in options
                    ]
                    found = options[
                        st.selectbox(
                            "This parcel number exists in more than one town",
                            range(len(options)),
                            format_func=labels.__getitem__,
                            key="lk_town", persist_state="session",
                        )
                    ]
    except (RuntimeError, requests.RequestException):
        st.warning("over.org.il did not answer just now. Try again in a minute.")
        return
    if found:
        try:
            _show(found)
        except (RuntimeError, requests.RequestException):
            st.warning("over.org.il did not answer just now. Try again in a minute.")
    st.caption(
        "Source: Tax Authority deals, the Survey of Israel parcel and shelter layers, CBS "
        "statistical areas, Israel Land Authority tenders, airfield noise contours, the Planning "
        "Administration's land use layer (mavat) and Israel Police case files, all via "
        "over.org.il's open API."
    )
