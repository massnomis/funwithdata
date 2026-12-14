"""Mapping Aliyah: when each place in Israel and the Palestinian territories was founded.

Run with:  streamlit run app.py
The data is built ahead of time by tools/build_data.py.
"""

from __future__ import annotations

import html
from datetime import UTC, datetime

import altair as alt
import mapdata
import pandas as pd
import pydeck as pdk
import site_polish
import streamlit as st
from eras import ERAS, UNDATED, era_for

st.set_page_config(
    page_title="Mapping Aliyah",
    page_icon=":material/map:",
    layout="wide",
    initial_sidebar_state="auto",
)
site_polish.apply(
    site_polish.Preview(
        title="Mapping Aliyah",
        description="When each of 1,708 localities was founded: Jewish, Arab, Druze, Bedouin "
        "and Palestinian towns, kibbutzim and moshavim in Israel, the Golan, the West Bank "
        "and Gaza.",
        url="https://mappingaliya.ziondata.link",
    )
)

TEXT_SECONDARY = "#9c9c9c"

st.markdown(
    """
<style>
/* Streamlit leaves the map's tooltip layer in the page flow, so tooltips land a map-height too high.
   Pinning the layer over the map puts them next to the pointer. */
.deck-widget-container{position:absolute !important;inset:0;width:100%;height:100%;pointer-events:none}
[data-testid='stDeckGlJsonChart'] div{overflow:visible !important}
/* Shown behind the map until it draws (the map is a large layer and can take a few seconds). */
[data-testid="stDeckGlJsonChart"] { background:#111; border-radius:10px; position:relative; min-height:360px; }
[data-testid="stDeckGlJsonChart"]::before {
  content:"Loading the map…"; position:absolute; inset:0; display:flex; align-items:center;
  justify-content:center; color:#9c9c9c; font-size:15px; z-index:0; }
@media (max-width: 640px) {
  [data-testid="stDeckGlJsonChart"] { height: 70vw !important; min-height: 320px; max-height: 520px; }
  .block-container { padding-top:2.5rem; }
  .st-key-stats [data-testid="stHorizontalBlock"] { flex-wrap:wrap; gap:.25rem .5rem; }
  .st-key-stats [data-testid="stColumn"] { min-width:calc(50% - .5rem) !important; flex:1 1 calc(50% - .5rem) !important; }
  .st-key-stats [data-testid="stMetricValue"] { font-size:1.3rem; }
  .st-key-stats [data-testid="stMetricLabel"] p { font-size:.75rem; }
  h1 { font-size:1.8rem !important; }
}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner="Loading localities…")
def load() -> tuple[dict, pd.DataFrame]:
    collection = mapdata.load()
    return collection, mapdata.frame(collection)


@st.cache_data(show_spinner=False)
def map_features(years, colour_by, include_undated, families, regions, query: str) -> dict:
    """The filtered map layer with hover text, cached per filter combination."""
    keep = mapdata.mask(df, years, include_undated, list(families), list(regions))
    if query:
        keep = keep & mapdata.matches_name(df, query)
    features = mapdata.subset(collection, keep, colour_by)
    for f in features["features"]:
        f["properties"].update(mapdata.tooltip_lines(f["properties"]))
    return features


def legend(items: list[tuple[str, str, int | None]]) -> None:
    """Swatches with labels and counts, in a wrapping row."""
    cells = "".join(
        f"<span style='display:inline-flex;align-items:center;gap:6px;margin:0 14px 6px 0'>"
        f"<span style='width:12px;height:12px;border-radius:3px;background:{hex_}'></span>"
        f"<span>{html.escape(label)}</span>"
        + (f"<span style='color:{TEXT_SECONDARY}'>{count:,}</span>" if count is not None else "")
        + "</span>"
        for label, hex_, count in items
    )
    st.markdown(
        f"<div style='font-size:13px;line-height:1.4'>{cells}</div>", unsafe_allow_html=True
    )


DATA_DATE = datetime.fromtimestamp(mapdata.DATA.stat().st_mtime).strftime("%-d %B %Y")
collection, df = load()
try:
    import freshness

    built = datetime.fromtimestamp(mapdata.DATA.stat().st_mtime, UTC)
    file_now = mapdata.year_stats(df)
    freshness.publish(
        built,
        (
            f"localities file; {file_now['undated']} undated, {file_now['bce']} BCE, "
            f"{file_now['gaza']} in Gaza"
        ),
        120 * 24 * 3600,
    )
except OSError:
    pass

st.title("Mapping Aliyah")
st.caption(
    "When each of 1,708 localities was founded: Jewish, Arab, Druze, Bedouin and "
    "Palestinian towns, kibbutzim and moshavim, in Israel, the Golan Heights, the West Bank "
    "and the Gaza Strip, with who founded them and their socioeconomic cluster, where open data records it."
)
st.caption(
    f"Data as of {DATA_DATE} · Sources: Israel Central Bureau of Statistics (localities 2023, "
    "socioeconomic clusters 2019), Wikidata, OpenStreetMap contributors. Details under the map."
)
if "place_q" not in st.session_state:
    st.session_state["place_q"] = st.query_params.get("q", "")
place_q = st.text_input(
    "Find a place",
    key="place_q",
    placeholder="English, Hebrew or Arabic — Haifa, חיפה, تلفيت",
    help="Filters the map, the chart and the table. The address can be shared: it keeps ?q=.",
)
wanted = place_q.strip()
if wanted != st.query_params.get("q", ""):
    if wanted:
        st.query_params["q"] = wanted
    else:
        st.query_params.pop("q", None)

# ------------------------------------------------------------------ filters
last_year = int(df["founded"].max())
st.sidebar.header("Filters")
with st.sidebar:
    years = st.slider(
        "Founded between",
        min_value=mapdata.FIRST_YEAR,
        max_value=last_year,
        value=(mapdata.FIRST_YEAR, last_year),
        help=(
            f"The chart starts at {mapdata.FIRST_YEAR}. Earlier years, including BCE dates from "
            "Wikidata, are counted above the chart and grouped here at {mapdata.FIRST_YEAR}."
        ),
    )
    colour_by = st.segmented_control(
        "Colour by",
        ["era", "socio"],
        default="era",
        required=True,
        format_func={"era": "Founding era", "socio": "Socioeconomic cluster"}.get,
    )
    include_undated = st.toggle(
        "Show places with no recorded year",
        value=True,
        help="Most Arab and Palestinian towns are centuries old; open data gives no year.",
    )

families_all = list(dict.fromkeys(df["family"]))
regions_all = list(dict.fromkeys(df["region"]))
with st.sidebar:
    families = st.multiselect("Kind of place", families_all, default=families_all)
    regions = st.multiselect("Area", regions_all, default=regions_all)

keep = mapdata.mask(df, years, include_undated, families, regions)
if wanted:
    keep = keep & mapdata.matches_name(df, wanted)
shown = df[keep]

# ------------------------------------------------------------------ map
features = map_features(years, colour_by, include_undated, tuple(families), tuple(regions), wanted)

layer = pdk.Layer(
    "GeoJsonLayer",
    features,
    pickable=True,
    stroked=True,
    filled=True,
    get_fill_color="properties.fill",
    opacity=0.85,
    get_line_color=[255, 255, 255, 70],
    line_width_min_pixels=0.5,
    auto_highlight=True,
    highlight_color=[242, 166, 0, 200],
)
deck = pdk.Deck(
    layers=[layer],
    initial_view_state=pdk.ViewState(latitude=31.75, longitude=35.05, zoom=7.4),
    map_style="dark",
    tooltip={
        "html": "<div style='font-size:15px;font-weight:600'>{name}</div>"
        + "<div style='margin-bottom:4px;font-size:14px'>{tt_names}</div>"
        + "".join(f"<div>{{tt_{i}}}</div>" for i in range(1, len(mapdata.TOOLTIP_ROWS) + 1)),
        "style": {
            "backgroundColor": "#191919",
            "color": "#efefef",
            "border": "1px solid #303030",
            "fontSize": "12px",
            "maxWidth": "340px",
        },
    },
)
if shown.empty:
    st.info(
        f"No place matches “{wanted}”. Try a shorter spelling, or the Hebrew or Arabic name."
        if wanted
        else "No places match these filters."
    )
else:
    st.caption(
        "Hover or tap a place for details. The colour key is just above the map. "
        "Filters are in the side panel (the arrow at the top left on a phone)."
        + (
            f" Showing {len(shown):,} {'place' if len(shown) == 1 else 'places'} that match “{wanted}”."
            if wanted
            else ""
        )
    )
    if colour_by == "socio":
        legend(
            [(f"Cluster {i}", hex_, None) for i, hex_ in enumerate(mapdata.SOCIO_RAMP, start=1)]
            + [("No data", mapdata.NO_DATA, None)]
        )
        st.caption(
            "CBS socioeconomic cluster, 1 = least well off, 10 = most. Israeli localities only; "
            "towns and cities take their local authority's cluster."
        )
    else:
        counts = mapdata.era_counts(shown)
        legend([(r.era, r.hex, r.count) for r in counts.itertuples()])
    st.pydeck_chart(deck, height=620)
    file_stats = mapdata.year_stats(df)
    st.caption(
        f"This file has {file_stats['gaza']:,} places in the Gaza Strip. "
        f"{file_stats['undated']:,} places have no recorded year, and "
        f"{file_stats['bce']:,} recorded years are BCE."
    )

# ------------------------------------------------------------------ headline numbers
stats = mapdata.year_stats(shown)
with st.container(key="stats"):
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Places shown", f"{stats['shown']:,}")
    s2.metric(
        "No recorded year",
        f"{stats['undated']:,}",
        help="Counted here so they are not hidden inside the median of the places that do have a year.",
    )
    s3.metric(
        f"Median year from {mapdata.FIRST_YEAR}",
        f"{stats['median_on_chart']}" if stats["median_on_chart"] is not None else "–",
        help="Middle recorded year on the chart below. Undated places and years before 1800 are not in it.",
    )
    s4.metric(
        f"Before {mapdata.FIRST_YEAR}",
        f"{stats['before_chart']:,}",
        help=f"Includes {stats['bce']:,} BCE years from Wikidata. They are off the chart.",
    )

# ------------------------------------------------------------------ foundings per year
st.subheader("Foundings per year")
chart_years = shown["founded"].dropna()
chart_years = chart_years[chart_years >= mapdata.FIRST_YEAR]
per_year = (
    chart_years.value_counts().rename_axis("year").reset_index(name="places").astype({"year": int})
)
if len(per_year):
    per_year["era"] = [era_for(y).label for y in per_year["year"]]
    chart = (
        alt.Chart(per_year)
        .mark_bar(cornerRadiusTopLeft=2, cornerRadiusTopRight=2)
        .encode(
            x=alt.X(
                "year:Q",
                title=None,
                axis=alt.Axis(format="d"),
                scale=alt.Scale(domain=[mapdata.FIRST_YEAR, last_year], nice=False),
            ),
            y=alt.Y("places:Q", title="Places founded"),
            color=alt.Color(
                "era:N",
                scale=alt.Scale(domain=[e.label for e in ERAS], range=[e.hex for e in ERAS]),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("year:Q", format="d", title="Year"),
                alt.Tooltip("places:Q", title="Places founded"),
                alt.Tooltip("era:N", title="Era"),
            ],
        )
        .properties(height=240)
    )
    st.altair_chart(chart, width="stretch")
    st.caption(
        f"The axis runs from {mapdata.FIRST_YEAR} to the latest year in view. "
        f"{stats['undated']:,} places with no year and {stats['before_chart']:,} earlier years "
        f"({stats['bce']:,} of them BCE) are not on it. Bars share the map's era colours."
    )

# ------------------------------------------------------------------ table
st.subheader("All places shown")
table = shown.sort_values("founded", na_position="last")[
    [
        "name",
        "name_he",
        "name_ar",
        "founded_text",
        "era",
        "type",
        "movement",
        "founded_by",
        "population",
        "socio_cluster",
        "region",
    ]
].rename(
    columns={
        "name": "Name",
        "name_he": "Hebrew",
        "name_ar": "Arabic",
        "founded_text": "Founded",
        "era": "Era",
        "type": "Kind",
        "movement": "Settlement movement",
        "founded_by": "Founded by",
        "population": "Population",
        "socio_cluster": "Socioeconomic cluster",
        "region": "Area",
    }
)
st.dataframe(table, width="stretch", hide_index=True, height=420)

with st.expander("Sources and caveats"):
    st.markdown(
        f"""
- **Founding year, kind of place, settlement movement, religion, population:** Israel's
  Central Bureau of Statistics localities file (2023), via data.gov.il. It covers Israel,
  the Golan Heights and Israeli localities in the West Bank. CBS gives a year, not a date.
- **Settlement movement** is the movement CBS lists the locality under today. It is usually,
  not always, the one that founded it.
- **Founded by** and any year marked *Wikidata* come from Wikidata's "founded by" and
  "inception" fields, where an editor has filled them in.
- **Socioeconomic cluster** (the "wealth" measure): CBS clusters for 2019, 1 to 10.
  Places in regional councils have their own; towns and cities take their local authority's.
  There is no equivalent here for Palestinian localities.
- **Main industry** is not shown: no open dataset gives it per locality.
- **Palestinian towns, villages and refugee camps** are from OpenStreetMap. Most have no
  recorded founding year: many are centuries old.
- **Outlines** are OpenStreetMap place areas, municipal boundaries or residential areas
  (© OpenStreetMap contributors, ODbL). Where none matched, the place is a circle sized by
  population; the hover card says which.
- Eras: {", ".join(e.label for e in ERAS)}; grey is {UNDATED.label.lower()}.
"""
    )
st.caption("More open-data projects: [ziondata.link](https://ziondata.link/).")
