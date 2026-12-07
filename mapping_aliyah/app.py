"""Mapping Aliyah: when each place in Israel and the Palestinian territories was founded.

Run with:  streamlit run app.py
The data is built ahead of time by tools/build_data.py.
"""

from __future__ import annotations

import html

import altair as alt
import mapdata
import pandas as pd
import pydeck as pdk
import streamlit as st
from eras import ERAS, UNDATED, era_for

st.set_page_config(page_title="Mapping Aliyah", page_icon=":material/map:", layout="wide")

TEXT_SECONDARY = "#666666"


@st.cache_data(show_spinner="Loading localities…")
def load() -> tuple[dict, pd.DataFrame]:
    collection = mapdata.load()
    return collection, mapdata.frame(collection)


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


collection, df = load()

st.title("Mapping Aliyah")
st.caption(
    "When each town, kibbutz, moshav and village was founded, with who founded it "
    "and how well off it is today, where open data records it."
)

# ------------------------------------------------------------------ filters
last_year = int(df["founded"].max())
c1, c2, c3 = st.columns([3, 2, 2])
with c1:
    years = st.slider(
        "Founded between",
        min_value=mapdata.FIRST_YEAR,
        max_value=last_year,
        value=(mapdata.FIRST_YEAR, last_year),
        help=f"Places founded before {mapdata.FIRST_YEAR} count as {mapdata.FIRST_YEAR}.",
    )
with c2:
    colour_by = st.segmented_control(
        "Colour by",
        ["era", "socio"],
        default="era",
        required=True,
        format_func={"era": "Founding era", "socio": "Socioeconomic cluster"}.get,
    )
with c3:
    include_undated = st.toggle(
        "Show places with no recorded year",
        value=True,
        help="Most Arab and Palestinian towns are centuries old; open data gives no year.",
    )

families_all = list(dict.fromkeys(df["family"]))
regions_all = list(dict.fromkeys(df["region"]))
c4, c5 = st.columns(2)
with c4:
    families = st.multiselect("Kind of place", families_all, default=families_all)
with c5:
    regions = st.multiselect("Area", regions_all, default=regions_all)

keep = mapdata.mask(df, years, include_undated, families, regions)
shown = df[keep]

# ------------------------------------------------------------------ headline numbers
dated = shown["founded"].dropna()
s1, s2, s3, s4 = st.columns(4)
s1.metric("Places shown", f"{len(shown):,}")
s2.metric("With a founding year", f"{len(dated):,}")
s3.metric("Median founding year", f"{int(dated.median())}" if len(dated) else "–")
s4.metric(
    "Founded since 1948",
    f"{int((dated >= 1948).sum()):,}" if len(dated) else "–",
)

# ------------------------------------------------------------------ map
features = mapdata.subset(collection, keep, colour_by)
for f in features["features"]:
    f["properties"].update(mapdata.tooltip_lines(f["properties"]))

layer = pdk.Layer(
    "GeoJsonLayer",
    features,
    pickable=True,
    stroked=True,
    filled=True,
    get_fill_color="properties.fill",
    opacity=0.85,
    get_line_color=[255, 255, 255],
    line_width_min_pixels=0.5,
    auto_highlight=True,
    highlight_color=[242, 166, 0, 200],
)
deck = pdk.Deck(
    layers=[layer],
    initial_view_state=pdk.ViewState(latitude=31.75, longitude=35.05, zoom=7.4),
    map_style="light",
    tooltip={
        "html": "<div style='font-size:14px;font-weight:600'>{name}</div>"
        + "<div style='margin-bottom:4px'>{tt_names}</div>"
        + "".join(f"<div>{{tt_{i}}}</div>" for i in range(1, len(mapdata.TOOLTIP_ROWS) + 1)),
        "style": {
            "backgroundColor": "#191919",
            "color": "#efefef",
            "fontSize": "12px",
            "maxWidth": "340px",
        },
    },
)
st.pydeck_chart(deck, height=760)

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

# ------------------------------------------------------------------ foundings per year
st.subheader("Foundings per year")
per_year = (
    dated[dated >= mapdata.FIRST_YEAR]
    .value_counts()
    .rename_axis("year")
    .reset_index(name="places")
    .astype({"year": int})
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
    st.caption("Bars share the map's era colours. Hover a bar for the count.")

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
