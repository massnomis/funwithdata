"""Mapping Aliyah: when each place in Israel and the Palestinian territories was founded.

Run with:  streamlit run app.py
The data is built ahead of time by tools/build_data.py.
"""

from __future__ import annotations

import html

import altair as alt
import mapdata
from compact_deck import CompactDeck
import pandas as pd
import place_template
import preview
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
# Title, link preview and first-screen shell live in preview.py; serve.py
# installs them at server start, this re-applies the same preview per session.
site_polish.apply(preview.PREVIEW)

TEXT_SECONDARY = "#9c9c9c"

st.markdown(
    """
<style>
/* Streamlit leaves the map's tooltip layer in the page flow, so tooltips land a map-height too high.
   Pinning the layer over the map puts them next to the pointer. */
.deck-widget-container{position:absolute !important;inset:0;width:100%;height:100%;pointer-events:none}
/* Keyboard focus stays visible on every control. */
:focus-visible{outline:2px solid #f2a600 !important;outline-offset:2px}
[data-testid='stDeckGlJsonChart'] div{overflow:visible !important}
/* Shown behind the map until it draws (the map is a large layer and can take a few seconds). */
[data-testid="stDeckGlJsonChart"] { background:#111; border-radius:10px; position:relative; min-height:360px; }
[data-testid="stDeckGlJsonChart"]::before {
  content:"Loading the map…"; position:absolute; inset:0; display:flex; align-items:center;
  justify-content:center; color:#9c9c9c; font-size:15px; z-index:0; }
/* Phone tap targets: the collapsed Filters toggle, help icons, inputs,
   buttons and expander headers are all at least ~44px tall/wide, and the
   collapsed sidebar toggle is labelled in words, not icon-only. */
[data-testid="stExpandSidebarButton"],
[data-testid="stSidebarCollapsedControl"] {
  min-width:44px; min-height:44px; width:auto !important; padding:0 10px;
  display:inline-flex !important; align-items:center; gap:6px; }
[data-testid="stExpandSidebarButton"]::after,
[data-testid="stSidebarCollapsedControl"]::after {
  content:"Filters"; font-size:14px; font-weight:600; line-height:1; }
[data-testid="stSidebarCollapseButton"] button,
[data-testid="stExpandSidebarButton"] button,
[data-testid="stSidebarCollapsedControl"] button {
  min-width:44px; min-height:44px; }
[data-testid="stTooltipIcon"], [data-testid="stTooltipHoverTarget"] {
  min-width:44px; min-height:44px; display:inline-flex; align-items:center;
  justify-content:center; }
/* The help wrapper was 44px but the button inside it stayed 16px, so the
   actual tap target was the icon. The button now fills its wrapper. */
[data-testid="stTooltipIcon"] button {
  width:44px; height:44px; min-width:44px; min-height:44px;
  display:inline-flex; align-items:center; justify-content:center; }
.stButton button, .stDownloadButton button { min-height:44px; }
[data-testid="stExpander"] summary { min-height:44px; }
[data-baseweb="select"] > div, [data-testid="stTextInput"] input,
[data-testid="stNumberInput"] input { min-height:44px; }
/* Selects: the combobox input was 38px (28px for multiselect) and the
   Open/Clear-all buttons 32x38 / 32x22. All are 44px targets now. The
   tag remove buttons inside a multiselect were 15x7; 28px keeps the
   tags compact while staying tappable. */
[data-testid="stSelectbox"] input, [data-testid="stMultiSelect"] input {
  min-height:44px; }
/* The multiselect filter input is squeezed to ~12px wide after the tags. */
[data-testid="stMultiSelect"] input { min-width:44px; }
[data-testid="stSelectbox"] button[aria-label="Open"],
[data-testid="stMultiSelect"] button[aria-label="Open"],
[data-testid="stMultiSelect"] button[aria-label="Clear all"] {
  min-width:44px; min-height:44px; }
[data-testid="stMultiSelect"] [data-testid="stMultiSelectTagsContainer"] button {
  min-width:28px; min-height:28px; }
/* The year slider's range inputs were 16px tall. */
[data-testid="stSlider"] input[type="range"] { min-height:44px; }
[data-testid="stToggle"] label, [data-testid="stCheckbox"] label {
  min-height:44px; display:flex; align-items:center; }
/* Toggle switches: the real input is visually hidden inside a clipped
   span and measured 13px; size it to the label's 44px target (the clip
   keeps it invisible) and show focus on the label instead. */
[data-testid="stCheckbox"] input[type="checkbox"] { width:44px; height:44px; }
[data-testid="stCheckbox"] label:focus-within {
  outline:2px solid #f2a600; outline-offset:2px; }
/* A closed sidebar is a closed drawer. Streamlit only translates it
   off-canvas, leaving every filter control focusable and enumerable
   at negative x (phone sweeps timed out clicking Open/Clear all in a
   sidebar nobody had opened). Hide it until Filters opens it. */
[data-testid="stSidebar"][data-collapsed="true"] { display:none !important; }
@media (max-width: 640px) {
  [data-testid="stDeckGlJsonChart"] { height: 70vw !important; min-height: 320px; max-height: 520px; }
  /* The frame Streamlit wraps the chart in keeps the chart's created
     height (620px); without this the phone map sits in a 620px frame
     with a ~300px dead gap under the 320px chart. */
  [data-testid="stFullScreenFrame"]:has(> [data-testid="stDeckGlJsonChart"]),
  [data-testid="stElementContainer"]:has(> [data-testid="stFullScreenFrame"]
      > [data-testid="stDeckGlJsonChart"]) {
    height: 70vw !important; min-height: 320px; max-height: 520px;
    flex: 0 0 auto !important; }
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


# cache_resource, not cache_data: cache_data pickle-copies its return
# value on every hit, and this pair is ~11 MB. The app only reads the
# collection and frame (filters copy), so sessions share one copy.
@st.cache_resource(show_spinner="Loading localities…")
def load() -> tuple[dict, pd.DataFrame]:
    collection = mapdata.load()
    return collection, mapdata.frame(collection)


# Shared like load(): the features dict is only serialised, never
# mutated, and copying ~4 MB per rerun was pure overhead. Bounded so
# a long session of filter combinations cannot grow without limit.
@st.cache_resource(show_spinner=False, max_entries=32)
def map_features(years, colour_by, include_undated, families, regions, query: str) -> dict:
    """The filtered map layer with hover text, cached per filter combination."""
    keep = mapdata.mask(df, years, include_undated, list(families), list(regions))
    if query:
        keep = keep & mapdata.matches_name(df, query)
    scale = mapdata.measure_scale(df, colour_by)
    features = mapdata.subset(collection, keep, colour_by, scale)
    originals = [
        f["properties"]
        for f, ok in zip(collection["features"], keep.tolist(), strict=True)
        if ok
    ]
    for f, original in zip(features["features"], originals, strict=True):
        f["properties"].update(mapdata.tooltip_lines(original))
    return features


def legend(items: list[tuple[str, str, int | None]]) -> None:
    """Swatches with labels and counts, in a wrapping row."""
    cells = "".join(
        f"<span role='listitem' style='display:inline-flex;align-items:center;gap:6px;margin:0 14px 6px 0'>"
        f"<span aria-hidden='true' style='width:12px;height:12px;border-radius:3px;background:{hex_}'></span>"
        f"<span>{html.escape(label)}</span>"
        + (f"<span style='color:{TEXT_SECONDARY}'>{count:,}</span>" if count is not None else "")
        + "</span>"
        for label, hex_, count in items
    )
    st.markdown(
        f"<div role='list' aria-label='Map legend' style='font-size:13px;line-height:1.4'>{cells}</div>",
        unsafe_allow_html=True,
    )


def _set_compare_param(keys: list[str]) -> None:
    """Keep the compare shortlist in the shareable address (?cmp=key,key,key)."""
    param = mapdata.shortlist_param(keys)
    if param:
        if st.query_params.get("cmp") != param:
            st.query_params["cmp"] = param
    elif "cmp" in st.query_params:
        st.query_params.pop("cmp", None)


DATA_DATE = mapdata.built_at().strftime("%-d %B %Y")
collection, df = load()
try:
    import freshness

    file_now = mapdata.year_stats(df)
    freshness.publish(
        mapdata.built_at(),
        (
            f"localities file; {file_now['undated']} undated, {file_now['bce']} BCE, "
            f"{file_now['gaza']} in Gaza"
        ),
        120 * 24 * 3600,
    )
except OSError:
    pass

@st.cache_resource(show_spinner=False)
def _place_index() -> dict:
    """Picker/compare index over every place, built once per process.

    Rebuilding it per rerun (iterrows over 1,708 rows, centroid loop
    over every polygon, autocomplete labels) cost ~0.2 s of every
    search; the shown subset is now filtered from this index.
    """
    return mapdata.place_index(
        df, collection, place_template.autocomplete_labels(df)
    )


st.title("Mapping Aliyah")
st.caption(
    f"When each of {len(df):,} localities in Israel, the Golan Heights, the West Bank and the Gaza "
    "Strip was founded, and who lives there now: people, voting, money and work, "
    "housing, health, transport and place. Pick a measure group in "
    f"Filters to recolour the map. Localities file built {DATA_DATE}; every "
    "figure carries its own source vintage — see the data catalogue below."
)
st.caption(mapdata.attribution_line(DATA_DATE))
# The shared Hebrew boundary-provenance line (shared/provenance.py via
# mapdata): the outlines come from the held file, build stamp shown,
# boundary version stated unknown. Escaped; RTL so the date cannot
# reorder inside the Hebrew.
st.markdown(
    "<div style='font-size:.85rem;opacity:.7'>"
    f"<span lang='he' dir='rtl'>"
    f"{html.escape(mapdata.boundaries_provenance()['line_he'])}</span></div>",
    unsafe_allow_html=True,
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
    st.subheader("When it was founded")
    years = st.slider(
        "Founded between",
        min_value=mapdata.FIRST_YEAR,
        max_value=last_year,
        value=(mapdata.FIRST_YEAR, last_year),
        help=(
            f"The chart starts at {mapdata.FIRST_YEAR}. Earlier years, including BCE dates from "
            f"Wikidata, are counted above the chart and grouped here at {mapdata.FIRST_YEAR}."
        ),
    )
    st.subheader("Map colours")
    # ?measure=<key> shareable state, alongside ?q= for the place search.
    _wanted_measure = st.query_params.get("measure", "")
    if "colour_group" not in st.session_state:
        st.session_state["colour_group"] = next(
            (g for g, keys in mapdata.MEASURE_GROUPS.items() if _wanted_measure in keys),
            "Founding",
        )
    colour_group = st.selectbox(
        "Measure group",
        list(mapdata.MEASURE_GROUPS),
        key="colour_group",
        help="People, voting, money, housing, place… then pick the measure. "
        "Grey on the map always means no published figure for that place.",
    )
    _group_keys = [
        k for k in mapdata.MEASURE_GROUPS[colour_group] if k in mapdata.MEASURES
    ]
    if st.session_state.get("colour_by") not in _group_keys:
        st.session_state["colour_by"] = (
            _wanted_measure if _wanted_measure in _group_keys else _group_keys[0]
        )
    colour_by = st.selectbox(
        "Colour by",
        _group_keys,
        key="colour_by",
        format_func=lambda key: mapdata.MEASURES[key][0],
        help="Founding era, or a town measure. Every label carries its source "
        "vintage; grey means that figure is not published for the place.",
    )
    if colour_by != "era":
        st.query_params["measure"] = colour_by
    elif "measure" in st.query_params:
        st.query_params.pop("measure", None)
    st.subheader("Map layers")
    _extra = mapdata.load_extra()
    _layer_labels = {
        "rail_stations": "Rail stations",
        "lightrail_stations": "Light-rail stations (existing + planned, MOT)",
        "air_quality_stations": "Air-quality stations (list only)",
        "airports": "Airports",
        "ports": "Ports",
        "hospitals": "Hospitals (mapped in OpenStreetMap)",
        "universities": "Universities & colleges (mapped in OpenStreetMap)",
        "parks": "Parks, reserves & beaches (OpenStreetMap)",
        "military_named": "Named military areas (public map data)",
    }
    shown_layers = []
    for _layer, _label in _layer_labels.items():
        _rows = (_extra.get("points") or {}).get(_layer) or []
        if _rows and st.toggle(f"{_label} ({len(_rows):,})", value=False, key=f"layer_{_layer}"):
            shown_layers.append(_layer)
    if "military_named" in shown_layers:
        st.caption(
            "Coarse, publicly named areas from OpenStreetMap only — no units, "
            "strength or operational detail. © OpenStreetMap contributors, ODbL."
        )
    include_undated = st.toggle(
        "Show places with no recorded year",
        value=True,
        help="Most Arab and Palestinian towns are centuries old; open data gives no year.",
    )

families_all = list(dict.fromkeys(df["family"]))
regions_all = list(dict.fromkeys(df["region"]))
with st.sidebar:
    st.subheader("Kind & area")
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
    opacity=1.0,
    get_line_color=[255, 255, 255, 255],
    line_width_min_pixels=0.5,
    auto_highlight=True,
    highlight_color=[242, 166, 0, 255],
)
_point_colours = {
    "rail_stations": [120, 200, 255],
    "lightrail_stations": [255, 160, 90],
    "air_quality_stations": [160, 255, 220],
    "airports": [255, 210, 120],
    "ports": [120, 255, 210],
    "hospitals": [255, 140, 140],
    "universities": [255, 180, 255],
    "parks": [140, 230, 140],
    "military_named": [200, 170, 255],
}
_point_layers = []
for _layer_name in shown_layers:
    _rows = []
    for r in (_extra.get("points") or {}).get(_layer_name, []):
        if not (isinstance(r.get("lat"), (int, float)) and isinstance(r.get("lon"), (int, float))):
            continue
        row = {"name": r.get("name") or _layer_name, "lat": r["lat"], "lon": r["lon"]}
        row["tt_names"] = r.get("name_he") or ""
        row["tt_name_he"] = r.get("name_he") or ""
        row["tt_name_ar"] = ""
        row["tt_1"] = r.get("detail") or _layer_labels.get(_layer_name, "")
        for i in range(2, len(mapdata.TOOLTIP_ROWS) + 1):
            row[f"tt_{i}"] = ""
        _rows.append(row)
    if _rows:
        _point_layers.append(
            pdk.Layer(
                "ScatterplotLayer",
                _rows,
                get_position="[lon, lat]",
                get_fill_color=_point_colours.get(_layer_name, [255, 255, 255]),
                get_radius=900,
                radius_min_pixels=3,
                radius_max_pixels=9,
                pickable=True,
                opacity=1.0,
            )
        )
# CompactDeck: same spec, no pretty-print whitespace (~14 MB -> ~4 MB
# sent to the browser on every rerun; see compact_deck.py).
deck = CompactDeck(
    layers=[layer, *_point_layers],
    initial_view_state=pdk.ViewState(latitude=31.75, longitude=35.05, zoom=7.4),
    map_style="dark",
    tooltip={
        "html": "<div style='font-size:15px;font-weight:600'>{name}</div>"
        + "<div style='margin-bottom:4px;font-size:14px'>"
        + "<span lang='he' dir='rtl' style='margin-inline-end:6px'>{tt_name_he}</span>"
        + "<span lang='ar' dir='rtl'>{tt_name_ar}</span></div>"
        + "".join(f"<div>{{tt_{i}}}</div>" for i in range(1, len(mapdata.TOOLTIP_ROWS) + 1)),
        "style": {
            "backgroundColor": "#191919",
            "color": "#efefef",
            "border": "1px solid #303030",
            "fontSize": "12px",
            "maxWidth": "340px",
            "maxHeight": "70vh",
            "overflowY": "auto",
        },
    },
)
# One search match: its key facts directly below the search box, before
# the map, so a phone visitor need not scroll past the map to the
# place-details card for the basics. Same tooltip lines the hover card
# uses, so year/founder/population/cluster carry their source vintages;
# a missing figure says so, never zero and never guessed.
if wanted and len(shown) == 1:
    _row = shown.iloc[0]
    _lines = mapdata.tooltip_lines(_row.to_dict())
    _facts = [
        _lines["tt_3"],
        _lines["tt_5"],
        _lines["tt_6"] or "Founded by: not recorded",
        _lines["tt_7"] or "Population: not published",
        _lines["tt_9"] or "Socioeconomic cluster: not published",
    ]
    st.markdown(
        f"**{html.escape(str(_row['name']))}** \u2014 "
        + " \u00b7 ".join(html.escape(fact) for fact in _facts if fact)
    )
if shown.empty:
    st.info(
        f"Showing 0 of {len(df):,} places. "
        + (
            f"No place matches “{wanted}”. Try a shorter spelling, or the Hebrew or Arabic name."
            if wanted
            else "No places match these filters. Widen the founding years, or clear a kind/area filter."
        )
    )
else:
    # Always say how much of the whole map is on screen, so narrowing the
    # year slider / kind / area filters never silently hides places.
    _match = f" matching “{wanted}”" if wanted else ""
    st.caption(
        f"Showing {len(shown):,} of {len(df):,} places{_match} "
        "with the current search and filters."
    )
    if colour_by in ("socio", "socio2023"):
        _socio_col = mapdata.MEASURES[colour_by][1]
        socio_counts = shown[_socio_col].value_counts()
        legend(
            [
                (f"Cluster {i}", hex_, int(socio_counts.get(i, 0)))
                for i, hex_ in enumerate(mapdata.SOCIO_RAMP, start=1)
            ]
            + [("No data", mapdata.NO_DATA, int(shown[_socio_col].isna().sum()))]
        )
        st.caption(
            "1 = least well off (red), 10 = most well off (green); solid colours. "
            "Grey means no CBS cluster for the place."
        )
    elif colour_by != "era":
        label, col, kind = mapdata.MEASURES[colour_by]
        # Same full-dataset scale the colours use, so filtering never
        # relabels a colour.
        scale = mapdata.measure_scale(df, colour_by)
        no_data = int(shown[col].isna().sum()) if col in shown.columns else len(shown)
        if scale:
            direction = mapdata.measure_direction(colour_by)
            if direction == "higher_green":
                low_hex, high_hex = mapdata.CANONICAL_RAMP[-1], mapdata.CANONICAL_RAMP[0]
                direction_text = "Green = higher figure, red = lower"
            elif direction == "lower_green":
                low_hex, high_hex = mapdata.CANONICAL_RAMP[0], mapdata.CANONICAL_RAMP[-1]
                direction_text = "Green = lower figure, red = higher"
            else:
                low_hex, high_hex = mapdata.NEUTRAL_RAMP[0], mapdata.NEUTRAL_RAMP[-1]
                direction_text = (
                    "Blue, low to high: this measure has no better/worse direction, "
                    "so it is not coloured green/red"
                )
            legend(
                [
                    (f"Low · {mapdata.format_measure(scale[0], kind)}", low_hex, None),
                    (f"High · {mapdata.format_measure(scale[1], kind)}", high_hex, None),
                    ("No data", mapdata.NO_DATA, no_data),
                ]
            )
            st.caption(
                f"{label}. {direction_text}; solid colours, no half-shading. Colours run "
                "from the 5th to the 95th percentile of all places on the map, so one huge "
                "city does not wash out every village. Grey means this figure is "
                "not published for the place."
            )
        else:
            legend([("No data", mapdata.NO_DATA, no_data)])
            st.caption(f"{label}. This figure is not published for the places shown.")
    else:
        counts = mapdata.era_counts(shown)
        legend([(r.era, r.hex, r.count) for r in counts.itertuples()])
    st.caption(
        "Map of the places shown, coloured as the legend above says. Every place on it "
        "is also in the table below, and the Place details picker under the map gives "
        "the same card as hovering — no pointer needed."
    )
    st.pydeck_chart(deck, height=620)
    # Say how much of the map is a real outline and how much is a stand-in
    # circle, so a filled shape is never read as a surveyed boundary.
    circles = int(shown["outline"].fillna("").str.startswith("Approximate").sum())
    if circles:
        st.caption(
            f"{len(shown) - circles:,} places use a real OpenStreetMap outline; "
            f"{circles:,} are approximate circles sized by population where no outline "
            "matched; each circle is an approximate location, not a boundary."
        )
    # Keyboard/screen-reader route to the same card the map shows on hover.
    # Keyed by the unique locality key, not the name: 13 places share a name
    # (three Rafats), and a name-keyed dict silently dropped all but one.
    # From the once-built index (see _place_index): same order, same
    # labels, same coordinate disambiguation for shown duplicates.
    _shown_keys, by_key, labels = mapdata.place_labels(_place_index(), shown)
    chosen = st.selectbox(
        "Place details — type in English, עברית or العربية (same information as hovering the map)",
        [""] + _shown_keys,
        format_func=lambda key: labels.get(key, "Choose a place…"),
        key="place_details",
    )
    if not chosen and wanted and len(shown) == 1:
        chosen = str(shown.iloc[0]["key"])  # one match: show its card at once
    if chosen:
        row = by_key[chosen]
        lines = mapdata.tooltip_lines(row.to_dict())
        _name_spans = " · ".join(
            f'<span lang="{lang}" dir="rtl">{html.escape(str(row[col]))}</span>'
            for col, lang in (("name_he", "he"), ("name_ar", "ar"))
            if not mapdata._blank(row.get(col))
        )
        st.markdown(
            f"**{html.escape(str(row['name']))}**"
            + (f" — {_name_spans}" if _name_spans else ""),
            unsafe_allow_html=True,
        )
        detail = [
            f"- {lines[f'tt_{i}']}"
            for i in range(1, len(mapdata.TOOLTIP_ROWS) + 1)
            if lines[f"tt_{i}"]
        ]
        st.markdown("\n".join(detail) if detail else "No further details recorded.")
        # ---- fixed place template: value, year, source, Israel benchmark, peers
        _profile = place_template.place_profile(df, row.to_dict(), mapdata.national_census())
        st.markdown("### Place profile — value, year, source, Israel and similar places")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Measure": p["label_en"],
                        "מדד": p["label_he"],
                        str(row["name"]): p["value"],
                        "Israel": p["israel"],
                        "District median": p["district_median"],
                        "Similar-size median": p["similar_size_median"],
                        "Year": p["year"],
                        "Source": p["source"],
                    }
                    for p in _profile
                ]
            ),
            width="stretch",
            hide_index=True,
        )
        for p in _profile:
            if p["suppression"]:
                st.caption(f"{p['label_en']}: {p['suppression']}.")
        st.caption(
            "District median: places in the same CBS district with a published figure; "
            "Similar-size median: the 15 nearest places by population. Both are plain "
            "medians, withheld when fewer than 5 peers publish the figure (—). "
            "The Israel column is the Census 2022 national row; a dash there means no "
            "national figure is published for that measure (elevation, arnona, growth)."
        )
        with st.expander("How it is counted"):
            for p in _profile:
                st.markdown(
                    f"**{p['label_en']}** ({p['source']}, {p['year']}, {p['unit']}) — "
                    + place_template.how_counted(p["key"])
                )
        st.caption(
            "Next steps — absorption and aliyah information "
            "(the Ministry link is the official government source):"
        )
        st.markdown(
            "<ul>"
            + "".join(
                f'<li><a href="{html.escape(s["url"], quote=True)}">'
                f"{html.escape(s['en'])}</a> · "
                f'<span lang="he" dir="rtl">{html.escape(s["he"])}</span></li>'
                for s in place_template.next_steps()
            )
            + "</ul>",
            unsafe_allow_html=True,
        )
        st.caption(place_template.trust_strip(len(df), DATA_DATE))
        _tray = st.session_state.get("compare_places", [])
        if chosen in _tray:
            st.caption(
                f"In the compare tray: {len(_tray)} of {mapdata.COMPARE_MAX} places."
            )
        elif len(_tray) >= mapdata.COMPARE_MAX:
            st.caption(
                f"Compare tray is full ({mapdata.COMPARE_MAX} of {mapdata.COMPARE_MAX}). "
                "Remove a place in the tray below to add this one."
            )
        elif st.button("Add this place to the compare tray", key=f"cmp_add_{chosen}"):
            st.session_state["compare_places"] = mapdata.shortlist_keys(
                ",".join([*_tray, chosen]), by_key
            )
            _set_compare_param(st.session_state["compare_places"])
            st.rerun()
        national = mapdata.national_census()
        card = mapdata.town_card_rows(row.to_dict(), national)
        if card:
            st.markdown("### Who lives here — CBS Census 2022, beside Israel as a whole")
            st.dataframe(
                pd.DataFrame(card, columns=["Measure", str(row["name"]), "Israel"]),
                width="stretch",
                hide_index=True,
            )
            st.caption(
                "Census estimates for 2 April 2022. Small places are rounded by CBS; "
                "a missing row means CBS does not publish that figure for this place."
            )
        _national_extra = dict(_extra.get("national") or {})
        for _group, _rows in mapdata.grouped_card_rows(
            row.to_dict(), _national_extra
        ).items():
            st.markdown(f"#### {_group}")
            st.dataframe(
                pd.DataFrame(_rows, columns=["Measure", str(row["name"]), "Israel"]),
                width="stretch",
                hide_index=True,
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
        .properties(
            height=240,
            description=(
                "Bar chart of places founded per year for the places shown, "
                "coloured by era. The same figures are in the table under "
                "'Foundings per year as a table' below."
            ),
        )
    )
    st.altair_chart(chart, width="stretch")
    peak = per_year.loc[per_year["places"].idxmax()]
    st.caption(
        f"The busiest founding year shown is {int(peak['year'])}, with "
        f"{int(peak['places']):,} places. Not shown: {stats['undated']:,} places with no "
        f"recorded year and {stats['before_chart']:,} founded before {mapdata.FIRST_YEAR}."
    )
    with st.expander("Foundings per year as a table"):
        st.dataframe(
            per_year.rename(
                columns={"year": "Year", "places": "Places founded", "era": "Era"}
            ),
            width="stretch",
            hide_index=True,
            height=300,
        )

# ------------------------------------------------------------------ table
st.subheader("All places shown")
table = shown.sort_values("founded", na_position="last")[
    [
        "name",
        "era",
        "founded_text",
        "name_he",
        "name_ar",
        "type",
        "movement",
        "founded_by",
        "population",
        "socio_cluster",
        "district",
        "elevation_m",
        "age_median",
        "household_size_avg",
        "academic_degree_pcnt",
        "employee_median_annual_wage",
        "own_home_pcnt",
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
        "founded_by": "Founded by (Wikidata)",
        "population": "Population",
        "socio_cluster": "Socioeconomic cluster (2019)",
        "district": "District",
        "elevation_m": "Elevation (m)",
        "age_median": "Median age (2022)",
        "household_size_avg": "Household size (2022)",
        "academic_degree_pcnt": "Academic degree % (2022)",
        "employee_median_annual_wage": "Median wage ₪/yr (2022)",
        "own_home_pcnt": "Own home % (2022)",
        "region": "Area",
    }
)
for _col in ("Elevation (m)", "Median age (2022)"):
    table[_col] = pd.to_numeric(table[_col], errors="coerce").round(0)
for _col in ("Household size (2022)", "Academic degree % (2022)", "Own home % (2022)"):
    table[_col] = pd.to_numeric(table[_col], errors="coerce").round(1)
table["Median wage ₪/yr (2022)"] = pd.to_numeric(
    table["Median wage ₪/yr (2022)"], errors="coerce"
).round(0)
# Era sits second with fixed narrow widths for the first columns, so at
# phone width (390px) Name, Era and Founded are fully visible with no
# column clipped; the remaining columns scroll sideways inside the table.
st.caption("Scroll the table sideways for more columns.")
st.dataframe(
    table,
    width="stretch",
    hide_index=True,
    height=420,
    column_config={
        "Name": st.column_config.TextColumn(width=96),
        "Era": st.column_config.TextColumn(width=168),
        "Founded": st.column_config.TextColumn(width=72),
        "Hebrew": st.column_config.TextColumn(width=110),
        "Arabic": st.column_config.TextColumn(width=110),
    },
)

# ------------------------------------------------------------------ compare
st.subheader("Compare places — shortlist")
# Same once-built index the place picker uses; the tray needs every
# place, not only the shown ones, in the same name order.
_all_by_key = _place_index()["by_key"]
if "compare_places" not in st.session_state:
    st.session_state["compare_places"] = mapdata.shortlist_keys(
        st.query_params.get("cmp"), _all_by_key
    )
_compare_keys = st.multiselect(
    "Compare tray — pick up to three places (the shortlist travels in this address: ?cmp=)",
    list(_all_by_key),
    max_selections=mapdata.COMPARE_MAX,
    format_func=lambda k: f"{_all_by_key[k]['name']} ({_all_by_key[k]['region']})",
    key="compare_places",
)
_set_compare_param(_compare_keys)
st.caption(
    f"Compare tray: {len(_compare_keys)} of {mapdata.COMPARE_MAX} places. A local shortlist: "
    "no account; the shortlist is in the page address, so anyone with the link sees the same places."
)
_print_view = st.toggle("Print view — hides controls for printing or saving as PDF", key="print_view")
_compare_rows: list[list[str]] = []
_compare_head: list[str] = []
if len(_compare_keys) >= 2:
    _compare_rows = mapdata.compare_table(_all_by_key, _compare_keys)
    _compare_head = [
        f"{_all_by_key[k]['name']} ({_all_by_key[k]['region']})" for k in _compare_keys
    ]
if _compare_rows:
    st.dataframe(
        pd.DataFrame(_compare_rows, columns=["Measure", *_compare_head]),
        width="stretch",
        hide_index=True,
    )
    st.caption(
        "A dash means that figure is not published for that place, never zero. Figures sit "
        "side by side as plain text: no combined score, no ranking, and sensitive "
        "aggregates are never coloured or ranked."
    )
_CMP_TRUST = (
    "Source: Mapping Aliyah held localities file (CBS localities, CBS Census 2022 and the "
    f"datasets named in the data catalogue) - Page data built: {DATA_DATE}; each figure's year is shown - "
    f"Coverage: {len(_all_by_key):,} places held; the tray shows at most {mapdata.COMPARE_MAX} - "
    "Caveat: a dash means not published for that place, never zero; figures are compared "
    "side by side, not scored or ranked."
)
st.caption(_CMP_TRUST)
if _print_view:
    st.markdown(
        """
<style>
[data-testid="stSidebar"], [data-testid="stHeader"], [data-testid="stToolbar"],
[data-testid="stMultiSelect"], .stButton { display:none !important; }
@media print { .block-container { padding: 0 !important; } }
</style>
""",
        unsafe_allow_html=True,
    )
    st.markdown("### Compare places — print view", unsafe_allow_html=True)
    if _compare_rows:
        _head_html = "".join(
            f"<th scope='col' style='text-align:left;padding:4px 10px 4px 0'>{html.escape(h)}</th>"
            for h in ["Measure", *_compare_head]
        )
        _body_html = "".join(
            "<tr>"
            + f"<th scope='row' style='text-align:left;padding:3px 10px 3px 0'>"
            f"{html.escape(str(r[0]))}</th>"
            + "".join(
                f"<td style='padding:3px 10px 3px 0'>{html.escape(str(c))}</td>"
                for c in r[1:]
            )
            + "</tr>"
            for r in _compare_rows
        )
        st.markdown(
            "<table style='border-collapse:collapse;font-size:13px'>"
            "<caption>Compare places</caption>"
            f"<thead><tr>{_head_html}</tr></thead><tbody>{_body_html}</tbody></table>",
            unsafe_allow_html=True,
        )
        st.caption(_CMP_TRUST)
    else:
        st.caption("Pick at least two places in the compare tray to print a comparison.")

# ------------------------------------------------------------------ rankings
if colour_by != "era":
    _label, _col, _kind = mapdata.MEASURES[colour_by]
    _top, _bottom, _eligible = mapdata.rankings(df, colour_by)
    if _eligible:
        st.subheader(f"Rankings — {_label}")
        _rank_note = ""
        if colour_by in ("arnona_avg", "arnona_tariff", "spend_resident",
                         "own_revenue", "arnona_collection", "education_share"):
            _rank_note = (
                " Figures are authority/council level: regional-council towns "
                "share their council's figure, so neighbours can tie."
            )
        elif colour_by == "construction2025":
            _rank_note = " Only the 38 CBS Table A towns have this figure."
        elif colour_by == "public_housing_vacant":
            _rank_note = " Only towns with published vacant units are listed."
        elif colour_by in ("bus_stops", "bus_routes"):
            _rank_note = " Places with none found in the MOT feed are left out, not zero."
        st.caption(
            f"{_eligible:,} places with at least 2,000 residents have this figure. "
            "Smaller places are left out so a tiny village does not top the list "
            f"on a freak percentage. Rankings cover all places, not the current filters.{_rank_note}"
        )
        _rank_cols = st.columns(2)
        for _slot, _frame, _title in (
            (_rank_cols[0], _top, "Highest"),
            (_rank_cols[1], _bottom, "Lowest"),
        ):
            with _slot:
                st.markdown(f"### {_title}")
                st.dataframe(
                    pd.DataFrame(
                        {
                            "Place": _frame["name"].tolist(),
                            "Figure": [
                                mapdata.format_measure(v, _kind)
                                for v in _frame["_value"].tolist()
                            ],
                            "Population": [
                                f"{int(p):,}" if not mapdata._blank(p) else "—"
                                for p in _frame["population"].tolist()
                            ],
                        }
                    ),
                    width="stretch",
                    hide_index=True,
                )

# ------------------------------------------------------------------ catalogue
@st.cache_data(show_spinner=False)
def _load_catalogue_cached() -> list:
    # Vintage for weekly-refreshed datasets comes from the loaded meta
    # (runtime overlay if present), with a >14-day overdue flag.
    return mapdata.load_catalogue(extra=_extra)


_catalogue = _load_catalogue_cached()
if _catalogue:
    with st.expander(f"Data catalogue — every dataset considered ({len(_catalogue)})"):
        st.caption(
            "Live means it is on this map. Catalogue-only and blocked say why "
            "it is not: licence, no usable API, personal data, or terms. "
            "Nothing here is guessed or filled in. Vintage shows the source "
            "period or pull date held; 'vintage not recorded' means no date "
            "is held for that dataset."
        )
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Dataset": r.get("name", ""),
                        "Status": r.get("status", ""),
                        "Source": r.get("source", ""),
                        "Licence": r.get("licence", ""),
                        "Vintage / freshness": r.get("vintage", ""),
                        "Coverage": r.get("coverage", ""),
                        "Join key": r.get("join_key", ""),
                        "Why not / notes": r.get("notes", ""),
                    }
                    for r in _catalogue
                ]
            ),
            width="stretch",
            hide_index=True,
            height=480,
        )

with st.expander("Sources and caveats"):
    _nat = (_extra.get("national") or {})
    _cpi = _nat.get("cpi") or {}
    _dwell = _nat.get("dwelling_prices") or {}
    _wage = _nat.get("average_wage") or {}
    _national_lines = ""
    if _cpi:
        _national_lines += (
            f"- **National context (CBS):** consumer prices {_cpi.get('change_1y_pct')}% "
            f"year-on-year to {_cpi.get('latest_period')}; "
        )
    if _dwell:
        _national_lines += (
            f"dwelling prices {_dwell.get('change_1y_pct')}% year-on-year to "
            f"{_dwell.get('latest_period')} (latest months provisional); "
        )
    if _wage:
        _national_lines += (
            f"average gross wage ₪{_wage.get('avg_gross_monthly_ils_israeli_workers'):,} "
            f"a month in {_wage.get('period')}."
        )
    st.markdown(
        f"""
- **Founding year, kind of place, settlement movement, religion:** CBS
  localities file (2023), via [data.gov.il](https://data.gov.il) (bulk mirror:
  [over.org.il](https://over.org.il)). CBS gives a year,
  not a date. **Settlement movement** is the movement CBS lists the place under today.
- **Founded by** / years marked *Wikidata*: [Wikidata](https://www.wikidata.org)
  "founded by" and "inception" (CC0); the founder's name is marked (Wikidata)
  wherever it is shown.
- **Who lives here, aliyah & origin, work depth:** CBS Census 2022 selected data by
  locality via data.gov.il, estimates for 2 April 2022. About 1,185 towns have a census
  row; Palestinian localities and suppressed small places stay blank — never filled in.
  Religion, religiosity and origin figures are official CBS aggregates shown on the
  town card and compare only; the map is never coloured or ranked by religion, group
  or origin. Aliyah and origin shares cover the Jewish population and are blank where
  CBS does not publish them; CBS field definitions for the aliyah, employed/self-employed
  and density denominators are still being verified, so those labels stay plain.
- **Population:** CBS localities files, end-of-year estimates. 2017–2023 via
  data.gov.il (2023 provisional there); final end-2023, end-2024 and end-2025 from
  CBS website tables under the CBS Open Licence. From 2023 the total includes
  foreigners, so growth across 2022–2023 is not like-for-like.
- **Socioeconomic cluster:** CBS 2023 (new formula: 10 variables, so moves since
  2019 are not pure change) and CBS 2019, both 1 to 10, plus CBS peripherality
  index 2020. CBS website tables, CBS Open Licence, source acknowledged in the
  data catalogue.
- **Voting:** Central Elections Committee final results by locality, Knessets
  2003, 2009 and 2013–2022 (2006 has no locality code in the official file, so it
  cannot be joined by code and is not shown),
  via data.gov.il. Turnout and party shares count **local polling stations only**;
  double-envelope votes (soldiers, hospitals, diplomats — 9.7% of voters in 2022)
  cannot be assigned to a town, so turnout here reads lower than national turnout.
- **Local elections 2024 cycle:** statutory final-result notices in Reshumot
  (*Yalkut ha-Pirsumim*), extracted per authority (219 authorities, 1,074 towns).
  Figures are authority-wide — regional-council villages show their council's
  result, labelled. The gazette publishes voters/valid/invalid but no eligible
  voters, so there is no turnout figure; regional councils publish the head's
  name only, no vote counts. 38 authorities are missing (incl. Judea/Samaria,
  published separately); blank is not zero. Where the official notice's own
  totals disagree, figures stay as printed and the card says so.
- **New olim arrivals 2015–2025:** Ministry of Aliyah & Integration via
  data.gov.il, aggregated at build from person-level rows (never stored or
  shown) by absorption locality on arrival — flow, not resident stock, and
  people move after arrival. Card/compare only; the map is never coloured or
  ranked by aliyah or origin. Cells under 5 are suppressed; blank means fewer
  than 5 matched arrivals or an unmatched name, never zero. Ministry totals
  differ from CBS immigration totals (different universe).
- **Arnona and municipal money:** audited local-authority reports 2025 (Ministry of
  Interior via data.gov.il, CC BY) for average arnona actually charged, spend per
  resident and budget shares; residential tariffs from Arnona Israel (CC BY 4.0,
  official tariff orders, discounts excluded, tariff year shown). Regional-council
  towns show their council's figures, labelled as such.
- **Dwelling starts:** CBS Table A towns only (38 towns with over 500 starts in 2025).
  No row means "not in that table", not zero. **Main industry** is not shown: no open
  dataset gives it per locality.
- **Education, housing lotteries, air stations:** Education Ministry institutions
  table (includes kindergartens/daycare — not just schools), Dira
  BeHanacha lottery history (no open lotteries in the current file), and the
  Environmental Protection Ministry air-quality station list (stations only, no
  readings), all via data.gov.il under its default terms with attribution in the
  data catalogue, which shows the current pull date for each (checked weekly
  on the PC; flagged overdue there if no successful check in over 14 days).
- **Planning:** Planning Administration XPLAN online plans (CC BY), filed online
  from 2011 past the entry threshold. A plan is not a building approval; housing
  units are the change written in plans and can double-count amendments. Plans
  with no locality name (~15%) are excluded from town totals.
- **Light rail:** Ministry of Transport station list (CC BY), existing and planned
  together; MOT status labels lag real openings, so "planned" can already be open.
- **Transport & distances:** bus stops/routes from the Ministry of Transport GTFS feed
  (Dec 2026), derived counts only; rail stations, airports, ports, parks, beaches and
  junctions from OpenStreetMap (© OpenStreetMap contributors, ODbL). Distances are
  straight lines from the town centre, not road distance or travel time.
- **Safety counts:** police-investigated road accidents (MOT/CBS, five years to
  Oct 2026) and police investigation files by place of offence (2025) are aggregate
  counts with the framing on the card — not convictions, not a danger ranking.
  Missing means not published for that place, never zero.
- **Named military areas** (optional layer, off by default): coarse, publicly named
  camps/bases from OpenStreetMap only, heavily filtered — no units, strength or
  operational detail; sensitive site types are excluded.
- **Palestinian towns, villages and refugee camps** are from
  [OpenStreetMap](https://www.openstreetmap.org/copyright)
  (© OpenStreetMap contributors, ODbL). Most have
  no recorded founding year: many are centuries old. **Outlines** are OpenStreetMap
  areas (ODbL); where none matched, the place is a population-sized circle at an
  approximate location, labelled as such — not a boundary.
{_national_lines}
- Every dataset considered, including the ones not shown and why, is in the
  **data catalogue** above. Grey always means "not published for this place".
- Eras: {", ".join(e.label for e in ERAS)}; grey is {UNDATED.label.lower()}.
"""
    )
st.caption("[All projects](https://ziondata.link/)")
