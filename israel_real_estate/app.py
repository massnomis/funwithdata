"""Israel real estate: what homes sold for, by locality, district and year.

Reads only the small tables that pipeline/build.py writes into data/. The raw archive
(about 520 MB) is never loaded here.
"""

from __future__ import annotations

import json
from pathlib import Path

import altair as alt
import pandas as pd
import pydeck as pdk
import streamlit as st

DATA = Path(__file__).resolve().parent / "data"
MIN_CLEAN_OPTIONS = (1, 5, 10, 25, 50)
METRICS = {
    "Median price per m² (₪)": ("median_ppm_nis", "₪ / m²"),
    "Median sale price (₪)": ("median_price_nis", "₪"),
    "Clean home sales (count)": ("clean_sales", "sales"),
}
# Five bins, light to dark, so the darker the locality the higher the value.
PALETTE = [
    [247, 252, 240],
    [186, 228, 188],
    [123, 204, 196],
    [43, 140, 190],
    [8, 64, 129],
]


@st.cache_data(show_spinner=False)
def load_tables() -> dict[str, pd.DataFrame]:
    names = ["localities", "locality_year", "district_year", "national_year"]
    tables = {}
    for name in names:
        frame = pd.read_csv(DATA / f"{name}.csv", encoding="utf-8")
        tables[name] = frame
    return tables


@st.cache_data(show_spinner=False)
def load_text(name: str) -> str:
    return (DATA / name).read_text(encoding="utf-8")


@st.cache_data(show_spinner=False)
def load_audit() -> dict:
    return json.loads(load_text("audit.json"))


def bins_for(values: pd.Series) -> list[float]:
    """Quantile cut points for the palette. Empty input gives no cut points."""
    clean = values.dropna()
    if clean.empty:
        return []
    return [float(clean.quantile(q)) for q in (0.2, 0.4, 0.6, 0.8)]


def colour_for(value, cuts: list[float]) -> list[int]:
    if pd.isna(value) or not cuts:
        return [180, 180, 180, 160]
    index = sum(value > c for c in cuts)
    return PALETTE[min(index, len(PALETTE) - 1)] + [200]


def year_view(
    locality_year: pd.DataFrame, year: int, min_clean: int, districts: list[str]
) -> pd.DataFrame:
    """Rows for one year, with only the places that pass the sample threshold."""
    view = locality_year[locality_year["year"].eq(year)]
    view = view[view["clean_sales"].ge(min_clean)]
    if districts:
        view = view[view["district"].isin(districts)]
    return view


def points_frame(view: pd.DataFrame) -> pd.DataFrame:
    """Localities for the chosen year that have a map point (locality_year carries lat/lon)."""
    return view.dropna(subset=["lat", "lon"])


def tooltip_text(row: dict) -> str:
    def fmt(value, suffix=""):
        if value is None or pd.isna(value):
            return "not enough sales"
        return f"{value:,.0f}{suffix}"

    return (
        f"{row['name']} ({row['district'] if isinstance(row.get('district'), str) else 'district not in CBS'})\n"
        f"Median per m²: {fmt(row.get('median_ppm_nis'), ' ₪')}\n"
        f"Median price: {fmt(row.get('median_price_nis'), ' ₪')}\n"
        f"Clean home sales: {row.get('clean_sales', 0):,}"
    )


def map_tab(
    tables: dict, year: int, min_clean: int, districts: list[str], metric_label: str
) -> None:
    metric_col, unit = METRICS[metric_label]
    view = year_view(tables["locality_year"], year, min_clean, districts)
    points = points_frame(view)
    if points.empty:
        st.info(
            "No localities pass these filters for this year. Lower the minimum sales or pick another year."
        )
        return
    cuts = bins_for(points[metric_col])
    points = points.assign(
        colour=points[metric_col].map(lambda v: colour_for(v, cuts)),
        tooltip=[tooltip_text(r) for r in points.to_dict("records")],
    )
    radius = points["clean_sales"].clip(lower=1) ** 0.5 * 60
    points = points.assign(radius=radius)
    layer = pdk.Layer(
        "ScatterplotLayer",
        data=points,
        get_position="[lon, lat]",
        get_fill_color="colour",
        get_radius="radius",
        radius_min_pixels=3,
        radius_max_pixels=40,
        pickable=True,
    )
    deck = pdk.Deck(
        layers=[layer],
        initial_view_state=pdk.ViewState(latitude=31.5, longitude=34.9, zoom=7.2),
        map_style="light",
        tooltip={"text": "{tooltip}"},
    )
    st.pydeck_chart(deck, height=640)
    edges = [f"{c:,.0f}" for c in cuts]
    bands = (
        " · ".join(
            [f"under {edges[0]}"]
            + [f"{a}–{b}" for a, b in zip(edges[:-1], edges[1:], strict=True)]
            + [f"over {edges[-1]}"]
        )
        if edges
        else "not enough data"
    )
    st.caption(
        f"{len(points):,} localities for {year}, each with at least {min_clean} clean home sales. "
        f"Colour bands ({unit}, quintiles): {bands}. Dot size follows the number of sales."
    )


def trends_tab(tables: dict, metric_label: str, districts: list[str], latest_full: int) -> None:
    metric_col, unit = METRICS[metric_label]
    unit = f"{unit} (nominal)" if unit.startswith("₪") else unit
    national = tables["national_year"].assign(scope="Israel")
    frames = [national]
    if districts:
        d = tables["district_year"]
        frames.append(d[d["district"].isin(districts)].rename(columns={"district": "scope"}))
    data = pd.concat(frames, ignore_index=True)
    data = data[data["reliable"].eq(True)]
    data = data[data["year"].le(latest_full)]
    chart = (
        alt.Chart(data)
        .mark_line(point=True)
        .encode(
            x=alt.X("year:O", title="Deal year"),
            y=alt.Y(f"{metric_col}:Q", title=unit),
            color=alt.Color("scope:N", title=None),
            tooltip=["scope", "year", alt.Tooltip(f"{metric_col}:Q", format=",.0f"), "clean_sales"],
        )
        .properties(height=380)
    )
    st.altair_chart(chart, width="stretch")
    volume = (
        alt.Chart(tables["national_year"])
        .mark_bar()
        .encode(
            x=alt.X("year:O", title="Deal year"),
            y=alt.Y("clean_sales:Q", title="Clean home sales"),
            tooltip=["year", "clean_sales", "home_deals", "all_deals"],
        )
        .properties(height=220)
    )
    st.altair_chart(volume, width="stretch")
    st.caption(
        f"Prices are nominal ₪ with no inflation adjustment. Only full years with at least 5 clean sales "
        f"are plotted (through {latest_full}). The bars show every year, including the partial latest year, "
        "and count sales by deal date."
    )


def localities_tab(tables: dict, districts: list[str], min_clean: int, query: str) -> None:
    table = tables["localities"]
    table = table[table["all_clean_sales"].fillna(0).ge(min_clean)]
    if districts:
        table = table[table["district"].isin(districts)]
    if query:
        table = table[table["name"].fillna("").str.contains(query, case=False, regex=False)]
    columns = {
        "name": "Locality",
        "district": "District",
        "subdistrict": "Sub-district",
        "all_deals": "All deals",
        "home_deals": "Home deals",
        "all_clean_sales": "Clean sales (all years)",
        "all_median_ppm_nis": "Median ₪/m² (all years)",
        "all_median_price_nis": "Median price ₪ (all years)",
        "first_deal_year": "First deal year",
        "last_deal_year": "Last deal year",
        "in_cbs": "In CBS",
    }
    shown = (
        table[list(columns)]
        .rename(columns=columns)
        .sort_values("Clean sales (all years)", ascending=False)
    )
    st.dataframe(shown, width="stretch", hide_index=True, height=560)
    st.caption(f"{len(shown):,} localities. Download the full tables from the About tab.")


def audit_tab(tables: dict) -> None:
    audit = load_audit()
    rows, codes = audit["rows"], audit["codes"]
    cols = st.columns(4)
    cols[0].metric("Rows in archive", f"{rows['read']:,}")
    cols[1].metric("Home sales", f"{audit['home_rows']:,}")
    cols[2].metric("Clean home sales", f"{audit['clean_home_sales']:,}")
    cols[3].metric("Settlement codes with deals", f"{codes['distinct_codes']:,}")
    st.subheader("What the price figures exclude")
    waterfall = pd.DataFrame(audit["home_waterfall"])
    waterfall["rule"] = waterfall["rule"].map(
        lambda r: {
            "partial_share": "Partial ownership (portion below 1)",
            "date_unparseable": "Deal date missing or invalid",
            "no_settlement_code": "No settlement code (blank, צהל)",
            "area_missing_or_implausible": "Area missing or outside 10–1,000 m²",
            "amount_implausible": "Amount below ₪10,000 or missing",
            "price_per_m2_implausible": "Price per m² outside ₪1,000–200,000",
            "clean": "Clean (used)",
        }.get(r, r)
    )
    waterfall["count"] = waterfall["dropped"].where(
        waterfall["rule"] != "Clean (used)", waterfall["kept"]
    )
    chart = (
        alt.Chart(waterfall)
        .mark_bar()
        .encode(
            y=alt.Y("rule:N", sort=None, title=None, axis=alt.Axis(labelLimit=320)),
            x=alt.X("count:Q", title="Home sales"),
            tooltip=["rule", alt.Tooltip("count:Q", format=",")],
        )
        .properties(height=200)
    )
    st.altair_chart(chart, width="stretch")
    st.subheader("Full audit")
    st.caption(
        f"Generated {audit['generated_at']}. Source retrieved {audit['source']['retrieved_at']}, "
        f"SHA-256 `{audit['source']['sha256']}`."
    )
    body = load_text("audit.md").split("\n", 1)[1]  # the page already has a heading
    st.markdown(body)


@st.cache_data(show_spinner=False)
def load_parcels(code: str) -> dict | None:
    import gzip

    path = DATA / "parcels" / f"{code}_parcels.geojson.gz"
    if not path.exists():
        return None
    with gzip.open(path, "rt", encoding="utf-8") as f:
        collection = json.load(f)
    coverage = json.loads((DATA / "parcels" / f"{code}_coverage.json").read_text(encoding="utf-8"))
    return {"features": collection["features"], "coverage": coverage}


def parcels_tab(code: str = "5000") -> None:
    data = load_parcels(code)
    if data is None:
        st.info("Parcel polygons for this city have not been built yet.")
        return
    cov = data["coverage"]
    year = cov["latest_full_year"]
    value_col = st.radio(
        "Price measure",
        [f"median_ppm_{year}_nis", "median_ppm_nis"],
        format_func=lambda c: (
            f"Median ₪ per m², {year}"
            if c.endswith(f"{year}_nis")
            else "Median ₪ per m², all years"
        ),
        horizontal=True,
    )
    features = []
    for f in data["features"]:
        props = dict(f["properties"])
        if value_col not in props:
            continue
        props["tooltip"] = (
            f"Parcel {props['gush']}/{props['chelka']}"
            f"{' · ' + props['neighbourhoods'] if props.get('neighbourhoods') else ''}\n"
            f"Median per m²: {props[value_col]:,} ₪\n"
            f"Clean sales: {props.get('clean_sales', 0):,}"
        )
        features.append({**f, "properties": props})
    if not features:
        st.info("No parcels with clean sales for this measure.")
        return
    values = pd.Series([f["properties"][value_col] for f in features])
    cuts = bins_for(values)
    for f in features:
        f["properties"]["colour"] = colour_for(f["properties"][value_col], cuts)
    layer = pdk.Layer(
        "GeoJsonLayer",
        data={"type": "FeatureCollection", "features": features},
        get_fill_color="properties.colour",
        get_line_color=[60, 60, 60, 120],
        line_width_min_pixels=0.3,
        pickable=True,
        filled=True,
    )
    lons = [f["properties"]["lon"] for f in features]
    lats = [f["properties"]["lat"] for f in features]
    deck = pdk.Deck(
        layers=[layer],
        initial_view_state=pdk.ViewState(
            latitude=sum(lats) / len(lats), longitude=sum(lons) / len(lons), zoom=12.5
        ),
        map_style="light",
        tooltip={"text": "{tooltip}"},
    )
    st.pydeck_chart(deck, height=640)
    st.caption(
        f"{len(features):,} parcels with polygons and clean sales. "
        f"Clean sales placed on a parcel: {cov['clean_sales_placed_on_parcel']:,} of {cov['clean_sales']:,} "
        f"({cov['clean_share_placed']:.0%}). Parcels not in the register, or matched to another town, "
        f"are left out. Source: nadlan parcel geometry via over.org.il."
    )


def about_tab() -> None:
    st.markdown(
        """
**What this is.** Every registered sale in the Israeli Tax Authority's deal records, grouped by
CBS locality, district and year, with the method and the audit shown in the other tabs.

**Source.** The over.org.il archive of the gov.il deal search. It is an append-only history: each
row is a deal and the time this archive first saw it. The source does not state a licence, so
check reuse before any public release.

**Price figures.** Median price per m² and median price use only *clean home sales*: a
dwelling type, full ownership, a plausible area and a plausible price. The Audit tab shows how
many rows each rule removes.

**Not included.** Land, offices, shops and other non-dwelling deals are counted in the volume
columns but not in price figures. Blank-code rows (צהל) and codes CBS does not list cannot be
placed on the map.
        """
    )
    st.download_button(
        "Download localities.csv",
        (DATA / "localities.csv").read_bytes(),
        file_name="localities.csv",
        mime="text/csv",
    )
    st.download_button(
        "Download locality_year.csv",
        (DATA / "locality_year.csv").read_bytes(),
        file_name="locality_year.csv",
        mime="text/csv",
    )


def main() -> None:
    st.set_page_config(
        page_title="Israel real estate", page_icon=":material/home_work:", layout="wide"
    )
    st.title("Israel real estate, by place and year")
    tables = load_tables()
    years = sorted(tables["locality_year"]["year"].dropna().astype(int).unique())
    audit = load_audit()
    latest_full = int(audit["dates"]["latest_full_year"])
    default_year = latest_full if latest_full in years else years[-1]

    with st.sidebar:
        st.header("Filters")
        year = st.selectbox("Year", years, index=years.index(default_year))
        metric = st.selectbox("Measure", list(METRICS))
        min_clean = st.select_slider("Minimum clean sales in the place", MIN_CLEAN_OPTIONS, value=5)
        districts = st.multiselect(
            "Districts",
            sorted(d for d in tables["localities"]["district"].dropna().unique() if d),
        )
        query = st.text_input("Find a locality", "")
        st.caption(f"Archive built {audit['generated_at'][:10]}. Latest full year: {latest_full}.")

    map_t, parcels_t, trends_t, table_t, audit_t, about_t = st.tabs(
        ["Map", "Parcels (Tel Aviv)", "Trends", "Localities", "Audit", "About"]
    )
    with map_t:
        map_tab(tables, year, min_clean, districts, metric)
    with parcels_t:
        parcels_tab("5000")
    with trends_t:
        trends_tab(tables, metric, districts, latest_full)
    with table_t:
        localities_tab(tables, districts, min_clean, query)
    with audit_t:
        audit_tab(tables)
    with about_t:
        about_tab()


if __name__ == "__main__":
    main()
