"""Long-run history tab: what homes sold for, by locality, district and year, since 1998.

Built from the full Tax Authority deal archive (via over.org.il) by pipeline/build.py, which writes
small aggregate tables into history_data/. The raw archive (about 520 MB) is never loaded here.
The individual recent deals live in the app's SQLite database (see over_deals.py); this module
shows only the aggregates and the audit. app.py calls render() inside its "Long-run history" tab.
"""

from __future__ import annotations

import html
import json
from pathlib import Path

import altair as alt
import colors
import geo
import pandas as pd
import present as pr
import pydeck as pdk
import streamlit as st

DATA = Path(__file__).resolve().parent / "history_data"
MIN_CLEAN_OPTIONS = (1, 5, 10, 25, 50)
METRICS = {
    "Median price per m² (₪)": ("median_ppm_nis", "₪ / m²"),
    "Median sale price (₪)": ("median_price_nis", "₪"),
    "Clean home sales (count)": ("clean_sales", "sales"),
}
# Five bins, canonical green -> red, solid fills. Prices: cheaper green,
# dearer red. Sales counts are reversed: fewer red, more green.
PALETTE = [list(c) for c in colors.SEQUENTIAL]
PALETTE_REVERSED = [list(c) for c in reversed(colors.SEQUENTIAL)]


@st.cache_data(ttl=3600, show_spinner=False)
def load_tables() -> dict[str, pd.DataFrame]:
    names = ["localities", "locality_year", "district_year", "national_year"]
    tables = {}
    for name in names:
        frame = pd.read_csv(DATA / f"{name}.csv", encoding="utf-8")
        tables[name] = frame
    return tables


@st.cache_data(ttl=3600, show_spinner=False)
def load_text(name: str) -> str:
    return (DATA / name).read_text(encoding="utf-8")


@st.cache_data(ttl=3600, show_spinner=False)
def load_audit() -> dict:
    return json.loads(load_text("audit.json"))


def bins_for(values: pd.Series) -> list[float]:
    """Quantile cut points for the palette. Empty input gives no cut points."""
    clean = values.dropna()
    if clean.empty:
        return []
    return [float(clean.quantile(q)) for q in (0.2, 0.4, 0.6, 0.8)]


def colour_for(value, cuts: list[float], palette: list[list[int]] | None = None) -> list[int]:
    palette = palette or PALETTE
    if pd.isna(value) or not cuts:
        return [*colors.GREY, 255]  # solid grey: no data
    index = sum(value > c for c in cuts)
    return palette[min(index, len(palette) - 1)] + [255]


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


def tooltip_props(row: dict) -> dict[str, str]:
    """Plain-text fields for the map hover card (pr.TIP_HTML supplies the layout)."""

    def fmt(value, suffix=""):
        if value is None or pd.isna(value):
            return "not enough sales"
        return f"{value:,.0f}{suffix}"

    district = row.get("district")
    district = district if isinstance(district, str) else "district not in CBS"
    return pr.tooltip(
        pr.town(str(row["name"])),
        [
            ("Median price", fmt(row.get("median_price_nis"), " ₪")),
            ("Clean home sales", f"{row.get('clean_sales', 0):,}"),
        ],
        ("Median per m²", fmt(row.get("median_ppm_nis"), " ₪")),
        sub=pr.district(district),
    )


def band_labels(cuts: list[float]) -> list[str]:
    """One label per palette colour, from the quintile cut points."""
    edges = [f"{c:,.0f}" for c in cuts]
    return (
        [f"under {edges[0]}"]
        + [f"{a}–{b}" for a, b in zip(edges[:-1], edges[1:], strict=True)]
        + [f"over {edges[-1]}"]
    )


def legend_html(cuts, unit, palette=None, words=("cheaper", "dearer")) -> str:
    """A colour key: one solid swatch per quintile band, direction words at
    both ends plus the solid-grey no-data swatch named in words."""
    if not cuts:
        return f"<div>{html.escape(unit)}: not enough data for colour bands</div>"
    labels = band_labels(cuts)
    labels[0] = f"{words[0]} \u00b7 {labels[0]}"
    labels[-1] = f"{labels[-1]} \u00b7 {words[1]}"
    items = "".join(
        '<span style="display:inline-block;margin:0 14px 4px 0;white-space:nowrap">'
        f'<span aria-hidden="true" style="display:inline-block;width:14px;height:14px;border-radius:3px;'
        f'vertical-align:middle;margin-right:5px;background:rgb({r},{g},{b})"></span>{label}</span>'
        for (r, g, b), label in zip(palette or PALETTE, labels, strict=True)
    )
    grey = (
        '<span style="display:inline-block;margin:0 14px 4px 0;white-space:nowrap">'
        '<span aria-hidden="true" style="display:inline-block;width:14px;height:14px;border-radius:3px;'
        'vertical-align:middle;margin-right:5px;background:#8a8a8a"></span>grey = no data</span>'
    )
    return f"<div>{html.escape(unit)} (quintiles)<br/>{items}{grey}</div>"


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
    points = points.reset_index(drop=True)
    cuts = bins_for(points[metric_col])
    palette = PALETTE_REVERSED if metric_col == "clean_sales" else PALETTE
    points = points.assign(
        colour=points[metric_col].map(lambda v: colour_for(v, cuts, palette))
    )
    tips = {i: tooltip_props(r) for i, r in enumerate(points.to_dict("records"))}
    points = points.join(pd.DataFrame.from_dict(tips, orient="index"))
    towns = points.rename(columns={"settlement_code": "id"}).assign(
        settlement_name=points["name"], label=[pr.town(n) for n in points["name"]]
    )
    boundary = geo.load()
    covered = geo.coverage(towns, boundary)
    fills = dict(zip(points.index, points["colour"], strict=True))
    fc = geo.choropleth(
        towns[covered],
        points.loc[covered, metric_col],
        boundary,
        False,
        lambda v: f"{v:,.0f}",
        tips=tips,
        fills=fills,
    )
    layers = []
    if fc["features"]:
        layers.append(
            pdk.Layer(
                "GeoJsonLayer",
                fc,
                filled=True,
                stroked=True,
                pickable=True,
                get_fill_color="properties.fill",
                get_line_color=[255, 255, 255, 255],
                line_width_min_pixels=0.5,
                auto_highlight=True,
                highlight_color=[16, 36, 47, 255],
            )
        )
    dots = points[~covered].copy()
    radius = points["clean_sales"].clip(lower=1) ** 0.5 * 60
    dots = dots.assign(radius=radius.loc[dots.index])
    if not dots.empty:
        layers.append(
            pdk.Layer(
                "ScatterplotLayer",
                data=dots,
                get_position="[lon, lat]",
                get_fill_color="colour",
                get_radius="radius",
                radius_min_pixels=3,
                radius_max_pixels=40,
                pickable=True,
                stroked=True,
                get_line_color=[255, 255, 255, 255],
                line_width_min_pixels=1,
            )
        )
    deck = pdk.Deck(
        layers=layers,
        initial_view_state=pdk.ViewState(latitude=31.55, longitude=34.95, zoom=7.1),
        map_style=None,
        tooltip={"html": pr.TIP_HTML, "style": pr.TOOLTIP_STYLE},
    )
    words = ("fewer sales", "more sales") if metric_col == "clean_sales" else ("cheaper", "dearer")
    st.markdown(legend_html(cuts, unit, palette, words), unsafe_allow_html=True)
    st.container(key="country_map_history").pydeck_chart(deck, height=640)
    st.caption(
        f"{len(points):,} localities for {year}, each with at least {min_clean} clean home sales. "
        f"{int(covered.sum()):,} are shaded town outlines; {len(dots):,} are dots where no outline "
        "is available. Dot size follows the number of sales. Hover for figures."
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
    data = data.assign(
        scope_label=lambda d: d["scope"].map(
            lambda s: f"Israel · {pr.iso('ישראל')}" if s == "Israel" else pr.district(s)
        )
    )
    chart = (
        alt.Chart(data)
        .mark_line(point=True)
        .encode(
            x=alt.X("year:O", title="Deal year"),
            y=alt.Y(f"{metric_col}:Q", title=unit),
            color=alt.Color("scope_label:N", title=None),
            tooltip=[
                "scope_label",
                "year",
                alt.Tooltip(f"{metric_col}:Q", format=",.0f"),
                "clean_sales",
            ],
        )
        .properties(height=380)
    )
    st.altair_chart(chart, width="stretch")
    volume_data = tables["national_year"].assign(
        status=lambda d: d["year"].gt(latest_full).map({True: "partial year", False: "full year"})
    )
    volume = (
        alt.Chart(volume_data)
        .mark_bar()
        .encode(
            x=alt.X("year:O", title="Deal year"),
            y=alt.Y("clean_sales:Q", title="Clean home sales"),
            color=alt.Color(
                "status:N",
                title=None,
                scale=alt.Scale(domain=["full year", "partial year"], range=["#0068c9", "#bdbdbd"]),
                legend=alt.Legend(orient="top"),
            ),
            tooltip=["year", "status", "clean_sales", "home_deals", "all_deals"],
        )
        .properties(height=220)
    )
    st.altair_chart(volume, width="stretch")
    partial_years = volume_data.loc[volume_data["status"].eq("partial year"), "year"]
    st.caption(
        f"Not adjusted for inflation. Lines: full years with at least 5 clean sales, through {latest_full}."
        + (
            f" Grey bar ({', '.join(str(int(y)) for y in partial_years)}): a partial year."
            if len(partial_years)
            else ""
        )
        + " Year and Minimum clean sales do not apply here."
    )


def localities_tab(tables: dict, districts: list[str], min_clean: int, query: str) -> None:
    table = tables["localities"]
    table = table[table["all_clean_sales"].fillna(0).ge(min_clean)]
    if districts:
        table = table[table["district"].isin(districts)]
    if query:
        q = query.lower()
        table = table[
            table["name"].fillna("").str.contains(q, case=False, regex=False)
            | table["name"].map(lambda n: q in pr.english(n).lower())
        ]
    table = table.assign(
        disp=[pr.town(n) for n in table["name"]],
        district_disp=[pr.district(d) for d in table["district"]],
        subdistrict_disp=[pr.town(s) if pr.english(s) else pr.iso(s) for s in table["subdistrict"]],
    )
    columns = {
        "disp": "Locality",
        "district_disp": "District",
        "subdistrict_disp": "Sub-district",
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
    count = st.column_config.NumberColumn(format="localized")
    year = st.column_config.NumberColumn(format="%d")
    st.dataframe(
        shown,
        width="stretch",
        hide_index=True,
        height=560,
        column_config={
            "All deals": count,
            "Home deals": count,
            "Clean sales (all years)": count,
            "Median ₪/m² (all years)": st.column_config.NumberColumn(format="localized"),
            "Median price ₪ (all years)": st.column_config.NumberColumn(format="localized"),
            "First deal year": year,
            "Last deal year": year,
        },
    )
    st.caption(
        f"{len(shown):,} localities. Uses the Minimum clean sales, Districts and Find a locality filters; "
        "Year and Measure do not apply. Download the tables from the Audit tab."
    )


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
            "no_settlement_code": "No settlement code (blank, or צהל = army bases)",
            "area_missing_or_implausible": "Area missing or outside 10–1,000 m²",
            "amount_implausible": "Amount below ₪10,000 or missing",
            "price_per_m2_implausible": "Price per m² outside ₪1,000–200,000",
            "clean": "Clean (used)",
        }.get(r, r)
    )
    waterfall["count"] = waterfall["dropped"].where(
        waterfall["rule"] != "Clean (used)", waterfall["kept"]
    )
    bars = (
        alt.Chart(waterfall)
        .mark_bar()
        .encode(
            y=alt.Y("rule:N", sort=None, title=None, axis=alt.Axis(labelLimit=320)),
            x=alt.X("count:Q", title="Home sales"),
            tooltip=["rule", alt.Tooltip("count:Q", format=",")],
        )
    )
    labels = bars.mark_text(align="left", dx=4, baseline="middle").encode(
        text=alt.Text("count:Q", format=",")
    )
    chart = (bars + labels).properties(height=32 * len(waterfall) + 40)
    st.altair_chart(chart, width="stretch")
    st.subheader("Full audit")
    st.caption(
        f"Source retrieved {audit['source']['retrieved_at']}, SHA-256 `{audit['source']['sha256']}`."
    )
    body = load_text("audit.md").split("\n", 1)[1]  # the page already has a heading
    st.markdown(body)


@st.cache_data(ttl=3600, show_spinner=False)
def load_parcels(code: str) -> dict | None:
    import gzip

    if not str(code).isdigit():  # settlement codes only; never a path
        return None
    path = DATA / "parcels" / f"{code}_parcels.geojson.gz"
    if not path.exists():
        return None
    with gzip.open(path, "rt", encoding="utf-8") as f:
        collection = json.load(f)
    coverage = json.loads((DATA / "parcels" / f"{code}_coverage.json").read_text(encoding="utf-8"))
    blocks_path = DATA / "parcels" / f"{code}_blocks.geojson.gz"
    blocks = []
    if blocks_path.exists():
        with gzip.open(blocks_path, "rt", encoding="utf-8") as f:
            blocks = json.load(f)["features"]
    return {"features": collection["features"], "blocks": blocks, "coverage": coverage}


def parcel_towns() -> list[str]:
    """Settlement codes that have a built parcel map, Tel Aviv first, then by code."""
    codes = [p.name.split("_")[0] for p in (DATA / "parcels").glob("*_parcels.geojson.gz")]
    return sorted(set(codes), key=lambda c: (c != "5000", int(c) if c.isdigit() else 0))


def _town_names() -> dict[str, str]:
    path = DATA / "localities.csv"
    if not path.exists():
        return {}
    frame = pd.read_csv(path, dtype={"settlement_code": str}, usecols=["settlement_code", "name"])
    return dict(zip(frame["settlement_code"], frame["name"], strict=True))


GAP_WORDS = {
    "parcel_not_in_layer": (
        "are on a block the parcel layer has, but under a parcel number it no longer lists, "
        "as when a block was re-divided after the sale"
    ),
    "block_not_in_layer": (
        "are on a block the parcel layer doesn't have near this town, as for land not yet "
        "registered in parcels"
    ),
    "no_block_number": "have no usable block or parcel number in the sale record",
    "not_fetched": "are on parcels whose shapes are still being fetched",
}


def parcel_coverage_note(cov: dict) -> tuple[str, str]:
    """("warning" or "caption", text) saying how much of the town's sales the map covers.

    A warning only while the town's walk of the parcel layer is unfinished. Once it has
    finished, sales left off the map are ones whose block and parcel the layer doesn't
    hold, and the note says which kind, with counts.
    """
    status = cov.get("deal_rows_by_parcel_status", {})
    placed = cov.get("clean_sales_placed_on_parcel", 0)
    clean = cov.get("clean_sales", 0)
    share = cov.get("clean_share_placed") or 0
    pending = status.get("not_fetched", 0)
    if pending and not cov.get("layer_crawl_complete"):
        rows = cov.get("archive_rows") or 0
        return "warning", (
            f"Partial map. Parcel shapes for this town are still being fetched, so "
            f"{pending:,} of its {rows:,} deal rows ({pending / rows if rows else 0:.0%}) "
            f"aren't on a parcel yet. So far {placed:,} of {clean:,} clean home sales "
            f"({share:.0%}) are on the map."
        )
    text = f"{placed:,} of this town's {clean:,} clean home sales ({share:.0%}) are on the map."
    reasons = {k: v for k, v in (cov.get("clean_sales_unplaced_by_reason") or {}).items() if v}
    if reasons:
        parts = [
            f"{n:,} {GAP_WORDS.get(k, 'could not be placed')}"
            for k, n in sorted(reasons.items(), key=lambda kv: -kv[1])
        ]
        text += " Of the rest, " + "; ".join(parts) + "."
        on_block = cov.get("clean_sales_on_block_outline") or 0
        if on_block:
            text += (
                f" The map still shows {on_block:,} of those on their block, shaded lighter, "
                "where the parcel number is gone but the block is known."
            )
    elif clean - placed > 0:
        text += (
            f" The other {clean - placed:,} name a block and parcel that the national parcel "
            "layer doesn't hold for this town, so they can't be placed."
        )
    return "caption", text


def parcels_tab(code: str | None = None) -> None:
    towns = parcel_towns()
    if not towns:
        st.info("Parcel maps are not available right now. Town medians are on the Map tab.")
        return
    if code is None:
        names = _town_names()
        code = (
            towns[0]
            if len(towns) == 1
            else st.selectbox(
                "Town",
                towns,
                format_func=lambda c: pr.town(names.get(c, c)),
                key="hist_parcel_town", persist_state="session",
            )
        )
    data = load_parcels(code)
    if data is None:
        st.info("Parcel polygons for this town are not available yet. Pick another town above.")
        return
    cov = data["coverage"]
    year = cov["latest_full_year"]
    level, note = parcel_coverage_note(cov)
    (st.warning if level == "warning" else st.caption)(note)
    st.caption(
        f"Parcel maps are built for {len(towns)} town{'s' if len(towns) != 1 else ''}. "
        "The filters above do not apply here; pick the price measure below."
    )
    value_col = st.radio(
        "Price measure",
        [f"median_ppm_{year}_nis", "median_ppm_nis"],
        format_func=lambda c: (
            f"Median ₪ per m², {year}"
            if c.endswith(f"{year}_nis")
            else "Median ₪ per m², all years"
        ),
        horizontal=True,
        key="hist_parcel_measure", persist_state="session",
    )
    # the count beside the median covers the same sales: that year's, or all years
    count_col, count_label = (
        (f"clean_{year}", f"Clean sales in {year}")
        if value_col == f"median_ppm_{year}_nis"
        else ("clean_sales", "Clean sales, all years")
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
            f"{count_label}: {props.get(count_col, 0):,}"
        )
        features.append({**f, "properties": props})
    blocks = []
    for f in data.get("blocks") or []:
        props = dict(f["properties"])
        if value_col not in props:
            continue
        props["tooltip"] = (
            f"Block {props['gush']}, whole block (approximate outline, no fill)\n"
            f"Sales on parcel numbers today's register doesn't list "
            f"({props.get('parcel_numbers', 0):,} numbers)\n"
            f"Median per m²: {props[value_col]:,} ₪\n"
            f"{count_label}: {props.get(count_col, 0):,}"
        )
        blocks.append({**f, "properties": props})
    if not features and not blocks:
        st.info("No parcels with clean sales for this measure. Try the other price measure above.")
        return
    show_blocks = bool(blocks) and st.checkbox(
        "Also shade whole blocks for sales whose parcel number is no longer in the register",
        value=True,
        key="hist_parcel_blocks", persist_state="session",
    )
    values = pd.Series([f["properties"][value_col] for f in features + blocks])
    cuts = bins_for(values)
    for f in features:
        f["properties"]["colour"] = colour_for(f["properties"][value_col], cuts)
    for f in blocks:
        # Whole blocks are approximate: a thick solid outline in the band
        # colour, no fill at all (never a half-shaded wash).
        f["properties"]["colour"] = colour_for(f["properties"][value_col], cuts)
    layers = []
    if show_blocks:
        layers.append(
            pdk.Layer(
                "GeoJsonLayer",
                data={"type": "FeatureCollection", "features": blocks},
                get_line_color="properties.colour",
                line_width_min_pixels=3,
                pickable=True,
                filled=False,
                stroked=True,
            )
        )
    layers.append(
        pdk.Layer(
            "GeoJsonLayer",
            data={"type": "FeatureCollection", "features": features},
            get_fill_color="properties.colour",
            get_line_color=[255, 255, 255, 255],
            line_width_min_pixels=0.3,
            pickable=True,
            filled=True,
        )
    )
    centre = features or blocks
    lons = [f["properties"]["lon"] for f in centre]
    lats = [f["properties"]["lat"] for f in centre]
    deck = pdk.Deck(
        layers=layers,
        initial_view_state=pdk.ViewState(
            latitude=sum(lats) / len(lats), longitude=sum(lons) / len(lons), zoom=12.5
        ),
        map_style=None,
        tooltip={"text": "{tooltip}"},
    )
    st.markdown(legend_html(cuts, "Median \u20aa per m\u00b2"), unsafe_allow_html=True)
    st.pydeck_chart(deck, height=640)
    which = f"clean sales in {year}" if value_col.endswith(f"{year}_nis") else "clean sales"
    shown = f"{len(features):,} parcels shown: those with {which}."
    if show_blocks:
        shown += (
            f" {len(blocks):,} outlined shapes with no fill are whole blocks (approximate), "
            "for sales whose parcel number the register no longer lists."
        )
    st.caption(
        shown + " Shapes: nadlan parcel geometry and the Survey of Israel parcel layer "
        "(המרכז למיפוי ישראל), both via over.org.il."
    )


def about_tab() -> None:
    st.markdown(
        """
**What this is.** Every registered sale in the Israeli Tax Authority's deal records, grouped by
CBS locality, district and year, with the method and the audit shown in the other tabs.

**Source.** The over.org.il archive of the gov.il deal search. It is an append-only history: each
row is a deal and the time this archive first saw it. The records are public government data
published by the Tax Authority on gov.il.

**Price figures.** Median price per m² and median price use only *clean home sales*: a
dwelling type, full ownership, a plausible area and a plausible price. The Audit tab shows how
many rows each rule removes.

**Not included.** Land, offices, shops and other non-dwelling deals are counted in the volume
columns but not in price figures. Blank-code rows (צהל, the army's code: not a town) and codes CBS does not list cannot be
placed on the map.
        """
    )
    st.subheader("Downloads")
    files = sorted(DATA.glob("*.csv")) + [DATA / "audit.json", DATA / "audit.md"]
    for path in files:
        mime = (
            "text/csv"
            if path.suffix == ".csv"
            else ("application/json" if path.suffix == ".json" else "text/markdown")
        )
        st.download_button(
            f"Download {path.name}",
            path.read_bytes(),
            file_name=path.name,
            mime=mime,
            key=f"download-{path.name}",
        )


def render() -> None:
    """The Long-run history tab: its own filters, then Map, Trends, Localities, Parcels, Audit."""
    if not (DATA / "audit.json").exists():
        st.info("The long-run history isn't available right now. Please check back later.")
        return
    tables = load_tables()
    years = sorted(tables["locality_year"]["year"].dropna().astype(int).unique())
    audit = load_audit()
    latest_full = int(audit["dates"]["latest_full_year"])
    default_year = latest_full if latest_full in years else years[-1]

    st.markdown(
        f"**Every registered sale since {years[0]}**, as medians by locality, district and year. "
        f"Archive built {audit['generated_at'][:10]}. The Audit tab lists which sales are priced."
    )
    c1, c2, c3 = st.columns(3)
    year = c1.selectbox("Year", years, index=years.index(default_year), key="hist_year", persist_state="session")
    metric = c2.selectbox("Measure", list(METRICS), key="hist_metric", persist_state="session")
    min_clean = c3.select_slider(
        "Minimum clean sales in the place", MIN_CLEAN_OPTIONS, value=5, key="hist_min", persist_state="session"
    )
    c4, c5 = st.columns(2)
    districts = c4.multiselect(
        "Districts",
        sorted(d for d in tables["localities"]["district"].dropna().unique() if d),
        format_func=pr.district,
        key="hist_districts", persist_state="session",
    )
    query = c5.text_input("Find a locality", "", key="hist_query", persist_state="session")

    map_t, trends_t, table_t, parcels_t, audit_t = st.tabs(
        ["Map", "Trends", "Localities", "Parcels", "Audit and downloads"]
    )
    with map_t:
        st.caption("Uses the Year, Measure, Minimum clean sales and Districts filters.")
        map_tab(tables, year, min_clean, districts, metric)
    with trends_t:
        trends_tab(tables, metric, districts, latest_full)
    with table_t:
        localities_tab(tables, districts, min_clean, query)
    with parcels_t:
        parcels_tab()
    with audit_t:
        st.caption("The filters above do not apply here.")
        audit_tab(tables)
        about_tab()
