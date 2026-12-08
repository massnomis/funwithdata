"""Israel property prices: a polygon map, rankings, town comparison, urban renewal, and more.

Data
- Average sale prices and rents by number of rooms, per town and neighbourhood: the public pages of
  nadlan.gov.il (Israel Tax Authority), collected politely by crawl.py.
- Municipality polygons: OpenStreetMap (ODbL), admin_level 8, simplified (sources/).
- Urban renewal by city: mitar.co.il (CC BY 4.0), sources/mitar_cities.json.
- Price indices: Central Bureau of Statistics.

Not available publicly: price per square metre, balcony, land. See the About tab.
"""

from __future__ import annotations

import pandas as pd
import pydeck as pdk
import streamlit as st

import cbs
import colors
import deals as dealmod
import geo
import lotteries
import sqlite3
from datetime import date as _date, timedelta as _td
import urban
from db import DEFAULT_PATH, Store

st.set_page_config(page_title="Israel property prices", page_icon="🏠", layout="wide")

ACCENT = "#4cc9b0"  # keep in step with primaryColor in .streamlit/config.toml
ROOM_LABELS = {"3": "3 rooms", "4": "4 rooms", "5": "5 rooms", "all": "All apartments"}
ISRAEL_VIEW = pdk.ViewState(latitude=31.6, longitude=35.0, zoom=7.2, pitch=0)
TOOLTIP_STYLE = {"backgroundColor": "#191919", "color": "#efefef", "fontSize": "13px"}
MAX_COMPARE = 4

st.markdown(
    """<style>
    .block-container{padding-top:3.2rem;max-width:1500px}
    .legend{display:flex;height:10px;border-radius:5px;overflow:hidden;margin:.2rem 0 .1rem}
    .legend div{flex:1}
    .legend-labels{display:flex;justify-content:space-between;font-size:.75rem;color:#9c9c9c}
    .legend-labels span{white-space:nowrap}
    </style>""",
    unsafe_allow_html=True,
)


# -- data ----------------------------------------------------------------------------------------


@st.cache_resource
def store() -> Store:
    return Store()


@st.cache_data(ttl=300, show_spinner=False)
def places(kind: str, market: str, rooms: str, stamp: str) -> pd.DataFrame:
    return store().places_table(kind, market, rooms)


@st.cache_data(ttl=3600, show_spinner=False)
def boundaries() -> dict:
    return geo.load()


@st.cache_data(ttl=3600, show_spinner=False)
def neighbourhood_boundaries() -> dict:
    return geo.load_neighbourhoods()


@st.cache_data(ttl=3600, show_spinner=False)
def urban_cities() -> tuple[pd.DataFrame, dict]:
    return urban.load()


@st.cache_data(ttl=3600, show_spinner=False)
def resale_deals(since: str, stamp: str) -> pd.DataFrame:
    conn = sqlite3.connect(DEFAULT_PATH)
    try:
        return dealmod.apartments(dealmod.load(conn, _date.fromisoformat(since)))
    finally:
        conn.close()


@st.cache_data(ttl=3600, show_spinner=False)
def deal_span() -> tuple[str | None, str | None, int]:
    conn = sqlite3.connect(DEFAULT_PATH)
    try:
        row = conn.execute("SELECT MIN(date), MAX(date), COUNT(*) FROM deals").fetchone()
        return row[0], row[1], row[2]
    except sqlite3.OperationalError:  # the table appears once the deals download has started
        return None, None, 0
    finally:
        conn.close()


@st.cache_data(ttl=86400, show_spinner=False)
def lottery_records() -> tuple[pd.DataFrame | None, str]:
    try:
        return lotteries.fetch(), ""
    except Exception as exc:  # data.gov.il down: the rest of the app still works
        return None, exc.__class__.__name__


@st.cache_data(ttl=3600, show_spinner=False)
def cbs_data() -> pd.DataFrame:
    return cbs.fetch(last=180)


@st.cache_data(ttl=300, show_spinner=False)
def history(kind: str, place_id: int, market: str, rooms: str, stamp: str) -> pd.DataFrame:
    return store().series_table(kind, place_id, market, rooms)


def with_urban(towns: pd.DataFrame) -> pd.DataFrame:
    """Towns with the mitar urban-renewal figures attached by name."""
    cities, _ = urban_cities()
    joined = urban.join(towns, cities.rename(columns={"name": "city"}))
    joined["median_days"] = joined["median_deposit_to_approval_days"]
    return joined.set_index(towns.index)


# -- formatting ----------------------------------------------------------------------------------


def fmt_money(v, rent: bool = False) -> str:
    if v is None or pd.isna(v):
        return "n/a"
    return f"₪{v:,.0f}" if rent else (f"₪{v / 1e6:.2f}M" if v >= 1e6 else f"₪{v / 1e3:,.0f}K")


def fmt_pct(v) -> str:
    return "n/a" if v is None or pd.isna(v) else f"{v:+.1f}%"


def fmt_ratio(v) -> str:
    return "n/a" if v is None or pd.isna(v) else f"×{v:.2f}"


def legend(values: pd.Series, diverging: bool, fmt) -> None:
    stops = colors.legend_stops(values, diverging)
    if not stops:
        return
    bar = "".join(f"<div style='background:{c}'></div>" for _, c in stops)
    picks = (0, len(stops) // 2, len(stops) - 1)
    labels = "".join(f"<span>{fmt(stops[i][0])}</span>" for i in picks)
    st.markdown(f"<div class='legend'>{bar}</div><div class='legend-labels'>{labels}</div>",
                unsafe_allow_html=True)


# -- metrics: one place for what can be coloured, sorted and shown ---------------------------------

METRICS = {
    "price": {"label": "Price", "rent_label": "Monthly rent", "diverging": False},
    "change_pct": {"label": "Change over the last year", "diverging": True},
    "vs_country": {"label": "Against the Israel average", "diverging": True},
    "yield": {"label": "Rental yield", "diverging": False},
    "units_pipeline": {"label": "Homes in urban renewal (mitar)", "diverging": False},
}


def metric_series(df: pd.DataFrame, metric: str, rent: bool) -> tuple[pd.Series, str]:
    """The values to colour by, and how to show one. ``vs_country`` is centred on 0 (= same)."""
    if metric == "vs_country":
        return df["vs_country"] - 1, "ratio"
    if metric == "units_pipeline":
        return df["units_pipeline"], "count"
    if metric == "price":
        return df["price"], "rent" if rent else "money"
    if metric == "yield":
        return df["yield"], "pct1"
    return df[metric], "pct"


def metric_label(key: str, rent: bool) -> str:
    if rent and key == "price":
        return METRICS[key]["rent_label"]
    return METRICS[key]["label"]


def show_value(v, kind: str) -> str:
    if v is None or pd.isna(v):
        return "n/a"
    return {
        "ratio": f"×{v + 1:.2f}",
        "count": f"{v:,.0f} homes",
        "rent": fmt_money(v, True),
        "money": fmt_money(v),
        "pct1": f"{v:.1f}%",
        "pct": fmt_pct(v),
    }[kind]


# -- sidebar ---------------------------------------------------------------------------------------

db = store()
cover = db.coverage()
if not cover["settlements"]:
    st.title("Israel property prices")
    st.warning(
        f"No data yet. Run `python crawl.py` in the app folder (database: `{DEFAULT_PATH}`). "
        "The first pages arrive within minutes; the full set takes about three hours."
    )
    st.stop()
stamp = str(cover["last_fetched"])

with st.sidebar:
    st.header("What to show")
    market = st.radio("Market", ["buy", "rent"], horizontal=True,
                      format_func=lambda m: "Buying" if m == "buy" else "Renting")
    level = st.radio("Level", ["settlement", "neighborhood"], horizontal=True,
                     format_func=lambda k: "Towns" if k == "settlement" else "Neighbourhoods")
    if level == "neighborhood" and not cover["neighborhoods"]:
        st.caption("Neighbourhood data is not collected yet; showing towns.")
        level = "settlement"
    rent = market == "rent"
    room_options = ["all"] if (level == "neighborhood" and rent) else ["all", "3", "4", "5"]
    rooms = st.selectbox("Apartment size", room_options, format_func=ROOM_LABELS.get)
    metric_keys = [k for k in METRICS if not (k == "yield" and rent)
                   and not (k == "units_pipeline" and level == "neighborhood")]
    # Neighbourhoods open on the green-red change view; towns keep the price view.
    default_metric = metric_keys.index("change_pct") if level == "neighborhood" and "change_pct" in metric_keys else 0
    metric = st.selectbox("Colour by", metric_keys, index=default_metric, key=f"metric_{level}",
                          format_func=lambda k: metric_label(k, rent))
    st.divider()
    st.caption(f"Data: {cover['settlements']} towns, {cover['neighborhoods']} neighbourhoods, "
               f"{cover['data_version'] or 'n/a'}.")

raw = places(level, market, rooms, stamp)
df = raw.copy()
if level == "settlement":
    df = with_urban(df)
else:
    for col in ("units_pipeline", "median_days", "projects_total", "url"):
        df[col] = None

# -- tabs ------------------------------------------------------------------------------------------

tab_map, tab_rank, tab_place, tab_compare, tab_rooms, tab_urban, tab_lot, tab_deals, tab_cbs, tab_about = st.tabs(
    ["Map", "Rankings", "Place explorer", "Compare towns", "Extra room cost",
     "Urban renewal", "Discounted lotteries", "Resale deals", "National index (CBS)", "About the data"]
)

# -- Map -------------------------------------------------------------------------------------------

with tab_map:
    shown_df = df[df["price"].notna()] if metric == "price" else df
    if shown_df.empty:
        st.info("Nothing to map for this selection yet.")
    else:
        values, kind = metric_series(shown_df, metric, rent)
        diverging = METRICS[metric]["diverging"]
        fmt = lambda v: show_value(v, kind)  # noqa: E731
        layers = []
        if level == "settlement":
            covered = geo.coverage(shown_df, boundaries())
            poly_fc = geo.choropleth(shown_df[covered], values[covered], boundaries(), diverging,
                                     lambda v: fmt(v), detail=None)
            layers.append(pdk.Layer(
                "GeoJsonLayer", poly_fc, filled=True, stroked=True, pickable=True,
                get_fill_color="properties.fill", get_line_color=[20, 20, 20, 220],
                line_width_min_pixels=0.6, auto_highlight=True, highlight_color=[255, 255, 255, 80],
            ))
            points = shown_df[~covered].dropna(subset=["lat", "lon"]).copy()
        else:
            nb_bnd = neighbourhood_boundaries()
            covered = geo.neighbourhood_coverage(shown_df, nb_bnd)
            poly_fc = geo.neighbourhood_choropleth(shown_df, values, nb_bnd, diverging, lambda v: fmt(v))
            if poly_fc["features"]:
                layers.append(pdk.Layer(
                    "GeoJsonLayer", poly_fc, filled=True, stroked=True, pickable=True,
                    get_fill_color="properties.fill", get_line_color=[20, 20, 20, 200],
                    line_width_min_pixels=0.4, auto_highlight=True, highlight_color=[255, 255, 255, 80],
                ))
            points = shown_df[~covered].dropna(subset=["lat", "lon"]).copy()
        if not points.empty:
            pv = values.reindex(points.index)
            points["rgba"] = colors.scale(pv, diverging)
            points["value_text"] = [fmt(v) for v in pv]
            points["price_text"] = [fmt_money(v, rent) for v in points["price"]]
            layers.append(pdk.Layer(
                "ScatterplotLayer", points, get_position="[lon, lat]", get_fill_color="rgba",
                get_radius=900 if level == "settlement" else 500, radius_min_pixels=3,
                radius_max_pixels=14, pickable=True, stroked=True, get_line_color=[20, 20, 20, 200],
                line_width_min_pixels=1,
            ))
        tooltip_html = ("<b>{properties.label}{label}</b><br/>" + METRICS[metric]["label"]
                        + ": {properties.value_text}{value_text}<br/>Price: {price_text}")
        deck = pdk.Deck(layers=layers, initial_view_state=ISRAEL_VIEW, map_style=None,
                        tooltip={"html": tooltip_html, "style": TOOLTIP_STYLE})
        left, right = st.columns([3, 1.5])
        with left:
            st.pydeck_chart(deck, height=660)
        with right:
            st.markdown(f"**{METRICS[metric]['rent_label' if rent and metric == 'price' else 'label']}**, "
                        f"{ROOM_LABELS[rooms].lower()}")
            legend(values, diverging, lambda v: fmt(v) if kind != "ratio" else f"×{v + 1:.2f}")
            if level == "settlement":
                n_poly = int(geo.coverage(shown_df, boundaries()).sum())
                n_unit = "municipalities"
            else:
                n_poly = len(geo.neighbourhood_matches(shown_df, neighbourhood_boundaries()))
                n_unit = "neighbourhoods"
            st.caption(f"{n_poly} {n_unit} drawn as polygons, {len(points)} places as points. "
                       "Grey: no figure. Colours span the 5th–95th percentile.")
            st.metric("Median", fmt(values.median()))
            ranked = shown_df.assign(v=values).dropna(subset=["v"]).sort_values("v", ascending=False)
            if not ranked.empty:
                st.markdown("**Top 5**")
                for _, r in ranked.head(5).iterrows():
                    st.markdown(f"{r['label']} — {fmt(r['v'])}")

# -- Rankings --------------------------------------------------------------------------------------

with tab_rank:
    if df.empty:
        st.info("Nothing to rank yet.")
    else:
        query = st.text_input("Search by name", "", placeholder="e.g. Haifa, חיפה", key="rank_q")
        table = df[df["label"].str.contains(query, case=False, na=False)] if query else df
        only_urban = st.checkbox("Only towns with urban-renewal figures", value=False,
                                 disabled=level != "settlement")
        if only_urban and level == "settlement":
            table = table[table["units_pipeline"].notna()]
        table = table.sort_values(metric, ascending=False, na_position="last")
        out = pd.DataFrame({
            "Place": table["label"],
            "Price" if not rent else "Rent": table["price"],
            "Change 1y (%)": table["change_pct"],
            "Yield (%)": table["yield"],
            "× Israel avg": table["vs_country"],
            "Homes in renewal": table["units_pipeline"],
        })
        if table["price_as_of"].notna().any():
            out["Price from"] = table["price_as_of"]  # last known month, for places with no recent sales
        if rent:
            out = out.drop(columns=["Yield (%)"])
        st.dataframe(
            out, hide_index=True, height=520, width="stretch",
            column_config={
                ("Rent" if rent else "Price"): st.column_config.NumberColumn(format="₪%d"),
                "Change 1y (%)": st.column_config.NumberColumn(format="%.1f"),
                "Yield (%)": st.column_config.NumberColumn(format="%.1f"),
                "× Israel avg": st.column_config.NumberColumn(format="%.2f"),
                "Homes in renewal": st.column_config.NumberColumn(format="%d"),
            },
        )
        st.download_button("Download CSV", out.to_csv(index=False).encode("utf-8-sig"),
                           file_name=f"israel_{level}_{market}_{rooms}.csv", mime="text/csv")
        if level == "settlement":
            movers = df.dropna(subset=["change_pct"])
            if not movers.empty:
                up, down = st.columns(2)
                with up:
                    st.subheader("Biggest rises")
                    st.dataframe(movers.nlargest(8, "change_pct")[["label", "change_pct"]].rename(
                        columns={"label": "Place", "change_pct": "Change 1y (%)"}),
                        hide_index=True, width="stretch")
                with down:
                    st.subheader("Biggest falls")
                    st.dataframe(movers.nsmallest(8, "change_pct")[["label", "change_pct"]].rename(
                        columns={"label": "Place", "change_pct": "Change 1y (%)"}),
                        hide_index=True, width="stretch")

# -- Place explorer --------------------------------------------------------------------------------

with tab_place:
    if df.empty:
        st.info("No places yet.")
    else:
        names = df.sort_values("label")
        # Keyed by level: a choice made under Towns must not carry over to Neighbourhoods.
        # Open on the first place that has a price at this size, not on an empty one.
        priced = names["price"].notna().to_numpy()
        choice = st.selectbox("Place", names.index, format_func=lambda i, n=names: n.loc[i, "label"],
                              index=int(priced.argmax()) if priced.any() else 0, key=f"place_{level}")
        row = names.loc[choice]
        pid = int(row["id"])
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Monthly rent" if rent else "Buy price", fmt_money(row["price"], rent))
        c2.metric("Change, last year", fmt_pct(row["change_pct"]))
        idx = db.place_index(level, pid, "buy")
        c3.metric("Rental yield", "n/a" if idx["yield"] is None or pd.isna(idx["yield"]) else f"{idx['yield']:.1f}%")
        c4.metric("Against Israel", fmt_ratio(row["vs_country"]))
        if pd.notna(row["price_as_of"]):
            when = pd.to_datetime(row["price_as_of"] + "-01").strftime("%B %Y")
            st.caption(f"No sales in the last year for {row['label']} at this size. The price shown is the "
                       f"last known one, from {when}, so there is no change over the last year.")
        elif pd.isna(row["price"]):
            st.caption(f"No {'rent' if rent else 'sale'} figures for {row['label']} at this size in the "
                       "source data, so the charts below show only the Israel average.")
        if level == "settlement" and pd.notna(row["units_pipeline"]):
            st.info(
                f"Urban renewal (mitar): {row['units_pipeline']:,.0f} homes in the pipeline, "
                f"{row['projects_total']:,.0f} projects, median "
                f"{row['median_days']:,.0f} days from deposit to approval." if pd.notna(row["median_days"])
                else f"Urban renewal (mitar): {row['units_pipeline']:,.0f} homes in the pipeline."
            )
        for kind_market, title in (("buy", "Sale price"), ("rent", "Monthly rent")):
            st.subheader(title)
            s = history(level, pid, kind_market, rooms, stamp)
            if s.empty:
                st.caption("No history for this selection.")
            else:
                st.line_chart(s.set_index("date")[["price", "country_price"]].rename(
                    columns={"price": row["label"], "country_price": "Israel average"}),
                    color=[ACCENT, "#7a7a7a"], height=300)
        siblings = db.rooms_table(level, pid, market)
        if not siblings.empty:
            st.subheader("By number of rooms")
            st.dataframe(
                pd.DataFrame({"Rooms": siblings["rooms"].map(ROOM_LABELS),
                              "Average": siblings["last_year_avg"], "Change 1y (%)": siblings["change_pct"]}),
                hide_index=True, width="stretch",
                column_config={"Average": st.column_config.NumberColumn(format="₪%d"),
                               "Change 1y (%)": st.column_config.NumberColumn(format="%.1f")},
            )

# -- Compare ---------------------------------------------------------------------------------------

with tab_compare:
    towns = df[df["label"].notna()] if level == "settlement" else df
    if towns.empty:
        st.info("No towns yet.")
    else:
        options = towns.sort_values("label")
        picked = st.multiselect(f"Up to {MAX_COMPARE} towns", options.index.tolist(),
                                default=options.index.tolist()[:2],
                                format_func=lambda i, o=options: o.loc[i, "label"], max_selections=MAX_COMPARE)
        if picked:
            sel = options.loc[picked]
            table = pd.DataFrame({
                "Town": sel["label"],
                "Price" if not rent else "Rent": sel["price"],
                "Change 1y (%)": sel["change_pct"],
                "× Israel avg": sel["vs_country"],
                "Yield (%)": sel["yield"] if not rent else None,
                "Homes in renewal": sel["units_pipeline"],
                "Days to approval": sel["median_days"],
            }).set_index("Town")
            st.dataframe(table, width="stretch", column_config={
                ("Rent" if rent else "Price"): st.column_config.NumberColumn(format="₪%d"),
                "Change 1y (%)": st.column_config.NumberColumn(format="%.1f"),
                "× Israel avg": st.column_config.NumberColumn(format="%.2f"),
                "Yield (%)": st.column_config.NumberColumn(format="%.1f"),
                "Homes in renewal": st.column_config.NumberColumn(format="%d"),
                "Days to approval": st.column_config.NumberColumn(format="%d"),
            })
            frames = []
            for i in picked:
                h = history(level, int(options.loc[i, "id"]), market, rooms, stamp)
                if not h.empty:
                    frames.append(h.set_index("date")["price"].rename(options.loc[i, "label"]))
            if frames:
                st.subheader("Price history")
                st.line_chart(pd.concat(frames, axis=1), height=340)
            st.caption("Compare the same room count in each town. Renewal figures are a separate registry.")

# -- Extra room ------------------------------------------------------------------------------------

with tab_rooms:
    st.markdown(
        "**What an extra room costs, derived.** The tax authority publishes the average price for 3, 4 "
        "and 5-room apartments in each place. The gap between 3 and 4 rooms (or 4 and 5) is what the "
        "market pays on average for the larger apartment. It also gets more floor area and often a "
        "better building, so this is the price of *moving up a size*, not of one bedroom alone. It is "
        "not a price per square metre."
    )
    wide = {r: places(level, market, r, stamp).set_index("id")["price"] for r in ("3", "4", "5")}
    base = places(level, market, "all", stamp).set_index("id")[["label", "lat", "lon"]]
    gap = base.join(pd.DataFrame(wide).add_prefix("p"))
    gap["step_34"] = gap["p4"] - gap["p3"]
    gap["step_45"] = gap["p5"] - gap["p4"]
    gap["pct_34"] = gap["step_34"] / gap["p3"] * 100
    gap = gap.dropna(subset=["step_34"])
    if gap.empty:
        st.info("Not enough places with both 3 and 4-room figures yet.")
    else:
        a, b, c = st.columns(3)
        a.metric("Median 3 → 4 rooms", fmt_money(gap["step_34"].median(), rent))
        b.metric("Median 4 → 5 rooms", fmt_money(gap["step_45"].median(), rent))
        c.metric("Median 3 → 4 rooms, %", f"{gap['pct_34'].median():.0f}%")
        cols = {"label": "Place", "p3": "3 rooms", "p4": "4 rooms", "p5": "5 rooms",
                "step_34": "3 → 4", "step_45": "4 → 5", "pct_34": "3 → 4 (%)"}
        st.dataframe(
            gap.sort_values("step_34", ascending=False)[list(cols)].rename(columns=cols),
            hide_index=True, height=460, width="stretch",
            column_config={k: st.column_config.NumberColumn(format="₪%d")
                           for k in ("3 rooms", "4 rooms", "5 rooms", "3 → 4", "4 → 5")}
            | {"3 → 4 (%)": st.column_config.NumberColumn(format="%.0f")},
        )

# -- Urban renewal ---------------------------------------------------------------------------------

with tab_urban:
    cities, meta = urban_cities()
    st.markdown(
        "**Urban renewal projects by city**: homes in renewal projects, and how long approval takes. "
        "From mitar.co.il, which compiles the Planning Administration and the Government Urban Renewal "
        "Authority registries. Not an official publication."
    )
    towns_all = places("settlement", "buy", "all", stamp)
    matched = urban.join(towns_all, cities.rename(columns={"name": "city"}))["units_pipeline"].notna().sum()
    st.caption(f"Matched to {matched} of {len(cities)} cities by name. Source: {meta['attribution']}, "
               f"generated {str(meta['generated_at'])[:10]}.")
    shown = cities.sort_values("units_pipeline", ascending=False)
    top = shown.head(15).set_index("name")["units_pipeline"]
    st.bar_chart(top, color=ACCENT, height=340)
    st.dataframe(
        pd.DataFrame({
            "City": shown["name"],
            "Homes in pipeline": shown["units_pipeline"],
            "Projects": shown["projects_total"],
            "Projects in execution": shown["projects_in_execution"],
            "Median days to approval": shown["median_deposit_to_approval_days"],
        }),
        hide_index=True, height=460, width="stretch",
        column_config={"Homes in pipeline": st.column_config.NumberColumn(format="%d")},
    )

# -- Discounted lotteries --------------------------------------------------------------------------

with tab_lot:
    st.markdown(
        "**Discounted new-build homes (Mechir LaMishtaken), by lottery.** The Housing Ministry publishes "
        "the price per square metre for each subsidised lottery on data.gov.il. These are new homes sold "
        "at a discount, **not resale prices**, so they are not comparable with the figures on the other tabs."
    )
    recs, err = lottery_records()
    if recs is None:
        st.warning(f"data.gov.il is not reachable right now ({err}). Try again later.")
    else:
        lot = lotteries.by_town(recs)
        all_lots = recs.drop_duplicates("LotteryId")
        a, b, c, d = st.columns(4)
        a.metric("Lotteries", f"{len(all_lots):,}")
        b.metric("Towns", f"{len(lot):,}")
        c.metric("Homes offered", f"{int(lot['units'].sum()):,}")
        d.metric("Median ₪ per m² (all)", f"₪{recs['price_m2'].median():,.0f}")
        towns_lot = lot.copy()
        place_rows = places("settlement", "buy", "all", stamp)[["id", "label", "settlement_name", "lat", "lon"]]
        place_rows = place_rows.assign(key=place_rows["settlement_name"].map(urban.normalize))
        linked = towns_lot.merge(place_rows.drop_duplicates("key"), on="key", how="left")
        linked = linked.set_index(towns_lot.index)
        linked["id"] = linked["id"].fillna(-1)
        linked["label"] = linked["label"].fillna(linked["town"])
        linked["settlement_name"] = linked["town"]
        linked["price"] = linked["median_price_m2"]
        map_towns = linked.dropna(subset=["lat", "lon"])
        values = map_towns["median_price_m2"]
        if map_towns.empty:
            st.info("No lottery towns could be placed on the map.")
        else:
            boundary = boundaries()
            covered = geo.coverage(map_towns, boundary)
            fc = geo.choropleth(map_towns[covered], values[covered], boundary, False,
                                lambda v: f"₪{v:,.0f} per m² (median)")
            pts = map_towns[~covered].copy()
            pts["rgba"] = colors.scale(pts["median_price_m2"])
            pts["text"] = [f"₪{v:,.0f}/m²" for v in pts["median_price_m2"]]
            deck = pdk.Deck(
                layers=[
                    pdk.Layer("GeoJsonLayer", fc, filled=True, stroked=True, pickable=True,
                              get_fill_color="properties.fill", get_line_color=[20, 20, 20, 220],
                              line_width_min_pixels=0.6, auto_highlight=True),
                    pdk.Layer("ScatterplotLayer", pts, get_position="[lon, lat]", get_fill_color="rgba",
                              get_radius=900, radius_min_pixels=3, radius_max_pixels=14, pickable=True,
                              get_line_color=[20, 20, 20, 200], line_width_min_pixels=1),
                ],
                initial_view_state=ISRAEL_VIEW, map_style=None,
                tooltip={"html": "<b>{properties.label}{label}</b><br/>{properties.value_text}{text}",
                         "style": TOOLTIP_STYLE},
            )
            left, right = st.columns([3, 1.5])
            with left:
                st.pydeck_chart(deck, height=600)
            with right:
                st.markdown("**Median ₪ per m²**")
                legend(values, False, lambda v: f"₪{v / 1e3:,.0f}K")
                st.caption(f"{int(covered.sum())} towns drawn as polygons, {len(pts)} as points. "
                           "Only the towns in the lottery list are shaded.")
        st.subheader("Towns")
        query = st.text_input("Search towns", "", key="lot_q")
        view = lot[lot["town"].str.contains(query, case=False, na=False)] if query else lot
        table = pd.DataFrame({
            "Town": view["town"],
            "Median ₪ per m²": view["median_price_m2"],
            "Lowest": view["min_price_m2"],
            "Highest": view["max_price_m2"],
            "Lotteries": view["lotteries"],
            "Homes offered": view["units"],
            "Applicants per home": view["demand"],
            "Latest lottery": view["latest"].dt.date,
        })
        st.dataframe(table, hide_index=True, height=420, width="stretch", column_config={
            "Median ₪ per m²": st.column_config.NumberColumn(format="₪%d"),
            "Lowest": st.column_config.NumberColumn(format="₪%d"),
            "Highest": st.column_config.NumberColumn(format="₪%d"),
            "Applicants per home": st.column_config.NumberColumn(format="%.0f"),
            "Homes offered": st.column_config.NumberColumn(format="%d"),
        })
        st.download_button("Download CSV", table.to_csv(index=False).encode("utf-8-sig"),
                           file_name="discounted_lotteries_by_town.csv", mime="text/csv")
        if not lot.empty:
            pick = st.selectbox("Projects in", lot["town"].tolist())
            st.dataframe(lotteries.projects(recs, pick), hide_index=True, width="stretch", column_config={
                "price_m2": st.column_config.NumberColumn("₪ per m²", format="₪%d"),
                "units": st.column_config.NumberColumn("Homes", format="%d"),
                "subscribers": st.column_config.NumberColumn("Applicants", format="%d"),
                "date": st.column_config.DatetimeColumn("Lottery date", format="YYYY-MM-DD"),
            })

# -- Resale deals ----------------------------------------------------------------------------------

with tab_deals:
    first, last, n_deals = deal_span()
    st.markdown(
        "**Resale deals, from the Tax Authority** (via over.org.il). Each row is a sale as declared to the "
        "Tax Authority. The figures are medians, and a row can be a whole building."
    )
    if not n_deals:
        st.info("The deals table is still empty. The download runs in the background; check back later.")
    else:
        st.caption(f"{n_deals:,} deals loaded, from {first} to {last}. Apartments and houses only.")
        c1, c2, c3 = st.columns(3)
        period = c1.selectbox("Period", [12, 24, 36, 60], index=0, format_func=lambda m: f"Last {m} months")
        rooms_pick = c2.selectbox("Rooms", ["All", "2", "3", "4", "5+"])
        min_deals = c3.number_input("Fewest deals to show a place", 1, 100, 5)
        since = (_date.fromisoformat(last) - _td(days=period * 30)).isoformat()
        d_all = resale_deals(since, str(n_deals))
        d = d_all
        if rooms_pick != "All":
            d = d[d["rooms"] >= 5] if rooms_pick == "5+" else d[d["rooms"] == float(rooms_pick)]
        if d.empty:
            st.info("No deals match these filters.")
        else:
            places_df = dealmod.by_place(d)
            places_df = places_df[places_df["deals"] >= min_deals]
            kpi = st.columns(4)
            kpi[0].metric("Deals in view", f"{len(d):,}")
            kpi[1].metric("Places", f"{len(places_df):,}")
            kpi[2].metric("Median ₪ per m²", f"₪{d['ppm'].median():,.0f}")
            kpi[3].metric("Median price", fmt_money(d["amount"].median()))

            map_tab, rank_tab, trend_tab, recent_tab = st.tabs(["Map", "Places", "Trend", "Recent deals"])
            with map_tab:
                bnd = boundaries()
                if places_df.empty:
                    st.info("No place has enough deals yet. Lower the threshold.")
                else:
                    towns = places_df.rename(columns={"settlement": "settlement_name"}).copy()
                    towns["id"] = range(len(towns))
                    towns["label"] = towns["settlement_name"]
                    towns["price"] = towns["median_ppm"]
                    towns = towns.set_index(towns.index)
                    covered = geo.coverage(towns, bnd)
                    vals = towns["median_ppm"]
                    fc = geo.choropleth(towns[covered], vals[covered], bnd, False,
                                        lambda v: f"₪{v:,.0f} per m² (median)")
                    layers = [pdk.Layer("GeoJsonLayer", fc, filled=True, stroked=True, pickable=True,
                                        get_fill_color="properties.fill", get_line_color=[20, 20, 20, 220],
                                        line_width_min_pixels=0.6, auto_highlight=True)]
                    st.pydeck_chart(pdk.Deck(layers=layers, initial_view_state=ISRAEL_VIEW, map_style=None,
                                             tooltip={"html": "<b>{properties.label}</b><br/>{properties.value_text}",
                                                      "style": TOOLTIP_STYLE}),
                                    height=600)
                    left, right = st.columns([3, 1.2])
                    with left:
                        st.caption(f"{int(covered.sum())} places with a municipal boundary are shaded. "
                                   f"The other {int((~covered).sum())} places appear in the Places tab.")
                    with right:
                        legend(vals[covered], False, lambda v: f"₪{v / 1e3:,.0f}K")
            with rank_tab:
                q = st.text_input("Search places", "", key="deal_q")
                table = places_df[places_df["settlement"].str.contains(q, case=False, na=False)] if q else places_df
                out = table.rename(columns={
                    "settlement": "Place", "deals": "Deals", "median_amount": "Median price",
                    "median_ppm": "Median ₪ per m²", "median_area": "Median m²",
                    "median_rooms": "Median rooms", "latest": "Latest deal"})
                st.dataframe(out.drop(columns=["key"]), hide_index=True, height=520, width="stretch",
                             column_config={
                                 "Median price": st.column_config.NumberColumn(format="₪%d"),
                                 "Median ₪ per m²": st.column_config.NumberColumn(format="₪%d"),
                                 "Median m²": st.column_config.NumberColumn(format="%.0f"),
                                 "Median rooms": st.column_config.NumberColumn(format="%.1f"),
                                 "Latest deal": st.column_config.DateColumn(format="YYYY-MM-DD"),
                             })
                st.download_button("Download CSV", out.drop(columns=["key"]).to_csv(index=False).encode("utf-8-sig"),
                                   file_name="resale_deals_by_place.csv", mime="text/csv")
            with trend_tab:
                if places_df.empty:
                    st.info("Nothing to show.")
                else:
                    names = places_df.sort_values("settlement")
                    pick = st.selectbox("Place", names["key"].tolist(),
                                        format_func=lambda k, n=names: n.loc[n["key"] == k, "settlement"].iloc[0])
                    qd = dealmod.quarterly(d, pick)
                    if qd.empty:
                        st.info("No deals here in this period.")
                    else:
                        st.line_chart(qd.set_index("quarter")[["median_ppm"]].rename(
                            columns={"median_ppm": "Median ₪ per m²"}), color=[ACCENT], height=300)
                        st.bar_chart(qd.set_index("quarter")[["deals"]].rename(columns={"deals": "Deals"}),
                                     color="#7a7a7a", height=160)
            with recent_tab:
                if places_df.empty:
                    st.info("Nothing to show.")
                else:
                    names = places_df.sort_values("settlement")
                    pick2 = st.selectbox("Place", names["key"].tolist(), key="recent_pick",
                                         format_func=lambda k, n=names: n.loc[n["key"] == k, "settlement"].iloc[0])
                    rec = d[d["key"] == pick2].sort_values("date", ascending=False).head(300)
                    st.dataframe(pd.DataFrame({
                        "Date": rec["date"].dt.date, "Price": rec["amount"], "Area m²": rec["area_sqm"],
                        "Rooms": rec["rooms"], "₪ per m²": rec["ppm"], "Built": rec["year_built"],
                        "Type": rec["nature"], "Address": rec["addresses"].fillna(""),
                    }), hide_index=True, height=480, width="stretch", column_config={
                        "Price": st.column_config.NumberColumn(format="₪%d"),
                        "₪ per m²": st.column_config.NumberColumn(format="₪%d"),
                        "Area m²": st.column_config.NumberColumn(format="%.0f"),
                        "Rooms": st.column_config.NumberColumn(format="%.1f"),
                    })

# -- CBS -------------------------------------------------------------------------------------------

with tab_cbs:
    st.markdown("Official CBS **price index of dwellings** by district: how prices have moved, not what they are.")
    try:
        index = cbs_data()
    except Exception as exc:  # network down: the rest of the app still works
        st.warning(f"The CBS service is not reachable right now ({exc.__class__.__name__}).")
    else:
        years = st.slider("Years back", 1, 15, 5)
        start = index["date"].max() - pd.DateOffset(years=years)
        rebased = cbs.rebase(index, start)
        st.line_chart(rebased.pivot(index="date", columns="region", values="rebased"), height=420)
        st.caption(f"Each line is 100 at {start:%b %Y}. Districts and the national index use different "
                   "bases, so they are compared from a common starting point.")
        last = index.sort_values("date").groupby("region").tail(1).set_index("region")
        st.dataframe(last[["date", "index", "month_pct"]].rename(
            columns={"date": "Latest month", "index": "Index", "month_pct": "Monthly change (%)"}),
            width="stretch")

# -- About -----------------------------------------------------------------------------------------

with tab_about:
    st.markdown(
        f"""
### What this shows
For each town and neighbourhood: the **average price paid** (or rent) over the last 12 months, split by
3, 4 and 5-room apartments, the change from a year earlier, rental yield, and quarterly history. Data:
the public pages of nadlan.gov.il (Israel Tax Authority), dated {cover['data_version'] or 'n/a'}.

Towns with a municipal boundary are drawn as polygons; the rest are points.

### Other sources
- **Municipality polygons:** OpenStreetMap contributors, admin_level 8 boundaries, from the Geofabrik
  extract of Israel and Palestine (ODbL). Simplified for the map. Some West Bank boundaries are contested.
- **Neighbourhood polygons:** Israel Mapping Center (המרכז למיפוי ישראל), via the over.org.il layer
  "שכונות — המרכז למיפוי ישראל" (2,988 polygons). The source says the layer is for information
  only and is not a valid legal reference. Matched to nadlan neighbourhoods by town and name; about
  61% of nadlan neighbourhoods match, the rest show as points.
- **Urban renewal:** mitar.co.il, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Not an official
  publication. Matched to towns by name, so some towns show no figure.
- **Price indices:** Central Bureau of Statistics, api.cbs.gov.il.

### Resale deals
Tax Authority deal records, as published on over.org.il (dataset fd06f5ae), read through its public API and
stored locally. Its caveats, which apply here too: the records are keyed by block and parcel, not by
sub-parcel. Addresses come from linking to Nadlan LaAm, so many parcels, mostly outside big cities, have no
address. About 17% of deals have no settlement code, so places are matched by name. The deal value is the
amount declared to the Tax Authority, not a verified market price, and one row can be a whole building.
Price per m² is the published normalised figure: area × the share sold.

### Discounted lotteries
Ministry of Construction and Housing, "נתונים תקופתיים - תכנית דירה בהנחה" on data.gov.il, read through the
official datastore API. These are subsidised new-build homes sold by lottery. Their per-m² price is the one
the Ministry publishes. They are not resale prices, and they are not comparable with the other tabs.

### What it does not show
- **Resale price per square metre, balcony size, land price, floor, building age.** These exist only in
  the individual deal records. (The discounted-lottery tab shows the Ministry's price per m² for new subsidised homes only.) The site serves those behind a bot check, so they are not collected, and
  nothing here estimates them. The GovMap deal endpoints also now require a reCAPTCHA token.
- **Asking prices.** These are reported deals.
- Places with few deals have noisy averages.

### The "extra room" figure
The difference between the 3-room and 4-room averages in the same place. It bundles the room, the extra
floor area, and a likely better building. A derived number, not a published one.

### How it was collected
One request at a time with the 5-second pause the site's robots.txt asks for, a User-Agent that says what
this is, and no login or bot check bypassed. Refresh with `python crawl.py`.

Coverage: {cover['settlements']} towns with sale data, {cover['settlements_rent']} with rent,
{cover['neighborhoods']} neighbourhoods.
"""
    )
