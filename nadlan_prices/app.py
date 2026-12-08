"""Israel property prices: map, rankings, place explorer and the cost of an extra room.

Data: the public town and neighbourhood pages of nadlan.gov.il (average price and rent by number
of rooms), collected politely by crawl.py, plus the CBS price indices. Individual deals (price per
square metre, balcony, land) are not public, so none of that appears here. See the About tab.
"""

from __future__ import annotations

import pandas as pd
import pydeck as pdk
import streamlit as st

import cbs
import colors
import urban
from db import DEFAULT_PATH, Store

st.set_page_config(page_title="Israel property prices", page_icon="🏠", layout="wide")

ACCENT = "#4cc9b0"  # keep in step with primaryColor in .streamlit/config.toml
ROOM_LABELS = {"3": "3 rooms", "4": "4 rooms", "5": "5 rooms", "all": "All apartments"}
ISRAEL_VIEW = {"lat": 31.6, "lon": 35.0, "zoom": 7.0}

st.markdown(
    """<style>
    .block-container{padding-top:3.2rem;max-width:1500px}
    .legend{display:flex;height:10px;border-radius:5px;overflow:hidden;margin:.2rem 0 .1rem}
    .legend div{flex:1}
    .legend-labels{display:flex;justify-content:space-between;font-size:.75rem;color:#9c9c9c}
    </style>""",
    unsafe_allow_html=True,
)


@st.cache_resource
def store() -> Store:
    return Store()


@st.cache_data(ttl=300, show_spinner=False)
def places(kind: str, market: str, rooms: str, stamp: str) -> pd.DataFrame:
    return store().places_table(kind, market, rooms)


@st.cache_data(ttl=3600, show_spinner=False)
def urban_cities() -> tuple[pd.DataFrame, dict]:
    return urban.load()


@st.cache_data(ttl=3600, show_spinner=False)
def cbs_data() -> pd.DataFrame:
    return cbs.fetch(last=180)


def fmt_money(v: float | None, rent: bool = False) -> str:
    if v is None or pd.isna(v):
        return "n/a"
    return f"₪{v:,.0f}" if rent else (f"₪{v / 1e6:.2f}M" if v >= 1e6 else f"₪{v / 1e3:,.0f}K")


def fmt_pct(v: float | None) -> str:
    return "n/a" if v is None or pd.isna(v) else f"{v:+.1f}%"


def legend(values: pd.Series, diverging: bool, fmt) -> None:
    stops = colors.legend_stops(values, diverging)
    if not stops:
        return
    bar = "".join(f"<div style='background:{c}'></div>" for _, c in stops)
    labels = "".join(f"<span>{fmt(stops[i][0])}</span>" for i in (0, len(stops) // 2, len(stops) - 1))
    st.markdown(
        f"<div class='legend'>{bar}</div><div class='legend-labels'>{labels}</div>",
        unsafe_allow_html=True,
    )


def trend_chart(series: pd.DataFrame, own: str, rent: bool) -> None:
    if series.empty:
        st.caption("No history for this selection.")
        return
    st.line_chart(
        series.set_index("date")[["price", "country_price"]].rename(
            columns={"price": own, "country_price": "Israel average"}
        ),
        color=[ACCENT, "#7a7a7a"],
        height=300,
    )


db = store()
cover = db.coverage()
if not cover["settlements"]:
    st.title("Israel property prices")
    st.warning(
        f"No data yet. Run `python crawl.py` in the app folder (database: `{DEFAULT_PATH}`); "
        "it fetches the first pages within minutes and the full set in about three hours."
    )
    st.stop()
stamp = str(cover["last_fetched"])

st.title("Israel property prices")
st.caption(
    f"Average sale prices and rents by number of rooms, for {cover['settlements']} towns"
    + (f" and {cover['neighborhoods']} neighbourhoods" if cover["neighborhoods"] else "")
    + f". Source: Israel Tax Authority via nadlan.gov.il (data of {cover['data_version']}). "
    "Last 12 months' deals, not asking prices."
)
if cover["settlements"] < cover["settlements_known"] * 0.98 or (
    cover["neighborhoods_known"] and cover["neighborhoods"] < cover["neighborhoods_known"] * 0.98
):
    st.info(
        f"The collection is still running: {cover['settlements']}/{cover['settlements_known']} towns, "
        f"{cover['neighborhoods']}/{cover['neighborhoods_known']} neighbourhoods so far. "
        "Maps fill in as more arrive."
    )

with st.sidebar:
    st.header("What to show")
    market = st.radio("Market", ["buy", "rent"], format_func=lambda m: "Buying" if m == "buy" else "Renting",
                      horizontal=True)
    level = st.radio("Level", ["settlement", "neighborhood"],
                     format_func=lambda k: "Towns" if k == "settlement" else "Neighbourhoods",
                     horizontal=True)
    if level == "neighborhood" and not cover["neighborhoods"]:
        st.caption("Neighbourhood data has not been collected yet; showing towns.")
        level = "settlement"
    room_options = ["all", "3", "4", "5"] if not (level == "neighborhood" and market == "rent") else ["all"]
    rooms = st.selectbox("Apartment size", room_options, format_func=ROOM_LABELS.get)
    metrics = {"price": "Price" if market == "buy" else "Monthly rent", "change_pct": "Change over the last year",
               "vs_country": "Against the Israel average"}
    if market == "buy":
        metrics["yield"] = "Rental yield"
    metric = st.selectbox("Colour by", list(metrics), format_func=metrics.get)

rent = market == "rent"
df = places(level, market, rooms, stamp)
df = df[df["price"].notna()] if metric == "price" else df
map_df = df.dropna(subset=["lat", "lon"]).copy()


def metric_format(m: str):
    return {
        "price": lambda v: fmt_money(v, rent),
        "change_pct": fmt_pct,
        "vs_country": lambda v: f"×{v:.2f}",
        "yield": lambda v: f"{v:.1f}%",
    }[m]


tab_map, tab_rank, tab_place, tab_rooms, tab_cbs, tab_urban, tab_about = st.tabs(
    ["Map", "Rankings", "Place explorer", "Extra room cost", "National index (CBS)",
     "Urban renewal", "About the data"]
)

with tab_map:
    if map_df.empty:
        st.info("Nothing to map for this selection yet.")
    else:
        diverging = metric in ("change_pct",)
        if metric == "vs_country":
            map_df["vs_country"] = map_df["vs_country"] - 1  # colour around "same as Israel"
            diverging = True
        shown = map_df[metric]
        map_df["rgba"] = colors.scale(shown, diverging)
        f = metric_format(metric)
        map_df["value_text"] = [("n/a" if pd.isna(v) else f(v + 1 if metric == "vs_country" else v))
                                for v in shown]
        map_df["price_text"] = [fmt_money(v, rent) for v in map_df["price"]]
        radius = 2600 if level == "settlement" else 650
        deck = pdk.Deck(
            layers=[
                pdk.Layer(
                    "ScatterplotLayer", map_df, get_position="[lon, lat]", get_fill_color="rgba",
                    get_radius=radius, radius_min_pixels=3 if level == "settlement" else 2,
                    radius_max_pixels=22, pickable=True, stroked=False,
                )
            ],
            initial_view_state=pdk.ViewState(latitude=ISRAEL_VIEW["lat"], longitude=ISRAEL_VIEW["lon"],
                                             zoom=ISRAEL_VIEW["zoom"]),
            map_style=None,
            tooltip={"html": "<b>{label}</b><br/>" + metrics[metric] + ": {value_text}<br/>Price: {price_text}",
                     "style": {"backgroundColor": "#191919", "color": "#efefef"}},
        )
        left, right = st.columns([5, 1.3])
        with left:
            st.pydeck_chart(deck, height=640)
        with right:
            st.markdown(f"**{metrics[metric]}**, {ROOM_LABELS[rooms].lower()}")
            legend(shown, diverging, (lambda v: f"×{v + 1:.2f}") if metric == "vs_country" else f)
            st.caption(f"{len(map_df):,} places. Grey: no figure. Colours span the 5th–95th percentile.")
            st.metric("Median", f(df[metric].median()) if metric != "vs_country" else f"×{df[metric].median():.2f}")
            if df["price"].notna().any():
                st.caption(f"Highest price: {df.loc[df['price'].idxmax(), 'label']}")

with tab_rank:
    if df.empty:
        st.info("Nothing to rank yet.")
    else:
        query = st.text_input("Search by name", "", placeholder="e.g. Haifa, חיפה")
        table = df[df["label"].str.contains(query, case=False, na=False)] if query else df
        table = table.sort_values(metric, ascending=False, na_position="last")
        out = pd.DataFrame(
            {
                "Place": table["label"],
                "Price" if not rent else "Rent": table["price"],
                "Change 1y (%)": table["change_pct"],
                "Yield (%)": table["yield"],
                "× Israel avg": table["vs_country"],
            }
        )
        if rent:
            out = out.drop(columns=["Yield (%)"])
        st.dataframe(
            out, hide_index=True, height=560, use_container_width=True,
            column_config={
                ("Rent" if rent else "Price"): st.column_config.NumberColumn(format="₪%d"),
                "Change 1y (%)": st.column_config.NumberColumn(format="%.1f"),
                "Yield (%)": st.column_config.NumberColumn(format="%.1f"),
                "× Israel avg": st.column_config.NumberColumn(format="%.2f"),
            },
        )
        st.download_button("Download CSV", out.to_csv(index=False).encode("utf-8-sig"),
                           file_name=f"israel_{level}_{market}_{rooms}.csv", mime="text/csv")

with tab_place:
    if df.empty:
        st.info("No places yet.")
    else:
        names = df.sort_values("label")
        choice = st.selectbox("Place", names.index, format_func=lambda i: names.loc[i, "label"])
        row = names.loc[choice]
        pid = int(row["id"])
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Buy price" if not rent else "Monthly rent", fmt_money(row["price"], rent))
        c2.metric("Change, last year", fmt_pct(row["change_pct"]))
        idx = db.place_index(level, pid, "buy")
        c3.metric("Rental yield", "n/a" if idx["yield"] is None or pd.isna(idx["yield"]) else f"{idx['yield']:.1f}%")
        c4.metric("Against Israel", "n/a" if pd.isna(row["vs_country"]) else f"×{row['vs_country']:.2f}")
        for kind_market, title in (("buy", "Sale price"), ("rent", "Monthly rent")):
            st.subheader(title)
            s = db.series_table(level, pid, kind_market, rooms)
            trend_chart(s, row["label"], kind_market == "rent")
        siblings = db.rooms_table(level, pid, market)
        if not siblings.empty:
            st.subheader("By number of rooms")
            st.dataframe(
                pd.DataFrame({"Rooms": siblings["rooms"].map(ROOM_LABELS), "Average": siblings["last_year_avg"],
                              "Change 1y (%)": siblings["change_pct"]}),
                hide_index=True, use_container_width=True,
                column_config={"Average": st.column_config.NumberColumn(format="₪%d"),
                               "Change 1y (%)": st.column_config.NumberColumn(format="%.1f")},
            )

with tab_rooms:
    st.markdown(
        "**What an extra room costs, derived.** The tax authority publishes the average price for "
        "3, 4 and 5-room apartments in each place. The gap between 3 and 4 rooms (or 4 and 5) is "
        "what the market pays on average for the larger apartment. It also gets a bigger floor area "
        "and often a better building, so this is the price of *moving up a size*, not of one bedroom "
        "alone. It is not a price per square metre."
    )
    wide = {}
    for r in ("3", "4", "5"):
        t = places(level, market, r, stamp)
        wide[r] = t.set_index("id")["price"]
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
        st.subheader("Where the step up is biggest and smallest")
        view = gap.sort_values("step_34", ascending=False)
        cols = {"label": "Place", "p3": "3 rooms", "p4": "4 rooms", "p5": "5 rooms",
                "step_34": "3 → 4", "step_45": "4 → 5", "pct_34": "3 → 4 (%)"}
        show = view[list(cols)].rename(columns=cols)
        st.dataframe(show, hide_index=True, height=480, use_container_width=True,
                     column_config={k: st.column_config.NumberColumn(format="₪%d") for k in
                                    ("3 rooms", "4 rooms", "5 rooms", "3 → 4", "4 → 5")}
                     | {"3 → 4 (%)": st.column_config.NumberColumn(format="%.0f")})
        mapped = gap.dropna(subset=["lat", "lon"]).reset_index(drop=True)
        mapped["rgba"] = colors.scale(mapped["step_34"])
        mapped["text"] = [fmt_money(v, rent) for v in mapped["step_34"]]
        st.subheader("Map of the 3 → 4 room step")
        st.pydeck_chart(
            pdk.Deck(
                layers=[pdk.Layer("ScatterplotLayer", mapped, get_position="[lon, lat]", get_fill_color="rgba",
                                  get_radius=2600 if level == "settlement" else 650, radius_min_pixels=3,
                                  radius_max_pixels=22, pickable=True)],
                initial_view_state=pdk.ViewState(latitude=ISRAEL_VIEW["lat"], longitude=ISRAEL_VIEW["lon"],
                                                 zoom=ISRAEL_VIEW["zoom"]),
                map_style=None,
                tooltip={"html": "<b>{label}</b><br/>3 → 4 rooms: {text}",
                         "style": {"backgroundColor": "#191919", "color": "#efefef"}},
            ),
            height=520,
        )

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
        pivot = rebased.pivot(index="date", columns="region", values="rebased")
        st.line_chart(pivot, height=420)
        st.caption(f"Each line is 100 at {start:%b %Y}. Districts and the national index use different "
                   "bases, so they are compared from a common starting point.")
        last = index.sort_values("date").groupby("region").tail(1).set_index("region")
        st.dataframe(last[["date", "index", "month_pct"]].rename(
            columns={"date": "Latest month", "index": "Index", "month_pct": "Monthly change (%)"}),
            use_container_width=True)

with tab_urban:
    cities, meta = urban_cities()
    st.markdown(
        "**Urban renewal projects by city**: how many homes are in renewal projects, and how long "
        "approval takes. From mitar.co.il, which compiles the Planning Administration and the "
        "Government Urban Renewal Authority registries. Not an official publication."
    )
    towns = places("settlement", "buy", "all", stamp)
    joined = urban.join(towns, cities.rename(columns={"name": "city"}))
    matched = joined["units_pipeline"].notna().sum()
    st.caption(f"Matched to {matched} of {len(cities)} cities by name. Source: {meta['attribution']}, "
               f"generated {str(meta['generated_at'])[:10]}.")
    shown = cities.sort_values("units_pipeline", ascending=False)
    st.dataframe(
        pd.DataFrame({
            "City": shown["name"],
            "Homes in pipeline": shown["units_pipeline"],
            "Projects": shown["projects_total"],
            "Projects in execution": shown["projects_in_execution"],
            "Median days to approval": shown["median_deposit_to_approval_days"],
        }),
        hide_index=True, height=560, use_container_width=True,
        column_config={"Homes in pipeline": st.column_config.NumberColumn(format="%d")},
    )

with tab_about:
    st.markdown(
        f"""
### What this shows
For each town and neighbourhood, the **average price paid** (or rent) over the last 12 months,
split by 3, 4 and 5-room apartments, with the change from a year earlier, the rental yield, and
history by quarter. Collected from the public pages of nadlan.gov.il, the Israel Tax Authority's
real-estate site, with data dated {cover['data_version']}.

### What it does not show
- **Price per square metre, balcony size, land price, floor, building age.** These exist only in the
  individual deal records. The site serves those behind a bot check, so we do not collect them.
  Nothing here estimates them.
- **Asking prices.** These are reported deals.
- Places with few deals have noisy averages.

### The "extra room" figure
It is the difference between the 3-room and 4-room averages in the same place. It bundles the room,
the extra floor area, and a likely better building. A derived number, not a published one.

### How it was collected
One request at a time with the 5 second pause the site's robots.txt asks for, a User-Agent that says
what this is, no login and no bot check bypassed. Rebuild or refresh with `python crawl.py`.
The CBS indices come from api.cbs.gov.il.

Coverage: {cover['settlements']} towns with sale data, {cover['settlements_rent']} with rent,
{cover['neighborhoods']} neighbourhoods.
"""
    )
