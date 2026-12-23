"""Israel Property Prices: a polygon map, rankings, town comparison, urban renewal, and more.

Data
- Average sale prices and rents by number of rooms, per town and neighbourhood: the public pages of
  nadlan.gov.il (Israel Tax Authority), collected politely by crawl.py.
- Municipality polygons: OpenStreetMap (ODbL), admin_level 8, simplified (sources/).
- Urban renewal by city: mitar.co.il (CC BY 4.0), sources/mitar_cities.json.
- Price indices: Central Bureau of Statistics.
- Long-run history since 1998: aggregates of the full Tax Authority deal archive (longrun.py, history_data/).
- English town names: sources/locality_names_en.json (see build_names.py).
- English neighbourhood names: sources/neighbourhood_names_en.json, from OpenStreetMap name:en (ODbL;
  see build_neighbourhood_names.py). Hebrew only where OpenStreetMap has no English name.

Not available publicly: price per square metre, balcony, land. See the About tab.
"""

from __future__ import annotations

import html
import sqlite3
from datetime import date as _date

import cbs
import colors
import deals as dealmod
import geo
import hoods
import longrun
import lookup as property_lookup
import lotteries
import pandas as pd
import present as pr
import pro
import pydeck as pdk
import quality
import sales_breakdown
import site_polish
import streamlit as st
import street_ranks
import tenders
import urban
from db import Store, default_path
from urban import normalize

st.set_page_config(page_title="Israel Property Prices", page_icon="🏠", layout="wide")
site_polish.apply(
    site_polish.Preview(
        title="Israel Property Prices",
        description="Home prices across Israel: map, town rankings, rents, resale deals, "
        "history since 1998, urban renewal and discounted-lottery homes.",
        url="https://nadlan.ziondata.link",
    )
)

ACCENT = "#4cc9b0"  # keep in step with primaryColor in .streamlit/config.toml
ROOM_LABELS = {"3": "3 rooms", "4": "4 rooms", "5": "5 rooms", "all": "All apartments"}
ISRAEL_VIEW = pdk.ViewState(latitude=31.6, longitude=35.0, zoom=7.2, pitch=0)
MAX_COMPARE = 4

st.markdown(
    """<style>
    .block-container{padding-top:3.2rem;max-width:1500px}
    .legend{display:flex;height:10px;border-radius:5px;overflow:hidden;margin:.2rem 0 .1rem}
    .legend div{flex:1}
    .legend-labels{display:flex;justify-content:space-between;font-size:.75rem;color:#9c9c9c}
    .legend-labels span{white-space:nowrap}
    .lede{color:#b5b5b5;font-size:1rem;margin:-.4rem 0 1rem}
    .lookup{margin:0 0 .8rem;color:#efefef}
    .place-name{white-space:nowrap}
    h1{padding-bottom:.4rem}
    @media (max-width: 640px){
      [data-testid="stDeckGlJsonChart"]{height:70vw !important;min-height:280px;max-height:480px}
    }
    /* Streamlit leaves the map's tooltip layer in the page flow, so tooltips land a map-height too high
       (off screen). Pinning the layer over the map puts them next to the pointer. */
    .deck-widget-container{position:absolute !important;inset:0;width:100%;height:100%;pointer-events:none}
    [data-testid='stDeckGlJsonChart'] div{overflow:visible !important}
    </style>""",
    unsafe_allow_html=True,
)
# The map's hover box always opens to the right of the pointer and is cut off at the window's edge;
# move it to the left of the pointer when it would leave the map. CSS alone cannot tell where it is.
st.html(
    """<script>
    if (!window.nadlanTipFlip) {
      window.nadlanTipFlip = true;
      document.addEventListener("mousemove", () => requestAnimationFrame(() => {
        document.querySelectorAll(".deck-tooltip").forEach(tip => {
          const map = tip.closest('[data-testid="stDeckGlJsonChart"]');
          const at = /translate\\((-?[\\d.]+)px/.exec(tip.style.transform);
          if (!map || !at || !tip.offsetWidth) return;
          const x = Number(at[1]), box = map.getBoundingClientRect();
          const over = box.left + x + tip.offsetWidth > box.right && x > tip.offsetWidth;
          tip.style.translate = over ? `-${tip.offsetWidth}px 0` : "none";
        });
      }), true);
    }
    </script>""",
    unsafe_allow_javascript=True,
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
def town_trust(name: str) -> dict:
    """Trust figures for a town. The deals spell some towns differently, so names are matched
    without spaces and punctuation."""
    base = sales_breakdown.base_deals(sales_breakdown._stamp())
    for town in base["settlement"].dropna().unique():
        if normalize(town) == normalize(name):
            return quality.town_trust(base, town)
    return {}


@st.cache_data(ttl=3600, show_spinner=False)
def resale_deals(since: str, stamp: str) -> pd.DataFrame:
    conn = sqlite3.connect(default_path())
    try:
        return dealmod.apartments(dealmod.load(conn, _date.fromisoformat(since)))
    finally:
        conn.close()


@st.cache_data(ttl=3600, show_spinner=False)
def deal_span(stamp: str) -> tuple[str | None, str | None, int]:
    conn = sqlite3.connect(default_path())
    try:
        row = conn.execute(
            f"SELECT MIN(date), MAX(date), COUNT(*) FROM {dealmod.sales_table(conn)} "
            "WHERE portion_fraction IS NULL OR (portion_fraction >= 0.99 AND portion_fraction <= 1.01)"
        ).fetchone()
        return row[0], row[1], row[2]
    except sqlite3.OperationalError:  # the table appears once the deals download has started
        return None, None, 0
    finally:
        conn.close()


@st.cache_data(ttl=3600, show_spinner=False)
def raw_count(stamp: str) -> int:
    conn = sqlite3.connect(default_path())
    try:
        return dealmod.raw_rows(conn)
    except sqlite3.OperationalError:
        return 0
    finally:
        conn.close()


@st.cache_data(ttl=3600, show_spinner=False)
def deal_counts(stamp: str) -> tuple[dict, str | None]:
    conn = sqlite3.connect(default_path())
    try:
        return dealmod.counts_last_year(conn)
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


def price_by_id(level: str, market: str, rooms: str, stamp: str) -> pd.Series:
    """Price per place id at one size (empty when that size does not exist for this level and market)."""
    t = places(level, market, rooms, stamp)
    if t.empty:
        return pd.Series(dtype="float64")
    return t.drop_duplicates("id").set_index("id")["price"]


# -- formatting ----------------------------------------------------------------------------------

fmt_money, fmt_pct, fmt_ratio = pr.money, pr.pct, pr.ratio


def legend(values: pd.Series, diverging: bool, fmt) -> None:
    stops = colors.legend_stops(values, diverging)
    if not stops:
        return
    bar = "".join(f"<div style='background:{c}'></div>" for _, c in stops)
    picks = (0, len(stops) // 2, len(stops) - 1)
    labels = "".join(f"<span>{fmt(stops[i][0])}</span>" for i in picks)
    st.markdown(
        f"<div class='legend'>{bar}</div><div class='legend-labels'>{labels}</div>",
        unsafe_allow_html=True,
    )


def right(*names: str) -> dict:
    """Right-aligned text columns: tables show formatted text so a missing figure can read "–"."""
    return {n: st.column_config.TextColumn(alignment="right") for n in names}


def centre(*names: str) -> dict:
    """Centred text columns, for numbers in the recent-deals table."""
    return {n: st.column_config.TextColumn(alignment="center") for n in names}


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
    if pr.missing(v):
        return pr.MISSING
    return {
        "ratio": pr.ratio(v + 1),
        "count": pr.count(v, "homes"),
        "rent": pr.money(v, True) + " a month",
        "money": pr.money(v),
        "pct1": pr.pct(v, signed=False) + " a year",
        "pct": pr.pct(v),
    }[kind]


# -- first screen and sidebar ----------------------------------------------------------------------

db = store()
cover = db.coverage()
if not cover["settlements"]:
    st.title("Israel Property Prices")
    st.warning(
        "There is no data to show yet. The first figures are collected within minutes of the first run "
        "and the full set takes a few hours. Please check back soon."
    )
    st.stop()
stamp = str(cover["last_fetched"])
first_deal, newest_deal, n_deals = deal_span(stamp)
RAW_N = raw_count(stamp)
try:
    from datetime import datetime
    from zoneinfo import ZoneInfo

    import freshness

    crawled = cover.get("last_fetched")
    at = None
    if crawled is not None and str(crawled):
        at = datetime.fromisoformat(str(crawled))
        if at.tzinfo is None:
            at = at.replace(tzinfo=ZoneInfo("Asia/Jerusalem"))
    freshness.publish(
        at,
        f"price crawl {crawled or 'none'}; newest full-share resale deal {newest_deal or 'none'}",
        30 * 24 * 3600,
    )
except (OSError, ValueError):
    pass
RELEASE = pr.day(cover["data_version"])
NEWEST = pr.day(newest_deal) if newest_deal else RELEASE
COUNTS, _ = deal_counts(stamp)

st.title("Israel Property Prices")
st.markdown(
    f"<div class='lede'>Average sale prices and rents by town and neighbourhood, from the Israel Tax "
    f"Authority. <b>Data as of {NEWEST}.</b> Buying or renting, and apartment size, are in the side panel.</div>",
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("What to show")
    market = st.radio(
        "Market",
        ["buy", "rent"],
        horizontal=True,
        format_func=lambda m: "Buying" if m == "buy" else "Renting",
    )
    level = st.radio(
        "Level",
        ["settlement", "neighborhood"],
        horizontal=True,
        format_func=lambda k: "Towns" if k == "settlement" else "Neighbourhoods",
    )
    if level == "neighborhood" and not cover["neighborhoods"]:
        st.caption("Neighbourhood figures are not available yet; showing towns.")
        level = "settlement"
    rent = market == "rent"
    room_options = ["all"] if (level == "neighborhood" and rent) else ["all", "3", "4", "5"]
    rooms = st.selectbox("Apartment size", room_options, format_func=ROOM_LABELS.get)
    metric_keys = [
        k
        for k in METRICS
        if not (k == "yield" and rent) and not (k == "units_pipeline" and level == "neighborhood")
    ]
    if (
        level == "neighborhood" and rent
    ):  # only one overall rent figure exists: nothing to compare it with
        metric_keys = ["price"]
    # Neighbourhoods open on the green-red change view; towns keep the price view.
    default_metric = (
        metric_keys.index("change_pct")
        if level == "neighborhood" and "change_pct" in metric_keys
        else 0
    )
    metric = st.selectbox(
        "Colour by",
        metric_keys,
        index=default_metric,
        key=f"metric_{level}_{market}",
        format_func=lambda k: metric_label(k, rent),
    )
    st.divider()
    _t = places("settlement", market, "all", stamp)
    priced_towns = int(_t["price"].notna().sum())
    recent_towns = int((_t["price"].notna() & _t["price_as_of"].isna()).sum())
    priced_hoods = int(places("neighborhood", market, "all", stamp)["price"].notna().sum())
    buy_towns = int(places("settlement", "buy", "all", stamp)["price"].notna().sum())
    buy_hoods = int(places("neighborhood", "buy", "all", stamp)["price"].notna().sum())
    st.markdown("**About the data**")
    st.caption(
        f"{priced_towns:,} towns with a {'rent' if rent else 'sale price'} figure "
        f"({recent_towns:,} from the last 12 months; {cover['settlements_known']:,} towns listed) and {priced_hoods:,} neighbourhoods "
        f"(of {cover['neighborhoods_known']:,}).  \n"
        f"Prices and rents: Tax Authority release of {RELEASE}.  \n"
        f"Resale deals: up to {NEWEST}.  \n"
        f"{dealmod.RAW_NOTE if RAW_N else ''}  \n"
        f"Collected: {pr.day(cover['last_fetched'])}."
    )


def prepare(frame: pd.DataFrame, lvl: str, mkt: str, size: str) -> pd.DataFrame:
    """Add display names, deal counts, the sample-size flag, other sizes and the other market."""
    out = frame.copy()
    if out.empty:
        for c in ("disp", "short"):
            out[c] = pd.Series(dtype="object")
        for c in ("deals_n", "p3", "p4", "p5", "other_price"):
            out[c] = pd.Series(dtype="float64")
        out["enough"] = pd.Series(dtype="bool")
        return out
    if lvl == "settlement":
        out["disp"] = [pr.town(n) for n in out["name"]]
        out["short"] = out["disp"]
    else:
        out["disp"] = [
            pr.neighbourhood(n, s) for n, s in zip(out["name"], out["settlement_name"], strict=True)
        ]
        out["short"] = out["disp"]
    out["deals_n"] = [
        pr.nan_if_none(dealmod.deal_count(COUNTS, normalize(s), size))
        for s in out["settlement_name"]
    ]
    out["enough"] = out["deals_n"] >= dealmod.MIN_DEALS[size]
    for r in ("3", "4", "5"):
        out[f"p{r}"] = out["id"].map(price_by_id(lvl, mkt, r, stamp))
    out["other_price"] = out["id"].map(
        price_by_id(lvl, "buy" if mkt == "rent" else "rent", "all", stamp)
    )
    return out


def min_deals_note(lvl: str, size: str) -> str:
    n = dealmod.MIN_DEALS[size]
    what = "all apartments" if size == "all" else f"{ROOM_LABELS[size]} apartments"
    if lvl == "settlement":
        return (
            f"Places with fewer than {n} resale deals of {what} in the last 12 months are left out: "
            "a handful of sales can set the average of a small place."
        )
    return (
        f"Sales are not counted per neighbourhood, so a neighbourhood is ranked only when its town had "
        f"at least {n} resale deals of {what} in the last 12 months. A neighbourhood's own average can "
        "still rest on a small number of sales."
    )


def place_tips(
    frame: pd.DataFrame, lvl: str, mkt: str, size: str, key: str, values: pd.Series, kind: str
) -> dict:
    """The map tooltip properties (plain text, see present.tooltip) for each row of ``frame``."""
    is_rent = mkt == "rent"
    foot = f"Prices: Tax Authority release of {RELEASE}. Resale deals up to {NEWEST}."
    size_text = ROOM_LABELS[size].lower()
    tips = {}
    for idx, r in frame.iterrows():
        title, sub = (
            (pr.town_title(r["name"]), "")
            if lvl == "settlement"
            else pr.neighbourhood_titles(r["name"], r["settlement_name"])
        )
        rows: list[tuple[str, str]] = []
        if key != "price":
            rows.append(
                (
                    f"{'Monthly rent' if is_rent else 'Average price'}, {size_text}",
                    show_value(r["price"], "rent" if is_rent else "money"),
                )
            )
        if key != "change_pct" and pd.notna(r["change_pct"]):
            rows.append(("Change over the last year", pr.pct(r["change_pct"])))
        if key != "vs_country" and pd.notna(r["vs_country"]):
            rows.append(("Against Israel average", pr.ratio(r["vs_country"])))
        if key != "yield" and not is_rent and pd.notna(r["yield"]):
            rows.append(("Rental yield", pr.pct(r["yield"], signed=False) + " a year"))
        if key != "units_pipeline" and lvl == "settlement" and pd.notna(r.get("units_pipeline")):
            rows.append(("Urban renewal", pr.count(r["units_pipeline"], "homes")))
        prices = {x: r[f"p{x}"] for x in ("3", "4", "5")}
        if any(pd.notna(v) for v in prices.values()):
            rows.append(("3 / 4 / 5 rooms", pr.rooms_text(prices, is_rent)))
        if pd.notna(r["other_price"]):
            rows.append(
                (
                    "Sale price, all sizes" if is_rent else "Monthly rent, all sizes",
                    pr.money(r["other_price"], not is_rent),
                )
            )
        if pd.notna(r["deals_n"]):
            rows.append(
                (
                    "Resale deals, last 12 months"
                    if lvl == "settlement"
                    else "Resale deals in the town, last 12 months",
                    pr.count(r["deals_n"]),
                )
            )
        if pd.notna(r["price_as_of"]):
            rows.append(("Price from", pr.month(r["price_as_of"]) + " (no sales in the last year)"))
        tips[idx] = pr.tooltip(
            title, rows, (metric_label(key, is_rent), show_value(values.get(idx), kind)), foot, sub
        )
    return tips


def with_tips(frame: pd.DataFrame, tips: dict) -> pd.DataFrame:
    """The rows of ``frame`` with their tooltip properties as columns (for the dots on a map)."""
    return frame.join(
        pd.DataFrame.from_dict({i: tips[i] for i in frame.index if i in tips}, orient="index")
    )


raw = places(level, market, rooms, stamp)
df = prepare(raw, level, market, rooms)
if level == "settlement":
    df = (
        with_urban(df)
        if not df.empty
        else df.assign(
            units_pipeline=pd.Series(dtype="float64"),
            median_days=pd.Series(dtype="float64"),
            projects_total=pd.Series(dtype="float64"),
            url=pd.Series(dtype="object"),
        )
    )
else:
    for col in ("units_pipeline", "median_days", "projects_total", "url"):
        df[col] = float("nan") if col != "url" else None

# -- one place, from any tab -----------------------------------------------------------------------

lookup_row = None
if not df.empty:
    lookup_names = df.sort_values("disp")
    find_key = f"find_{level}_{market}_{rooms}"
    if find_key not in st.session_state:
        seeded = None
        raw_town = st.query_params.get("town")
        if raw_town and str(raw_town).isdigit():
            hit = lookup_names.index[lookup_names["id"].astype(int) == int(raw_town)]
            if len(hit):
                seeded = hit[0]
        if seeded is None:
            start = pr.default_picks(lookup_names, level, 1)
            seeded = start[0] if start else lookup_names.index[0]
        st.session_state[find_key] = seeded
    lookup_choice = st.selectbox(
        "Look up one place",
        lookup_names.index.tolist(),
        format_func=lambda i, n=lookup_names: n.loc[i, "disp"],
        key=find_key,
        help="Type an English or Hebrew name. The map still shows every place. "
        "The address keeps ?town= so you can share this place.",
    )
    lookup_row = lookup_names.loc[lookup_choice]
    price_bit = (
        fmt_money(lookup_row["price"], rent)
        if pd.notna(lookup_row["price"])
        else "no figure at this size"
    )
    parts = [html.escape(str(lookup_row["disp"])), html.escape(price_bit)]
    if pd.notna(lookup_row["change_pct"]):
        parts.append(html.escape(fmt_pct(lookup_row["change_pct"])) + " over the last year")
    if pd.notna(lookup_row["vs_country"]):
        parts.append(html.escape(fmt_ratio(lookup_row["vs_country"])) + " the Israel average")
    st.markdown(
        f"<p class='lookup'>{' · '.join(parts)}. "
        "The history and the split by rooms are under <b>Place explorer</b>.</p>",
        unsafe_allow_html=True,
    )
    town_id = str(int(lookup_row["id"]))
    if st.query_params.get("town") != town_id:
        st.query_params["town"] = town_id

# -- tabs ------------------------------------------------------------------------------------------


# -- Map -------------------------------------------------------------------------------------------

sec_map, sec_market, sec_pro, sec_streets, sec_about = st.tabs(
    ["Map & rankings", "Market data", "Pro & tools", "Expensive streets", "About"]
)

with sec_map:
    tab_map, tab_rank, tab_place, tab_compare, tab_rooms = st.tabs(
        ["Map", "Rankings", "Place explorer", "Compare towns", "Extra room cost"]
    )
    with tab_map:
        shown_df = df  # places with no figure are drawn grey, not left off the map
        values, kind = (
            metric_series(shown_df, metric, rent)
            if not shown_df.empty
            else (pd.Series(dtype="float64"), "money")
        )
        if shown_df.empty or values.notna().sum() == 0:
            st.info(
                "There are no figures to map for this choice. Try another apartment size, "
                "or change what the map is coloured by."
            )
        else:
            diverging = METRICS[metric]["diverging"]
            fmt = lambda v: show_value(v, kind)  # noqa: E731
            tips = place_tips(shown_df, level, market, rooms, metric, values, kind)
            layers = []
            if level == "settlement":
                covered = geo.coverage(shown_df, boundaries())
                poly_fc = geo.choropleth(
                    shown_df[covered],
                    values[covered],
                    boundaries(),
                    diverging,
                    lambda v: fmt(v),
                    detail=None,
                    tips=tips,
                )
                layers.append(
                    pdk.Layer(
                        "GeoJsonLayer",
                        poly_fc,
                        filled=True,
                        stroked=True,
                        pickable=True,
                        get_fill_color="properties.fill",
                        get_line_color=[20, 20, 20, 220],
                        line_width_min_pixels=0.6,
                        auto_highlight=True,
                        highlight_color=[255, 255, 255, 80],
                    )
                )
                points = shown_df[~covered].dropna(subset=["lat", "lon"]).copy()
            else:
                nb_bnd = neighbourhood_boundaries()
                nb_shapes = geo.neighbourhood_shapes(shown_df, nb_bnd)
                outlined = {s.row for s in nb_shapes}
                covered = pd.Series(
                    [i in outlined for i in shown_df.index], index=shown_df.index, dtype=bool
                )
                poly_fc = geo.neighbourhood_choropleth(
                    shown_df,
                    values,
                    nb_bnd,
                    diverging,
                    lambda v: fmt(v),
                    tips=tips,
                    shapes=nb_shapes,
                )
                if poly_fc["features"]:
                    layers.append(
                        pdk.Layer(
                            "GeoJsonLayer",
                            poly_fc,
                            filled=True,
                            stroked=True,
                            pickable=True,
                            get_fill_color="properties.fill",
                            get_line_color=[20, 20, 20, 200],
                            line_width_min_pixels=0.4,
                            auto_highlight=True,
                            highlight_color=[255, 255, 255, 80],
                        )
                    )
                points = shown_df[~covered].dropna(subset=["lat", "lon"]).copy()
            if not points.empty:
                pv = values.reindex(points.index)
                points["rgba"] = colors.scale(pv, diverging)
                points = with_tips(points[["lat", "lon", "rgba"]], tips)
                layers.append(
                    pdk.Layer(
                        "ScatterplotLayer",
                        points,
                        get_position="[lon, lat]",
                        get_fill_color="rgba",
                        get_radius=900 if level == "settlement" else 500,
                        radius_min_pixels=3,
                        radius_max_pixels=14,
                        pickable=True,
                        stroked=True,
                        get_line_color=[20, 20, 20, 200],
                        line_width_min_pixels=1,
                    )
                )
            deck = pdk.Deck(
                layers=layers,
                initial_view_state=ISRAEL_VIEW,
                map_style=None,
                tooltip={"html": pr.TIP_HTML, "style": pr.TOOLTIP_STYLE},
            )
            left, side = st.columns([3, 1.5])
            with left:
                st.pydeck_chart(deck, height=660)
            with side:
                st.markdown(f"**{metric_label(metric, rent)}**, {ROOM_LABELS[rooms].lower()}")
                legend(
                    values,
                    diverging,
                    lambda v: fmt(v).replace(" a month", "").replace(" a year", ""),
                )
                if level == "settlement":
                    n_poly = int(geo.coverage(shown_df, boundaries()).sum())
                    n_unit, n_dot = "towns", "smaller places"
                else:
                    n_poly = int(covered.sum())
                    n_unit, n_dot = "neighbourhoods", "neighbourhoods"
                if len(points) == 1:
                    n_dot = n_dot.removesuffix("s")
                st.caption(
                    f"{n_poly:,} {n_unit} are shaded areas and {len(points):,} {n_dot} "
                    f"{'is' if len(points) == 1 else 'are'} dots (no outline "
                    "available). Grey means no figure. Colours run from the 5th to the 95th percentile."
                )
                st.metric("Median", fmt(values.median()))
                ranked = shown_df.assign(v=values).dropna(subset=["v"])
                eligible = ranked[ranked["enough"]].sort_values("v", ascending=False)
                st.markdown("**Top 5**")
                if eligible.empty:
                    st.caption("No place has enough resale deals to be ranked here.")
                else:
                    for n, (_, r) in enumerate(eligible.head(5).iterrows(), start=1):
                        st.markdown(
                            f"{n}. **{fmt(r['v'])}** — "
                            f"<span class='place-name'>{html.escape(str(r['disp']))}</span>",
                            unsafe_allow_html=True,
                        )
                st.caption(
                    min_deals_note(level, rooms) + f" ({len(ranked) - len(eligible):,} left out.)"
                )

    # -- Rankings --------------------------------------------------------------------------------------

    with tab_rank:
        if df.empty:
            st.info("There are no figures for this choice. Try another apartment size.")
        else:
            query = st.text_input(
                "Search by name", "", placeholder="e.g. Haifa, חיפה", key="rank_q"
            )
            c_a, c_b = st.columns(2)
            only_urban = c_a.checkbox(
                "Only towns with urban-renewal figures", value=False, disabled=level != "settlement"
            )
            with_small = c_b.checkbox("Include places with few resale deals", value=False)
            table = df
            if query:
                table = table[
                    table["disp"].str.contains(query, case=False, na=False, regex=False)
                    | table["name"].str.contains(query, case=False, na=False, regex=False)
                ]
            if only_urban and level == "settlement":
                table = table[table["units_pipeline"].notna()]
            n_small = int((~table["enough"]).sum())
            if not with_small:
                table = table[table["enough"]]
            table = table.sort_values(metric, ascending=False, na_position="last")
            st.caption(
                f"Sorted by {metric_label(metric, rent).lower()} (change it with “Colour by” on the left). "
                + min_deals_note(level, rooms)
                + (
                    f" {n_small:,} left out; tick “Include places with few resale deals” to see them."
                    if n_small and not with_small
                    else ""
                )
            )
            if table.empty:
                st.info(
                    "No places match. Clear the search, or include places with few resale deals."
                )
            else:
                price_col = "Monthly rent" if rent else "Average price"
                out = pd.DataFrame(
                    {
                        "Place": table["disp"],
                        price_col: [pr.money(v, rent) for v in table["price"]],
                        "Change, last year": [pr.pct(v) for v in table["change_pct"]],
                        "Rental yield": [pr.pct(v, signed=False) for v in table["yield"]],
                        "Against Israel avg": [pr.ratio(v) for v in table["vs_country"]],
                        "Homes in renewal": [pr.count(v) for v in table["units_pipeline"]],
                        "Resale deals, 12 mo": [pr.count(v) for v in table["deals_n"]],
                    }
                )
                if (
                    table["price_as_of"].notna().any()
                ):  # last known month, for places with no recent sales
                    out["Price from"] = [
                        pr.month(v) if pd.notna(v) else pr.MISSING for v in table["price_as_of"]
                    ]
                if rent:
                    out = out.drop(columns=["Rental yield"])
                st.dataframe(
                    out,
                    hide_index=True,
                    height=520,
                    width="stretch",
                    column_config=right(
                        *[c for c in out.columns if c not in ("Place", "Price from")]
                    ),
                )
                csv = pd.DataFrame(
                    {
                        "place_hebrew": table["name"],
                        "town_hebrew": table["settlement_name"],
                        "town_english": [pr.english(s) for s in table["settlement_name"]],
                        "price_ils": table["price"],
                        "change_1y_pct": table["change_pct"],
                        "yield_pct": table["yield"],
                        "vs_israel_avg": table["vs_country"],
                        "homes_in_renewal": table["units_pipeline"],
                        "resale_deals_12m": table["deals_n"],
                    }
                )
                st.download_button(
                    "Download CSV",
                    csv.to_csv(index=False).encode("utf-8-sig"),
                    file_name=f"israel_{level}_{market}_{rooms}.csv",
                    mime="text/csv",
                )
            if level == "settlement":
                movers = df[df["enough"]].dropna(subset=["change_pct"])
                if not movers.empty:
                    up, down = st.columns(2)
                    for box, title, picked in (
                        (up, "Biggest rises", movers.nlargest(8, "change_pct")),
                        (down, "Biggest falls", movers.nsmallest(8, "change_pct")),
                    ):
                        with box:
                            st.subheader(title)
                            st.dataframe(
                                pd.DataFrame(
                                    {
                                        "Place": picked["disp"],
                                        "Change, last year": [
                                            pr.pct(v) for v in picked["change_pct"]
                                        ],
                                    }
                                ),
                                hide_index=True,
                                width="stretch",
                                column_config=right("Change, last year"),
                            )

    # -- Place explorer --------------------------------------------------------------------------------

    with tab_place:
        if df.empty or lookup_row is None:
            st.info("There are no figures for this choice. Try another apartment size.")
        else:
            row = lookup_row
            st.caption("Change the place with “Look up one place”, above the tabs.")
            pid = int(row["id"])
            place_name = row["short"]
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Monthly rent" if rent else "Average price", fmt_money(row["price"], rent))
            c2.metric("Change, last year", fmt_pct(row["change_pct"]))
            idx = db.place_index(level, pid, "buy")
            c3.metric("Rental yield", pr.pct(idx["yield"], signed=False))
            c4.metric("Against Israel average", fmt_ratio(row["vs_country"]))
            if pd.notna(row["price_as_of"]):
                st.caption(
                    f"No sales in the last year for {row['disp']} at this size. The price shown is the "
                    f"last known one, from {pr.month(row['price_as_of'])}, so there is no change over the last year."
                )
            elif pd.isna(row["price"]):
                st.caption(
                    f"The source has no {'rent' if rent else 'sale'} figures for {row['disp']} at this size, "
                    "so the charts below show only the Israel average."
                )
            if pd.notna(row["deals_n"]):
                st.caption(
                    f"{pr.count(row['deals_n'])} resale deals in "
                    f"{'this town' if level == 'settlement' else 'the town'} in the last 12 months."
                )
            if level == "settlement":
                t = town_trust(str(row["name"]))
                if t.get("status") == "ok":
                    bits = [
                        f"Trust: **{t['grade']}**",
                        f"{t['n_12m']:,} sales in 12m",
                        f"latest {t['latest_date']}",
                        f"missing build year {t['missing_year_pct']:.0f}%",
                        f"outliers {t['outlier_pct']:.0f}%",
                    ]
                    if t["partial_quarter"]:
                        bits.append("latest quarter partial")
                    if t["stale"]:
                        bits.append(f"stale ({t['stale_days']}d)")
                    st.caption(" · ".join(bits))
            if level == "settlement" and pd.notna(row["units_pipeline"]):
                if pd.notna(row["median_days"]):
                    st.info(
                        f"Urban renewal (mitar): {row['units_pipeline']:,.0f} homes in the pipeline, "
                        f"{row['projects_total']:,.0f} projects, median "
                        f"{row['median_days']:,.0f} days from deposit to approval."
                    )
                else:
                    st.info(
                        f"Urban renewal (mitar): {row['units_pipeline']:,.0f} homes in the pipeline."
                    )
            for kind_market, title in (("buy", "Sale price"), ("rent", "Monthly rent")):
                st.subheader(title)
                s = history(level, pid, kind_market, rooms, stamp)
                has_place = (not s.empty) and s["price"].notna().any()
                has_country = (not s.empty) and s["country_price"].notna().any()
                if not has_place and not has_country:
                    st.caption("No history for this selection.")
                    continue
                cols = [c for c, ok in (("price", has_place), ("country_price", has_country)) if ok]
                st.line_chart(
                    s.set_index("date")[cols].rename(
                        columns={"price": place_name, "country_price": "Israel average"}
                    ),
                    color=[ACCENT, "#7a7a7a"][: len(cols)] if has_place else ["#7a7a7a"],
                    height=300,
                )
                st.caption(
                    "Not adjusted for inflation. From 2021: the published quarterly series (trailing "
                    "average). Before: quarterly medians from the deal archive, scaled to match."
                )
                if not has_place:
                    st.caption("This place has no figures here; only the Israel average is shown.")
            siblings = db.rooms_table(level, pid, market)
            if not siblings.empty:
                st.subheader("By number of rooms")
                st.dataframe(
                    pd.DataFrame(
                        {
                            "Rooms": siblings["rooms"].map(ROOM_LABELS),
                            "Average": [pr.money(v, rent) for v in siblings["last_year_avg"]],
                            "Change, last year": [pr.pct(v) for v in siblings["change_pct"]],
                        }
                    ),
                    hide_index=True,
                    width="stretch",
                    column_config=right("Average", "Change, last year"),
                )

    # -- Compare ---------------------------------------------------------------------------------------

    with tab_compare:
        options = df[df["price"].notna()].sort_values("disp") if not df.empty else df
        if options.empty:
            st.info("No place has a figure for this choice. Try another apartment size.")
        else:
            what = "towns" if level == "settlement" else "neighbourhoods"
            picked = st.multiselect(
                f"Up to {MAX_COMPARE} {what} (only places with a figure at this size are listed)",
                options.index.tolist(),
                default=pr.default_picks(options, level, 3),
                format_func=lambda i, o=options: o.loc[i, "disp"],
                max_selections=MAX_COMPARE,
                key=f"compare_{level}_{market}_{rooms}",
            )
            if picked:
                sel = options.loc[picked]
                table = pd.DataFrame(
                    {
                        "Place": sel["disp"],
                        "Monthly rent" if rent else "Average price": [
                            pr.money(v, rent) for v in sel["price"]
                        ],
                        "Change, last year": [pr.pct(v) for v in sel["change_pct"]],
                        "Against Israel avg": [pr.ratio(v) for v in sel["vs_country"]],
                        **(
                            {}
                            if rent
                            else {"Rental yield": [pr.pct(v, signed=False) for v in sel["yield"]]}
                        ),
                        "Homes in renewal": [pr.count(v) for v in sel["units_pipeline"]],
                        "Days to approval": [pr.count(v) for v in sel["median_days"]],
                        "Resale deals, 12 mo": [pr.count(v) for v in sel["deals_n"]],
                    }
                )
                if level != "settlement":
                    table = table.drop(columns=["Homes in renewal", "Days to approval"]).rename(
                        columns={"Resale deals, 12 mo": "Resale deals in town, 12 mo"}
                    )
                st.dataframe(
                    table,
                    hide_index=True,
                    width="stretch",
                    column_config=right(*[c for c in table.columns if c != "Place"]),
                )
                frames, no_history = [], []
                for i in picked:
                    h = history(level, int(options.loc[i, "id"]), market, rooms, stamp)
                    if h.empty or h["price"].notna().sum() == 0:
                        no_history.append(options.loc[i, "disp"])
                    else:
                        frames.append(h.set_index("date")["price"].rename(options.loc[i, "short"]))
                if frames:
                    st.subheader("Price history")
                    st.line_chart(pd.concat(frames, axis=1), height=340)
                if no_history:
                    st.caption("No price history for: " + ", ".join(no_history) + ".")
                st.caption(
                    "Compare the same apartment size in each place. Amounts are nominal ₪, not adjusted for "
                    "inflation. Renewal figures come from a separate registry."
                )

    # -- Extra room ------------------------------------------------------------------------------------

    with tab_rooms:
        st.markdown(
            "**What an extra room costs.** The gap between average 3 and 4-room prices (or 4 and 5) in "
            "the same place. It includes the extra floor area, so it is the price of moving up a size, "
            "not of one bedroom. Derived here, not published."
        )
        if level == "neighborhood" and rent:
            st.info(
                "Neighbourhood rents are published as one overall figure, with no split by size. "
                "Switch to Buying or to Towns to see what an extra room costs."
            )
        else:
            base = prepare(places(level, market, "all", stamp), level, market, "all")
            if base.empty:
                st.info("There are no figures for this choice yet.")
            else:
                gap = base.set_index("id")[["disp", "enough", "p3", "p4", "p5"]]
                gap["step_34"] = gap["p4"] - gap["p3"]
                gap["step_45"] = gap["p5"] - gap["p4"]
                gap["pct_34"] = gap["step_34"] / gap["p3"] * 100
                gap = gap.dropna(subset=["step_34"])
                all_n = len(gap)
                with_small_rooms = st.checkbox(
                    "Include places with few resale deals", value=False, key="rooms_small"
                )
                if not with_small_rooms:
                    gap = gap[gap["enough"]]
                if gap.empty:
                    st.info("Not enough places with both 3 and 4-room figures yet.")
                else:
                    a, b, c = st.columns(3)
                    a.metric("Median step, 3 → 4 rooms", fmt_money(gap["step_34"].median(), rent))
                    b.metric("Median step, 4 → 5 rooms", fmt_money(gap["step_45"].median(), rent))
                    c.metric(
                        "Median step, 3 → 4 rooms (%)",
                        pr.pct(gap["pct_34"].median(), signed=False, digits=0),
                    )
                    if not with_small_rooms and all_n > len(gap):
                        st.caption(
                            min_deals_note(level, "all") + f" {all_n - len(gap):,} left out."
                        )
                    gap = gap.sort_values("step_34", ascending=False)
                    st.dataframe(
                        pd.DataFrame(
                            {
                                "Place": gap["disp"],
                                "3 rooms": [pr.money(v, rent) for v in gap["p3"]],
                                "4 rooms": [pr.money(v, rent) for v in gap["p4"]],
                                "5 rooms": [pr.money(v, rent) for v in gap["p5"]],
                                "3 → 4": [pr.money(v, rent) for v in gap["step_34"]],
                                "4 → 5": [pr.money(v, rent) for v in gap["step_45"]],
                                "3 → 4 (%)": [
                                    pr.pct(v, signed=False, digits=0) for v in gap["pct_34"]
                                ],
                            }
                        ),
                        hide_index=True,
                        height=460,
                        width="stretch",
                        column_config=right(
                            "3 rooms", "4 rooms", "5 rooms", "3 → 4", "4 → 5", "3 → 4 (%)"
                        ),
                    )

    # -- Urban renewal ---------------------------------------------------------------------------------


with sec_market:
    tab_urban, tab_lot, tab_deals, tab_hist, tab_hoods, tab_sales = st.tabs(
        [
            "Urban renewal",
            "Discounted lotteries",
            "Resale deals",
            "Long-run history",
            "Neighbourhoods",
            "Sales breakdown",
        ]
    )
    with tab_urban:
        cities, meta = urban_cities()
        st.markdown(
            "**Urban renewal projects by city**: homes in renewal projects, and how long approval takes. "
            "Not an official publication."
        )
        towns_all = places("settlement", "buy", "all", stamp)
        linked_n = int(
            urban.join(towns_all, cities.rename(columns={"name": "city"}))["units_pipeline"]
            .notna()
            .sum()
        )
        st.caption(
            f"{len(cities):,} cities, {linked_n:,} of them with price figures here. Source: mitar.co.il (CC BY 4.0), "
            f"file generated {pr.day(meta['generated_at'])}."
        )
        shown = cities.sort_values("units_pipeline", ascending=False)
        top = shown.head(15)
        st.bar_chart(
            pd.Series(
                top["units_pipeline"].to_numpy(),
                index=[pr.town(n) for n in top["name"]],
                name="Homes in pipeline",
            ),
            color=ACCENT,
            height=340,
        )
        st.dataframe(
            pd.DataFrame(
                {
                    "City": [pr.town(n) for n in shown["name"]],
                    "Homes in pipeline": [pr.count(v) for v in shown["units_pipeline"]],
                    "Projects": [pr.count(v) for v in shown["projects_total"]],
                    "Projects in execution": [pr.count(v) for v in shown["projects_in_execution"]],
                    "Median days to approval": [
                        pr.count(v) for v in shown["median_deposit_to_approval_days"]
                    ],
                }
            ),
            hide_index=True,
            height=460,
            width="stretch",
            column_config=right(
                "Homes in pipeline", "Projects", "Projects in execution", "Median days to approval"
            ),
        )

    # -- Discounted lotteries --------------------------------------------------------------------------

    with tab_lot:
        st.markdown(
            "**Discounted new homes (Mechir LaMishtaken), by lottery.** Subsidised prices per m² from the "
            "Housing Ministry (data.gov.il). **Not resale prices**: don't compare them with the other tabs."
        )
        recs, err = lottery_records()
        if recs is None or recs.empty:
            st.warning(
                "The Housing Ministry's lottery data could not be loaded right now. Please try again later."
                if recs is None
                else "The lottery data is empty right now."
            )
        else:
            lot = lotteries.by_town(recs)
            all_lots = recs.drop_duplicates("LotteryId")
            a, b, c, d = st.columns(4)
            a.metric("Lotteries", f"{len(all_lots):,}")
            b.metric("Towns", f"{len(lot):,}")
            c.metric("Homes offered", pr.count(lot["units"].sum()))
            d.metric(
                "Overall median per m²",
                pr.full_money(all_lots["price_m2"].median()),
                help="The middle price per m² across every lottery in the country. The map and the table show each town's own median.",
            )
            towns_lot = lot.copy()
            place_rows = places("settlement", "buy", "all", stamp)[
                ["id", "label", "settlement_name", "lat", "lon"]
            ]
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
                st.info("None of the lottery towns can be placed on the map.")
            else:
                lot_tips = {
                    i: pr.tooltip(
                        pr.town_title(r["town"]),
                        [
                            (
                                "Price range",
                                f"{pr.full_money(r['min_price_m2'])} – {pr.full_money(r['max_price_m2'])} per m²",
                            ),
                            ("Lotteries", pr.count(r["lotteries"])),
                            ("Homes offered", pr.count(r["units"])),
                            ("Applicants per home", pr.count(r["demand"])),
                            ("Latest lottery", pr.day(r["latest"])),
                        ],
                        ("Median price per m²", pr.full_money(r["median_price_m2"])),
                        "New subsidised homes, not resale prices. Ministry of Construction and Housing.",
                    )
                    for i, r in map_towns.iterrows()
                }
                boundary = boundaries()
                covered = geo.coverage(map_towns, boundary)
                fc = geo.choropleth(
                    map_towns[covered],
                    values[covered],
                    boundary,
                    False,
                    lambda v: f"₪{v:,.0f} per m² (median)",
                    tips=lot_tips,
                )
                pts = map_towns[~covered].copy()
                pts["rgba"] = colors.scale(pts["median_price_m2"])
                pts = with_tips(pts[["lat", "lon", "rgba"]], lot_tips)
                deck = pdk.Deck(
                    layers=[
                        pdk.Layer(
                            "GeoJsonLayer",
                            fc,
                            filled=True,
                            stroked=True,
                            pickable=True,
                            get_fill_color="properties.fill",
                            get_line_color=[20, 20, 20, 220],
                            line_width_min_pixels=0.6,
                            auto_highlight=True,
                        ),
                        pdk.Layer(
                            "ScatterplotLayer",
                            pts,
                            get_position="[lon, lat]",
                            get_fill_color="rgba",
                            get_radius=900,
                            radius_min_pixels=3,
                            radius_max_pixels=14,
                            pickable=True,
                            get_line_color=[20, 20, 20, 200],
                            line_width_min_pixels=1,
                        ),
                    ],
                    initial_view_state=ISRAEL_VIEW,
                    map_style=None,
                    tooltip={"html": pr.TIP_HTML, "style": pr.TOOLTIP_STYLE},
                )
                left, side = st.columns([3, 1.5])
                with left:
                    st.pydeck_chart(deck, height=600)
                with side:
                    st.markdown("**Map colour: each town's median price per m²**")
                    legend(values, False, lambda v: f"₪{v / 1e3:,.0f}K")
                    st.caption(
                        f"{int(covered.sum()):,} towns are shaded areas and {len(pts):,} are dots. "
                        "Only towns with a discounted lottery are coloured."
                    )
            st.subheader("Towns")
            query = st.text_input("Search towns", "", key="lot_q")
            view = (
                lot[lot["town"].str.contains(query, case=False, na=False, regex=False)]
                if query
                else lot
            )
            table = pd.DataFrame(
                {
                    "Town": [pr.town(t) for t in view["town"]],
                    "Town median per m²": [pr.full_money(v) for v in view["median_price_m2"]],
                    "Lowest": [pr.full_money(v) for v in view["min_price_m2"]],
                    "Highest": [pr.full_money(v) for v in view["max_price_m2"]],
                    "Lotteries": [pr.count(v) for v in view["lotteries"]],
                    "Homes offered": [pr.count(v) for v in view["units"]],
                    "Applicants per home": [pr.count(v) for v in view["demand"]],
                    "Latest lottery": [pr.day(v) for v in view["latest"]],
                }
            )
            st.dataframe(
                table,
                hide_index=True,
                height=420,
                width="stretch",
                column_config=right(*[c for c in table.columns if c != "Town"]),
            )
            st.download_button(
                "Download CSV",
                view.drop(columns=["key"])
                .assign(town_english=[pr.english(t) for t in view["town"]])
                .to_csv(index=False)
                .encode("utf-8-sig"),
                file_name="discounted_lotteries_by_town.csv",
                mime="text/csv",
            )
            if not lot.empty:
                pick = st.selectbox("Projects in", lot["town"].tolist(), format_func=pr.town)
                proj = lotteries.projects(recs, pick)
                st.dataframe(
                    pd.DataFrame(
                        {
                            "Project": [pr.iso(x) for x in proj["ProjectName"].fillna("")],
                            "Neighbourhood": [
                                pr.neighbourhood_name(x, pick)
                                for x in proj["Neighborhood"].fillna("")
                            ],
                            "Developer": [pr.iso(x) for x in proj["ProviderName"].fillna("")],
                            "Price per m²": [pr.full_money(v) for v in proj["price_m2"]],
                            "Homes": [pr.count(v) for v in proj["units"]],
                            "Applicants": [pr.count(v) for v in proj["subscribers"]],
                            "Status": [pr.iso(x) for x in proj["ProjectStatus"].fillna("")],
                            "Lottery date": [pr.day(v) for v in proj["date"]],
                        }
                    ),
                    hide_index=True,
                    width="stretch",
                    column_config=right("Price per m²", "Homes", "Applicants"),
                )

    # -- Resale deals ----------------------------------------------------------------------------------

    with tab_deals:
        st.markdown(
            "**Resale deals, from the Tax Authority** (via over.org.il). Full-share sales as declared; "
            "medians, not adjusted for inflation. A row can be a whole building."
        )
        if not n_deals:
            st.info("The resale deals are still being loaded. Please check back later.")
        else:
            st.caption(
                f"{n_deals:,} deals on file, from {pr.day(first_deal)} to {pr.day(newest_deal)}. "
                "Everything below counts apartments and houses only."
            )
            c1, c2, c3 = st.columns(3)
            period = c1.selectbox(
                "Period", [12, 24, 36, 60], index=0, format_func=lambda m: f"Last {m} months"
            )
            rooms_pick = c2.selectbox("Rooms", ["All", "2", "3", "4", "5+"])
            min_deals = c3.number_input("Fewest deals to show a place", 1, 100, 5)
            since = dealmod.since_months(_date.fromisoformat(newest_deal), int(period)).isoformat()
            d_all = resale_deals(since, str(n_deals))
            if RAW_N:
                st.caption(dealmod.RAW_NOTE)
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
                kpi[2].metric("Median price per m²", pr.full_money(d["ppm"].median()))
                kpi[3].metric("Median price", fmt_money(d["amount"].median()))

                map_tab, rank_tab, trend_tab, recent_tab = st.tabs(
                    ["Map", "Places", "Trend", "Recent deals"]
                )
                with map_tab:
                    bnd = boundaries()
                    if places_df.empty:
                        st.info("No place has enough deals yet. Lower the number of deals above.")
                    else:
                        towns = places_df.rename(columns={"settlement": "settlement_name"}).copy()
                        towns["id"] = range(len(towns))
                        towns["label"] = towns["settlement_name"]
                        towns["price"] = towns["median_ppm"]
                        towns = towns.set_index(towns.index)
                        covered = geo.coverage(towns, bnd)
                        vals = towns["median_ppm"]
                        deal_tips = {
                            i: pr.tooltip(
                                pr.town_title(r["settlement_name"]),
                                [
                                    ("Resale deals", pr.count(r["deals"])),
                                    ("Median price", pr.money(r["median_amount"])),
                                    (
                                        "Median size",
                                        f"{r['median_area']:.0f} m²"
                                        if pd.notna(r["median_area"])
                                        else pr.MISSING,
                                    ),
                                    (
                                        "Median rooms",
                                        f"{r['median_rooms']:.1f}"
                                        if pd.notna(r["median_rooms"])
                                        else pr.MISSING,
                                    ),
                                    ("Latest deal", pr.day(r["latest"])),
                                ],
                                ("Median price per m²", pr.full_money(r["median_ppm"])),
                                f"{'All rooms' if rooms_pick == 'All' else rooms_pick + ' rooms'}, last {period} months, "
                                f"up to {NEWEST}. Declared deal values.",
                            )
                            for i, r in towns.iterrows()
                        }
                        fc = geo.choropleth(
                            towns[covered],
                            vals[covered],
                            bnd,
                            False,
                            lambda v: f"₪{v:,.0f} per m² (median)",
                            tips=deal_tips,
                        )
                        layers = [
                            pdk.Layer(
                                "GeoJsonLayer",
                                fc,
                                filled=True,
                                stroked=True,
                                pickable=True,
                                get_fill_color="properties.fill",
                                get_line_color=[20, 20, 20, 220],
                                line_width_min_pixels=0.6,
                                auto_highlight=True,
                            )
                        ]
                        st.pydeck_chart(
                            pdk.Deck(
                                layers=layers,
                                initial_view_state=ISRAEL_VIEW,
                                map_style=None,
                                tooltip={"html": pr.TIP_HTML, "style": pr.TOOLTIP_STYLE},
                            ),
                            height=600,
                        )
                        left, side = st.columns([3, 1.2])
                        with left:
                            st.caption(
                                f"{int(covered.sum()):,} places with a municipal outline are shaded. "
                                f"The other {int((~covered).sum()):,} are listed in the Places tab."
                            )
                        with side:
                            legend(vals[covered], False, lambda v: f"₪{v / 1e3:,.0f}K")
                with rank_tab:
                    q = st.text_input("Search places", "", key="deal_q")
                    table = places_df
                    if q:
                        table = table[
                            table["settlement"].str.contains(q, case=False, na=False, regex=False)
                            | pd.Series(
                                [
                                    pr.english(s).lower().find(q.lower()) >= 0
                                    for s in table["settlement"]
                                ],
                                index=table.index,
                            )
                        ]
                    out = pd.DataFrame(
                        {
                            "Place": [pr.town(s) for s in table["settlement"]],
                            "Deals": [pr.count(v) for v in table["deals"]],
                            "Median price": [pr.money(v) for v in table["median_amount"]],
                            "Median price per m²": [pr.full_money(v) for v in table["median_ppm"]],
                            "Median m²": [pr.count(v) for v in table["median_area"]],
                            "Median rooms": [
                                f"{v:.1f}" if pd.notna(v) else pr.MISSING
                                for v in table["median_rooms"]
                            ],
                            "Latest deal": [pr.day(v) for v in table["latest"]],
                        }
                    )
                    st.dataframe(
                        out,
                        hide_index=True,
                        height=520,
                        width="stretch",
                        column_config=right(*[c for c in out.columns if c != "Place"]),
                    )
                    csv = table.drop(columns=["key"]).rename(
                        columns={
                            "settlement": "place_hebrew",
                            "deals": "deals",
                            "median_amount": "median_price_ils",
                            "median_ppm": "median_ils_per_m2",
                            "median_area": "median_m2",
                            "median_rooms": "median_rooms",
                            "latest": "latest_deal",
                        }
                    )
                    csv = csv.assign(place_english=[pr.english(s) for s in csv["place_hebrew"]])
                    st.download_button(
                        "Download CSV",
                        csv.to_csv(index=False).encode("utf-8-sig"),
                        file_name="resale_deals_by_place.csv",
                        mime="text/csv",
                    )
                with trend_tab:
                    if places_df.empty:
                        st.info("No place has enough deals to show.")
                    else:
                        names = places_df.sort_values("settlement")
                        lookup = dict(zip(names["key"], names["settlement"], strict=True))
                        pick = st.selectbox(
                            "Place", names["key"].tolist(), format_func=lambda k: pr.town(lookup[k])
                        )
                        qd = dealmod.quarterly(d, pick)
                        if qd.empty:
                            st.info("No deals here in this period.")
                        else:
                            st.line_chart(
                                qd.set_index("quarter")[["median_ppm"]].rename(
                                    columns={"median_ppm": "Median price per m² (nominal ₪)"}
                                ),
                                color=[ACCENT],
                                height=300,
                            )
                            st.caption(
                                "Nominal ₪ per m², full-share apartment sales only, not adjusted for inflation."
                            )
                            st.bar_chart(
                                qd.set_index("quarter")[["deals"]].rename(
                                    columns={"deals": "Deals"}
                                ),
                                color="#7a7a7a",
                                height=160,
                            )
                with recent_tab:
                    if places_df.empty:
                        st.info("No place has enough deals to show.")
                    else:
                        names = places_df.sort_values("settlement")
                        lookup = dict(zip(names["key"], names["settlement"], strict=True))
                        pick2 = st.selectbox(
                            "Place",
                            names["key"].tolist(),
                            key="recent_pick",
                            format_func=lambda k: pr.town(lookup[k]),
                        )
                        place_deals = d[d["key"] == pick2].sort_values("date", ascending=False)
                        q1, q2 = st.columns([2, 1])
                        text = q1.text_input(
                            "Search address",
                            key="recent_addr",
                            placeholder="street or street and number, e.g. חרמון 26",
                        )
                        street = q2.selectbox(
                            "Browse by street",
                            [""] + dealmod.streets(place_deals),
                            key="recent_street",
                            format_func=lambda v: v or "All streets",
                        )
                        place_deals = dealmod.search_address(place_deals, text, street)
                        rec = dealmod.with_buildings(place_deals.head(300))
                        num_cols = [
                            "Price",
                            "Area",
                            "Rooms",
                            "Price per m²",
                            "Built",
                            "Sub-parcel",
                            "Buildings",
                        ]
                        st.dataframe(
                            pd.DataFrame(
                                {
                                    "Date": [pr.day(v) for v in rec["date"]],
                                    "Address": [pr.iso(x) for x in rec["addresses"].fillna("")],
                                    "Parcel (gush-helka)": [x or pr.MISSING for x in rec["parcel"]],
                                    "Buildings": [
                                        str(n) if n else pr.MISSING for n in rec["buildings"]
                                    ],
                                    "Sub-parcel": [
                                        str(x).strip()
                                        if pd.notna(x) and str(x).strip()
                                        else pr.MISSING
                                        for x in rec["sub_parcel"]
                                    ],
                                    "Price": [pr.full_money(v) for v in rec["amount"]],
                                    "Area": [
                                        f"{v:.0f} m²" if pd.notna(v) else pr.MISSING
                                        for v in rec["area_sqm"]
                                    ],
                                    "Rooms": [
                                        f"{v:.1f}" if pd.notna(v) else pr.MISSING
                                        for v in rec["rooms"]
                                    ],
                                    "Price per m²": [pr.full_money(v) for v in rec["ppm"]],
                                    "Built": [
                                        f"{v:.0f}" if pd.notna(v) and v else pr.MISSING
                                        for v in rec["year_built"]
                                    ],
                                    "Type": [pr.iso(x) for x in rec["nature"].fillna("")],
                                }
                            ),
                            hide_index=True,
                            height=480,
                            width="stretch",
                            column_config=centre(*num_cols, "Parcel (gush-helka)"),
                        )
                        st.caption(
                            "Sub-parcel is the unit's number in the land registry (tat-chelka), the "
                            "nearest thing the deal records have to a flat number. They do not give the "
                            "floor, so none is shown. The register lists addresses for the whole parcel, "
                            "not for each sale: where Buildings is more than 1, the parcel has several "
                            "buildings and the sale cannot be tied to one of them from this data."
                        )
                        shown_n = (
                            f"the newest 300 of {len(place_deals):,}"
                            if len(place_deals) > 300
                            else "all"
                        )
                        st.caption(
                            f"Showing {shown_n} deals here in the last {period} months. The download has "
                            "every one of them."
                        )
                        st.download_button(
                            f"Download these deals (CSV, {len(place_deals):,} rows)",
                            dealmod.to_csv(place_deals),
                            file_name=f"deals_{lookup[pick2]}.csv".replace(" ", "_"),
                            mime="text/csv",
                            key="recent_csv",
                        )

    # -- Long-run history ------------------------------------------------------------------------------

    with tab_hist:
        longrun.render()

    with tab_hoods:
        hoods.render()

    with tab_sales:
        sales_breakdown.render()


with sec_pro:
    tab_pro, tab_lookup, tab_tenders, tab_cbs = st.tabs(
        ["Pro analysis", "Look up a property", "Land tenders", "National index (CBS)"]
    )
    with tab_pro:
        pro.render()

    with tab_lookup:
        property_lookup.render()

    with tab_tenders:
        tenders.render()

    # -- CBS -------------------------------------------------------------------------------------------

    with tab_cbs:
        st.markdown(
            "Official CBS **price index of dwellings** by district: how prices have moved, not what they are."
        )
        try:
            index = cbs_data()
        except Exception:  # network down: the rest of the app still works
            st.warning(
                "The Central Bureau of Statistics service could not be reached right now. Please try again later."
            )
        else:
            if index.empty:
                st.info("The Central Bureau of Statistics returned no data right now.")
            else:
                years = st.slider("Years back", 1, 15, 5)
                start = index["date"].max() - pd.DateOffset(years=years)
                rebased = cbs.rebase(index, start)
                st.line_chart(
                    rebased.pivot(index="date", columns="region", values="rebased").rename(
                        columns=pr.district
                    ),
                    height=420,
                )
                st.caption(
                    f"Each line is 100 in {start:%b %Y}. Districts and the national index use different "
                    "bases, so they are compared from a common starting point."
                )
                last = index.sort_values("date").groupby("region").tail(1).set_index("region")
                st.dataframe(
                    pd.DataFrame(
                        {
                            "Region": [pr.district(r) for r in last.index],
                            "Latest month": [pr.month(v) for v in last["date"]],
                            "Index": [
                                f"{v:,.1f}" if pd.notna(v) else pr.MISSING for v in last["index"]
                            ],
                            "Monthly change": [pr.pct(v, digits=1) for v in last["month_pct"]],
                        }
                    ),
                    hide_index=True,
                    width="stretch",
                    column_config=right("Latest month", "Index", "Monthly change"),
                )

    # -- About -----------------------------------------------------------------------------------------


with sec_streets:
    street_ranks.render()


with sec_about:
    tab_about = st.container()
    with tab_about:
        st.markdown(
            f"""
    ### Where the numbers come from
    - **Average prices and rents:** the public Nadlan website of the Israel Tax Authority (nadlan.gov.il). The
      figures are based on reported sales and rental contracts, not asking prices. This site holds the Tax
      Authority's release of {RELEASE}.
    - **Resale deals:** individual sales declared to the Tax Authority, as republished by over.org.il, from
      {pr.day(first_deal)} to {pr.day(newest_deal)}. They are used for the deal counts, the Resale deals tab, and to decide
      which places have enough sales to be ranked.
    - **Town outlines:** OpenStreetMap contributors (ODbL), simplified. Some West Bank boundaries are contested.
    - **Neighbourhood outlines:** the Israel Mapping Center layer, via over.org.il. The source says the layer is
      for information only and has no legal standing. Neighbourhoods are matched to an outline by town and name
      (allowing for spelling), then by where their point falls. Where one outline holds several of the Tax
      Authority's neighbourhoods, it is shared between them by nearest point, and the tooltip says the outline is
      approximate. The rest appear as dots.
    - **Urban renewal:** mitar.co.il, which compiles the Planning Administration and the Government Urban Renewal
      Authority registries ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Not an official publication.
      Towns are matched by name, so a few towns have no figure.
    - **Discounted lotteries:** the Ministry of Construction and Housing (data.gov.il), for the “Mechir LaMishtaken”
      programme. These are subsidised new homes sold by lottery, not resale prices.
    - **Long-run history:** the full Tax Authority deal archive from 1998, as republished by over.org.il, cleaned
      and reduced to medians by locality, district and year. The Audit and downloads section of that tab lists
      every rule and how many sales it removes.
    - **Price index:** the Central Bureau of Statistics (api.cbs.gov.il).
    - **Town names:** the Central Bureau of Statistics locality list and OpenStreetMap, shown in English and
      Hebrew. District names are bilingual too.
    - **Neighbourhood names:** OpenStreetMap name:en (© OpenStreetMap contributors, ODbL), matched to each
      neighbourhood by its Hebrew name and location. Shown as English · Hebrew where OpenStreetMap has an
      English name for it; a neighbourhood without one is shown in Hebrew only. No names are machine-translated.

    ### How to read the figures
    - **Average price / monthly rent:** the average over the last 12 months for that apartment size. Where there
      were no sales in the last year, the last known month is shown and marked.
    - **Change over the last year:** the average of the last 12 months against the 12 months before.
    - **Rental yield:** the yearly rent as a share of the purchase price, as published by the Tax Authority.
    - **Against the Israel average:** the place's price divided by the national average for the same size.
    - **Extra room cost:** the gap between the 3-room and 4-room averages (or 4 and 5) in the same place. It
      also includes the extra floor area and often a better building, so it is the price of moving up a size, not
      of one bedroom. It is derived here, not published.

    ### What to keep in mind
    - **Coverage:** {buy_towns:,} towns and {buy_hoods:,} neighbourhoods have a sale price
      figure out of {cover["settlements_known"]:,} towns and {cover["neighborhoods_known"]:,} neighbourhoods listed.
      Most villages, kibbutzim and moshavim have too few sales to publish a figure.
    - **Small places are noisy.** A few sales can set a small place's average, so rankings only include places
      with enough resale deals in the last 12 months ({dealmod.MIN_DEALS["all"]} for all apartments,
      {dealmod.MIN_DEALS["4"]} for one apartment size).
    - **Not available:** price per square metre for each place, balcony, land, floor and building age. They are
      not in the public place-level figures. The Resale deals tab shows a price per m² from individual deals, and
      the lotteries tab shows the Ministry's price per m² for new subsidised homes.
    - **Deal values are declared amounts**, not verified market prices, and one record can be a whole building.
      About 17% of deal records carry no settlement code, so deals are matched to towns by name, and some
      parcels have no street address.
    - **Asking prices are not included.** Everything here is a reported deal or contract.

    ### How often it is updated
    The Tax Authority refreshes its figures about once a month, and this site collects them again at about the
    same pace. The newest release collected is dated {RELEASE} and was gathered on {pr.day(cover["last_fetched"])}.
    Resale deals run up to {NEWEST}.
    """
        )

    st.caption("[All projects](https://ziondata.link/)")
