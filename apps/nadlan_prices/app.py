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

import sqlite3
from datetime import date as _date

import altair as alt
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
import preview
import pro
import pydeck as pdk
import quality
import sales_breakdown
import site_polish
import streamlit as st
import street_ranks
import tenders
import ui
import urban
import valuation
from db import Store, default_path
from urban import normalize

st.set_page_config(page_title="Israel Property Prices", page_icon="🏠", layout="wide")
# Link preview and the static first-screen shell (preview.py, installed by
# serve.py before Streamlit starts; applying it here too keeps a plain
# `streamlit run app.py` working, with the shell from the first session on).
site_polish.apply(preview.PREVIEW)
# Canonical-site banner: nadlan2 is the main property site now (see README.md "Canonical
# sites"). This site stays live and is not redirected. The banner itself renders below the
# headline price (search "Two Nadlan sites" below) so a phone visitor sees a price first;
# it also needs the coverage counts, which are only known once the data is loaded.

ACCENT = ui.ACCENT
ROOM_LABELS = {"3": "3 rooms", "4": "4 rooms", "5": "5 rooms", "all": "All apartments"}
ISRAEL_VIEW = pdk.ViewState(
    latitude=32.0, longitude=34.95, zoom=6.7 if ui.is_phone() else 7.3, pitch=0
)
MAX_COMPARE = 4

ui.styles()
# Click-time loading banner + dim, so a section switch reacts in the
# browser immediately instead of after the server round trip.
ui.switch_feedback()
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
def _lottery_fetch() -> pd.DataFrame:
    return lotteries.fetch()


def lottery_records() -> tuple[pd.DataFrame | None, str]:
    try:
        return _lottery_fetch(), ""
    except Exception as exc:  # data.gov.il down: the rest of the app still works
        # Not cached: a brief outage must not blank this view for a day.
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


def legend(values, diverging, fmt, domain=None, words=("cheaper", "dearer")) -> None:
    """Gradient bar with direction words + numbers at both ends, and the
    solid-grey no-data swatch named in words (never colour alone)."""
    stops = colors.legend_stops(values, diverging, domain=domain)
    if not stops:
        return
    bar = "".join(f"<div style='background:{c}' aria-hidden='true'></div>" for _, c in stops)
    picks = (0, len(stops) // 2, len(stops) - 1)
    labels = [fmt(stops[i][0]) for i in picks]
    labels[0] = f"{words[0]} \u00b7 {labels[0]}"
    labels[-1] = f"{labels[-1]} \u00b7 {words[1]}"
    spans = "".join(f"<span>{t}</span>" for t in labels)
    st.markdown(
        f"<div class='legend'>{bar}</div><div class='legend-labels'>{spans}</div>"
        "<div class='legend-labels'><span><span aria-hidden='true' style='display:inline-block;width:12px;"
        "height:12px;border-radius:3px;vertical-align:middle;margin-right:4px;"
        "background:#8a8a8a'></span>grey = no data</span></div>",
        unsafe_allow_html=True,
    )


def right(*names: str) -> dict:
    """Right-aligned text columns: tables show formatted text so a missing figure can read "–"."""
    return {n: st.column_config.TextColumn(alignment="right") for n in names}


def centre(*names: str) -> dict:
    """Centred text columns, for numbers in the recent-deals table."""
    return {n: st.column_config.TextColumn(alignment="center") for n in names}


# -- metrics: one place for what can be coloured, sorted and shown ---------------------------------

# Direction: dear/rising/above = red, cheap/falling/below = green.
# Yield and unit counts are reversed: higher = green, lower = red.
METRICS = {
    "price": {"label": "Price", "rent_label": "Monthly rent", "diverging": False,
              "he": "מחיר", "rent_he": "שכר דירה חודשי",
              "words": ("cheaper", "dearer")},
    "change_pct": {"label": "Change over the last year", "diverging": True,
                   "he": "שינוי בשנה האחרונה",
                   "words": ("falling", "rising")},
    "vs_country": {"label": "Against the Israel average", "diverging": True,
                   "he": "מול הממוצע הארצי",
                   "words": ("below average", "above average")},
    "yield": {"label": "Rental yield", "diverging": False, "reverse": True,
              "he": "תשואת שכירות",
              "words": ("lower yield", "higher yield")},
    "units_pipeline": {"label": "Homes in urban renewal (mitar)", "diverging": False,
                       "he": "דירות בהתחדשות עירונית",
                       "reverse": True, "words": ("fewer homes", "more homes")},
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


def metric_label_he(key: str, rent: bool) -> str:
    if rent and key == "price":
        return METRICS[key]["rent_he"]
    return METRICS[key]["he"]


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
    try:
        import freshness

        # Health can be ok while there is no data; say so where monitors read.
        freshness.publish(None, "no price data collected yet", 3600)
    except Exception:  # noqa: BLE001 - freshness must never break the page
        pass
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

_towns_all = places("settlement", "buy", "all", stamp)
COV_TOWNS = int(_towns_all["price"].notna().sum())
COV_HOODS = int(places("neighborhood", "buy", "all", stamp)["price"].notna().sum())
# Headline figure for the first screen: the national average already carried on every
# town row (country_price, all apartments, buy). Same number the "Against the Israel
# average" view divides by, so the headline and the pages below cannot disagree.
_country = _towns_all["country_price"].dropna()
HEADLINE = pr.full_money(_country.iloc[0]) if len(_country) else None

st.title("Israel Property Prices")
st.markdown(
    "<p class='promise'>What homes in Israel really sold for.</p>"
    "<p class='he-under' lang='he' dir='rtl'>מה נמכרו הבתים בישראל — מחירי עסקאות סגורות, ממוצעים לפי יישוב</p>"
    + (
        f"<p class='promise'>Israel average, all apartments: <bdi>{HEADLINE}</bdi> "
        "<span class='he-inline' lang='he' dir='rtl'>ממוצע ארצי, כל הדירות</span></p>"
        if HEADLINE
        else ""
    )
    + f"<p class='fresh'><span class='chip-dot' aria-hidden='true'></span>Data as of {NEWEST} · "
    "published average, last 12 months · Israel Tax Authority (nadlan.gov.il) · "
    "<span class='honesty-badge'>Closed deals only</span></p>",
    unsafe_allow_html=True,
)

# Town search on the first phone screen, above the source detail: picking a
# town opens its Town page (the picker there reseeds from ?town=).
def _quick_town_jump() -> None:
    town_id = st.session_state.get("quick_town")
    if town_id is None:
        return
    st.query_params["town"] = str(int(town_id))
    st.session_state["section"] = "town"
    st.session_state["f_level"] = "settlement"
    for key in list(st.session_state):
        if key.startswith("find_settlement_"):
            del st.session_state[key]


_quick_towns = _towns_all.dropna(subset=["price"]).sort_values("name")
st.selectbox(
    "Search a town",
    _quick_towns["id"].astype(int).tolist(),
    index=None,
    placeholder="Search a town — e.g. Haifa, חיפה",
    format_func=lambda i, names=dict(zip(_quick_towns["id"].astype(int), _quick_towns["name"], strict=True)): pr.town(names[i]),
    key="quick_town",
    on_change=_quick_town_jump,
    help="Type an English or Hebrew name; opens that town's page.",
)

with st.expander("About these figures — source, coverage, and the two Nadlan sites"):
    st.markdown(
        f"<p class='fresh'>Averages from the {RELEASE} release, gathered "
        f"{pr.day(cover['last_fetched'])}; the source does not publish the number of "
        "sales behind this average. Asking prices are not closing prices.</p>",
        unsafe_allow_html=True,
    )
    # Two Nadlan sites, two different measures: say so plainly, with this site's live counts
    # and Nadlan 2's verified coverage (apps/nadlan2/data/meta.json: deals to 2026-09-17,
    # 193 towns with reliable full-year figures — re-check those two numbers if Nadlan 2's
    # data is rebuilt). No redirect: this site stays available.
    st.info(
        "✨ **Two Nadlan sites, different numbers.** This older site shows **averages** for "
        f"{COV_TOWNS:,} towns, from records to {NEWEST}. "
        "[Nadlan 2](https://nadlan2.ziondata.link), the new main version, shows **medians** "
        "for 193 towns with reliable full-year figures, from records to 17 Sep 2026 — so its "
        "figures will not match the averages here. This site stays available for now."
    )
    st.markdown(
        "<p class='he-under' lang='he' dir='rtl'>שני אתרי נדל״ן, מספרים שונים: "
        "האתר הישן הזה מציג ממוצעים, ונדל״ן 2 מציג חציונים "
        "ליותר יישובים ועם רשומות חדשות יותר — לכן המספרים לא יתאימו.</p>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<p class='trust-line'><strong>Source:</strong> Israel Tax Authority (nadlan.gov.il), resale deals via over.org.il "
        f"<span aria-hidden='true'>·</span> <strong>Data as of:</strong> {NEWEST} (figures release {RELEASE}) "
        f"<span aria-hidden='true'>·</span> <strong>Coverage:</strong> {COV_TOWNS:,} of {cover['settlements_known']:,} towns and "
        f"{COV_HOODS:,} of {cover['neighborhoods_known']:,} neighbourhoods have a figure; the rest have too few sales and are not guessed. "
        f"<span aria-hidden='true'>·</span> <strong>Caveat:</strong> declared closed sale prices and reported rents, not asking prices; an average is not an appraisal. "
        "<a href='https://www.nadlan.gov.il/' target='_blank' rel='noopener noreferrer'>Official source: nadlan.gov.il</a></p>"
        "<p class='he-under' lang='he' dir='rtl'>מקור: רשות המסים — עסקאות סגורות · "
        f"מעודכן לתאריך {NEWEST} · כיסוי: ערים ושכונות עם מספיק עסקאות · הסתייגות: מחירים מוצהרים, לא מחיר מבוקש ולא הערכת שווי</p>",
        unsafe_allow_html=True,
    )
page = ui.navigation()

# Two-phase switch: finish a header+nav+placeholder run first so the old
# section leaves the screen, then render the new section over the
# placeholder (see ui.switch_phase). First load renders directly.
_switch = ui.switch_phase(st.session_state, page)
if _switch == "placeholder":
    ui.loading_placeholder(page, hide_stale=ui.PHASE1_HIDE_STALE)
    st.rerun()
_loading_slot = (
    ui.loading_placeholder(page, hide_stale=True) if _switch == "render-after-switch" else None
)

# The choices live in session state, so views without the filter bar still know them.
for _key, _value in (("f_market", "buy"), ("f_level", "settlement"), ("f_rooms", "all")):
    st.session_state.setdefault(_key, _value)
if page in ui.FILTERED:
    with st.container(key="filters"):
        c_market, c_level, c_rooms, c_metric = st.columns([1, 1.7, 1.4, 1.9])
        c_market.segmented_control(
            "Market",
            ["buy", "rent"],
            format_func=lambda m: "Buy" if m == "buy" else "Rent",
            required=True,
            key="f_market",
            persist_state="session",
            label_visibility="collapsed",
        )
        c_level.segmented_control(
            "Areas",
            ["settlement", "neighborhood"],
            format_func=lambda k: "Towns" if k == "settlement" else "Neighbourhoods",
            required=True,
            key="f_level",
            persist_state="session",
            label_visibility="collapsed",
        )
else:
    c_rooms = c_metric = None
market = st.session_state["f_market"]
level = st.session_state["f_level"]
if level == "neighborhood" and not cover["neighborhoods"]:
    if page in ui.FILTERED:
        st.caption("Neighbourhood figures are not available yet; showing towns.")
    level = "settlement"
rent = market == "rent"
room_options = ["all"] if (level == "neighborhood" and rent) else ["all", "3", "4", "5"]
if st.session_state["f_rooms"] not in room_options:
    st.session_state["f_rooms"] = "all"
if c_rooms is not None:
    c_rooms.selectbox(
        "Apartment size",
        room_options,
        format_func=ROOM_LABELS.get,
        key="f_rooms",
        persist_state="session",
        label_visibility="collapsed",
    )
rooms = st.session_state["f_rooms"]
metric_keys = [
    k
    for k in METRICS
    if not (k == "yield" and rent) and not (k == "units_pipeline" and level == "neighborhood")
]
if level == "neighborhood" and rent:  # only one overall rent figure: nothing to compare it with
    metric_keys = ["price"]
# Neighbourhoods open on the change view; towns keep the price view.
default_metric = (
    "change_pct" if level == "neighborhood" and "change_pct" in metric_keys else metric_keys[0]
)
metric_key = f"metric_{level}_{market}"
if st.session_state.get(metric_key) not in metric_keys:
    st.session_state[metric_key] = default_metric
if c_metric is not None and page in ("map", "rankings"):
    c_metric.selectbox(
        "Colour and sort by",
        metric_keys,
        key=metric_key,
        persist_state="session",
        format_func=lambda k: (
            f"{'Sort' if page == 'rankings' else 'Colour'} by: {metric_label(k, rent).lower()}"
        ),
        label_visibility="collapsed",
    )
metric = st.session_state[metric_key]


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

# -- the chosen place ------------------------------------------------------------------------------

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


def town_sales(name: str) -> pd.DataFrame:
    """Apartment sales in one town over the last two years, newest first."""
    if not n_deals:
        return pd.DataFrame()
    since = dealmod.since_months(_date.fromisoformat(newest_deal), 24).isoformat()
    sales = resale_deals(since, str(n_deals))
    return sales[sales["key"] == normalize(name)].sort_values("date", ascending=False)


def town_deal_figures(name: str) -> tuple[float, float, float]:
    """Small-flat share, average and median of recorded apartment deals in the last 12 months."""
    sales = town_sales(name)
    if sales.empty:
        return 0.0, float("nan"), float("nan")
    since_year = dealmod.since_months(_date.fromisoformat(newest_deal), 12)
    recent = sales[sales["date"] >= pd.Timestamp(since_year)]
    size = recent["rooms"].where(recent["rooms"] > 0).dropna()
    share = float((size < 3).mean()) if len(size) >= 30 else 0.0
    amounts = recent["amount"].dropna()
    if amounts.empty:
        return share, float("nan"), float("nan")
    return share, float(amounts.mean()), float(amounts.median())


def sale_rows(sales: pd.DataFrame) -> list[tuple[str, str, str, str]]:
    """Sales as (address, price, date and size, price per m²) for the narrow-screen list."""
    out = []
    for _, s in sales.iterrows():
        address = str(s["addresses"] or "").split(",")[0].strip() or "Address not recorded"
        size = [pr.day(s["date"])]
        if pd.notna(s["rooms"]) and s["rooms"]:
            size.append(f"{s['rooms']:g} rooms")
        if pd.notna(s["area_sqm"]) and s["area_sqm"]:
            size.append(f"{s['area_sqm']:.0f} m²")
        ppm = f"{pr.full_money(s['ppm'])} per m²" if pd.notna(s["ppm"]) else ""
        out.append((pr.iso(address), pr.full_money(s["amount"]), ", ".join(size), ppm))
    return out


def comparable_quarters(series: pd.DataFrame, market_kind: str) -> pd.DataFrame:
    """Leave out points that would mislead: rent before 2022 is a different measure (it jumps by
    two thirds), and a sale quarter under 90 days old is still filling up with late reports."""
    when = pd.to_datetime(series["date"])
    if market_kind == "rent":
        return series[when >= pd.Timestamp("2022-01-01")]
    if newest_deal:
        return series[when <= pd.Timestamp(newest_deal) - pd.DateOffset(days=90)]
    return series


def place_picker() -> pd.Series:
    """The search box for one town or neighbourhood; the address keeps ?town= for sharing."""
    choice = st.selectbox(
        "Search a town" if level == "settlement" else "Search a neighbourhood",
        lookup_names.index.tolist(),
        format_func=lambda i, n=lookup_names: n.loc[i, "disp"],
        key=find_key,
        persist_state="session",
        help="Type an English or Hebrew name.",
    )
    row = lookup_names.loc[choice]
    town_id = str(int(row["id"]))
    if st.query_params.get("town") != town_id:
        st.query_params["town"] = town_id
    return row


def place_card(row: pd.Series, full: bool) -> None:
    """The answer for one place: price, change, against the country and, in full, by size."""
    what = (
        f"Published average {'monthly rent' if rent else 'sale price'}, "
        f"{ROOM_LABELS[rooms].lower()}, last 12 months"
    )
    if pd.notna(row["price_as_of"]):
        what = f"Last known figure, {pr.month(row['price_as_of'])}: no sales in the last year"
    # Period is in the label above; source, release and data-as-of sit beside the
    # figure too, so a town card read on its own still says where its number is from.
    what += (
        f" · Israel Tax Authority release {RELEASE} · data as of {NEWEST} · "
        "sales count behind the average not published"
    )
    chips = ui.change_chip(row["change_pct"]) + ui.against_average(row["vs_country"])
    if full and not rent and pd.notna(row["yield"]):
        if pd.notna(row.get("other_price")):
            chips += (
                f"<span class='chip'>Rental yield {pr.pct(row['yield'], signed=False)} a year · "
                f"rent {pr.money(row['other_price'], True)} a month "
                f"(published average, all sizes, {RELEASE} release)</span>"
            )
        else:
            chips += (
                f"<span class='chip'>Rental yield {pr.pct(row['yield'], signed=False)} a year · "
                "monthly rent not published for this place</span>"
            )
    if pd.notna(row["deals_n"]):
        where = "" if level == "settlement" else " in the town"
        size = "" if rooms == "all" else f", {ROOM_LABELS[rooms].lower()}"
        chips += (
            f"<span class='chip'>{pr.count(row['deals_n'])} recorded sales{where} "
            f"in a year{size}</span>"
        )
    else:
        chips += "<span class='chip'>Recorded sales count not available</span>"
    extra = ""
    if full:
        if any(pd.notna(row[f"p{r}"]) for r in ("3", "4", "5")):
            sizes = db.rooms_table(level, int(row["id"]), market).set_index("rooms")["change_pct"]
            boxes = []
            for r in ("3", "4", "5"):
                moved = sizes.get(r)
                note = ""
                if pd.notna(moved) and round(moved, 1) != 0:
                    way, arrow = ("up", "▲") if moved > 0 else ("down", "▼")
                    note = f"<em class='{way}'>{arrow} {abs(moved):.1f}%</em>"
                boxes.append(
                    f"<div><span>{r} rooms</span><b>{ui.esc(fmt_money(row[f'p{r}'], rent))}</b>{note}</div>"
                )
            extra += "<div class='rooms'>" + "".join(boxes) + "</div>"
        extra += ui.strip(
            df["price"],
            row["price"],
            lambda v: fmt_money(v, rent),
            "towns" if level == "settlement" else "neighbourhoods",
        )
    if full and not rent and rooms == "all" and level == "settlement":
        share, deal_mean, deal_median = town_deal_figures(str(row["name"]))
        if share >= 0.05:
            note = pr.all_sizes_note(row["price"], row["p3"], share, deal_mean, deal_median)
            extra += f"<div class='what' style='margin-top:.6rem'>{ui.esc(note)}</div>"
    price = fmt_money(row["price"], rent) if pd.notna(row["price"]) else "No figure at this size"
    ui.card(row["disp"], price, what, chips, extra)


# -- tabs ------------------------------------------------------------------------------------------


# -- Map -------------------------------------------------------------------------------------------

if True:
    if page == "map":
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
            dom = colors.domain(values, diverging, METRICS[metric].get("reverse", False))  # one domain: polygons, dots, legend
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
                    domain=dom,
                )
                layers.append(
                    pdk.Layer(
                        "GeoJsonLayer",
                        poly_fc,
                        filled=True,
                        stroked=True,
                        pickable=True,
                        get_fill_color="properties.fill",
                        get_line_color=[255, 255, 255, 255],
                        line_width_min_pixels=0.6,
                        auto_highlight=True,
                        highlight_color=[16, 36, 47, 255],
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
                    domain=dom,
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
                            get_line_color=[255, 255, 255, 255],
                            line_width_min_pixels=0.4,
                            auto_highlight=True,
                            highlight_color=[16, 36, 47, 255],
                        )
                    )
                points = shown_df[~covered].dropna(subset=["lat", "lon"]).copy()
            if not points.empty:
                pv = values.reindex(points.index)
                points["rgba"] = colors.scale(pv, diverging, domain=dom)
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
                        get_line_color=[255, 255, 255, 255],
                        line_width_min_pixels=1,
                    )
                )
            chosen = st.session_state.get(find_key)
            if level == "settlement" and chosen in shown_df.index:
                picked_row = shown_df.loc[[chosen]]
                if geo.coverage(picked_row, boundaries()).all():
                    ring = geo.choropleth(
                        picked_row, values.loc[[chosen]], boundaries(), diverging, fmt, tips=tips, domain=dom
                    )
                    layers.append(
                        pdk.Layer(
                            "GeoJsonLayer",
                            ring,
                            filled=False,
                            stroked=True,
                            get_line_color=[16, 36, 47, 255],
                            line_width_min_pixels=3,
                        )
                    )
            deck = pdk.Deck(
                layers=layers,
                initial_view_state=ISRAEL_VIEW,
                map_style=None,
                tooltip={"html": pr.TIP_HTML, "style": pr.TOOLTIP_STYLE},
            )
            row = place_picker()
            side, left = st.columns([1, 1.45])
            with side:
                place_card(row, full=False)
                st.button(
                    "See price history, sizes and recent sales",
                    on_click=ui.go,
                    args=("town",),
                    type="primary",
                    width="stretch",
                )
                top_on_side = st.container()
            with left:
                st.pydeck_chart(deck, height=600)
                st.markdown(f"**{metric_label(metric, rent)}**, {ROOM_LABELS[rooms].lower()} "
                        f"<span class='he-inline' lang='he' dir='rtl'>{metric_label_he(metric, rent)}</span>",
                        unsafe_allow_html=True)
                legend(
                    values,
                    diverging,
                    lambda v: fmt(v).replace(" a month", "").replace(" a year", ""),
                    domain=dom,
                    words=METRICS[metric]["words"],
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
                    f"Grey means no figure. {int(values.notna().sum()):,} of {len(values):,} {n_unit} have one; "
                    f"the middle one is {fmt(values.median())}. The rest have too few sales and are not guessed."
                )
            with (left if ui.is_phone() else top_on_side):
                ranked = shown_df.assign(v=values).dropna(subset=["v"])
                eligible = ranked[ranked["enough"]].sort_values("v", ascending=False)
                st.markdown(f"**Top 5: {metric_label(metric, rent).lower()}**")
                if eligible.empty:
                    st.caption("No place has enough resale deals to be ranked here.")
                else:
                    rows = "".join(
                        f"<li><span>{ui.esc_bidi(r['disp'])}</span><b>{fmt(r['v'])}</b></li>"
                        for _, r in eligible.head(5).iterrows()
                    )
                    st.markdown(f"<ol class='top'>{rows}</ol>", unsafe_allow_html=True)
                with st.expander("How the map and ranking work"):
                    st.caption(
                        f"{n_poly:,} {n_unit} are shaded areas and {len(points):,} {n_dot} "
                        f"{'is' if len(points) == 1 else 'are'} dots (no outline available). "
                        "Colours run from the 5th to the 95th percentile. "
                        + min_deals_note(level, rooms)
                        + f" ({len(ranked) - len(eligible):,} left out.)"
                    )

    # -- Rankings --------------------------------------------------------------------------------------

    if page == "rankings":
        if df.empty:
            st.info("There are no figures for this choice. Try another apartment size.")
        else:
            query = st.text_input(
                "Search by name", "", placeholder="e.g. Haifa, חיפה", key="rank_q", persist_state="session"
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
                f"Showing {len(table):,} places (phone list: first {min(30, len(table)):,}). "
                "Price colour runs solid green (cheaper) to solid red (dearer) across the "
                "places shown. "
                f"Sorted by {metric_label(metric, rent).lower()}. "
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
                ui.phone_rows(
                    "rankings",
                    [
                        (
                            str(r["disp"]),
                            pr.money(r["price"], rent),
                            f"{pr.pct(r['change_pct'])} in a year",
                            f"{pr.count(r['deals_n'])} sales",
                        )
                        for _, r in table.head(30).iterrows()
                    ],
                    fills=colors.rank_scale(table.head(30)["price"]),
                )
                ranked_out = out.style.apply(
                    lambda col: [
                        f"background-color: rgb({r},{g},{b}); color: {ui.ink_on(r, g, b)}; font-weight: 600"
                        for r, g, b, _a in colors.rank_scale(table["price"])
                    ],
                    subset=[price_col],
                )
                with st.container(key="desk_rankings"):
                    st.dataframe(
                        ranked_out,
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

    if page == "place":
        if df.empty:
            st.info("There are no figures for this choice. Try another apartment size.")
        else:
            row = place_picker()
            pid = int(row["id"])
            place_name = row["short"]
            place_card(row, full=True)
            town_deals = town_sales(str(row["name"])) if level == "settlement" else pd.DataFrame()
            latest = town_deals.head(6)
            history_col, sales_col = st.columns([1.55, 1])
            with sales_col:
                if not latest.empty:
                    st.subheader("Latest sales")
                    # The published average above and these recorded deals cover
                    # different sales; say so beside the list, with the deal
                    # count and median together.
                    # Same window and count as the card chip above: 12 months up to
                    # the newest deal overall, every recorded apartment deal counted.
                    since_year = dealmod.since_months(_date.fromisoformat(newest_deal), 12)
                    recent_year = town_deals[town_deals["date"] >= pd.Timestamp(since_year)]
                    amounts = recent_year["amount"].dropna()
                    if len(recent_year):
                        median = f", median {fmt_money(amounts.median())}" if len(amounts) else ""
                        st.caption(
                            f"{len(recent_year):,} recorded deals in the last 12 months "
                            f"(to {pr.day(newest_deal)}, all apartment sizes){median}. "
                            "Recorded deals and the published averages cover different "
                            "sales, so the figures will not match."
                        )
                    st.markdown(
                        "<ul class='rows'>"
                        + "".join(
                            f"<li><span>{ui.esc_bidi(a)}</span><b>{ui.esc(b)}</b><small>{ui.esc_bidi(c)}</small>"
                            f"<small class='r'>{ui.esc_bidi(d)}</small></li>"
                            for a, b, c, d in sale_rows(latest)
                        )
                        + "</ul>",
                        unsafe_allow_html=True,
                    )
                    st.button("All recent sales", on_click=ui.go, args=("sales",), width="stretch")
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
            with history_col:
                st.subheader("Price history")
                since = ui.span_start("chart_span")
                for kind_market, title in (("buy", "Sale price"), ("rent", "Monthly rent")):
                    st.subheader(title)
                    s = history(level, pid, kind_market, rooms, stamp)
                    has_place = (not s.empty) and s["price"].notna().any()
                    has_country = (not s.empty) and s["country_price"].notna().any()
                    if not has_place and not has_country:
                        st.caption("No history for this selection.")
                        continue
                    cols = [c for c, ok in (("price", has_place), ("country_price", has_country)) if ok]
                    s = comparable_quarters(s, kind_market)
                    shown = s.assign(date=pd.to_datetime(s["date"])).loc[
                        lambda t: t["date"] >= since if since is not None else t["date"].notna()
                    ]
                    sentence = ui.takeaway(shown, place_name)
                    if sentence:
                        st.markdown(sentence)
                    ui.price_chart(
                        shown.set_index("date")[cols]
                        .rename(columns={"price": place_name, "country_price": "Israel average"}),
                        kind_market == "rent",
                        [ACCENT, ui.AVERAGE] if has_place else [ui.AVERAGE],
                        height=280,
                    )
                    if not has_place:
                        st.caption("This place has no figures here; only the Israel average is shown.")
                with st.expander("About these charts"):
                    st.caption(
                        "Not adjusted for inflation. From 2021: the published quarterly series (trailing "
                        "average). Before: quarterly medians from the deal archive, scaled to match. Rent "
                        "starts in 2022: earlier rent figures are not comparable. A sale quarter still "
                        "filling up with late reports is left off. Gaps are quarters with no figure."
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
                    with st.expander(f"How reliable is this? {t['grade']}"):
                        st.caption(
                            ", ".join(bits[1:])
                            + ". This count covers only apartment sales with enough detail to price, "
                            "so it is lower than all sales."
                        )
            if level == "settlement" and pd.notna(row["units_pipeline"]):
                if pd.notna(row["median_days"]):
                    st.caption(
                        f"Urban renewal (mitar): {row['units_pipeline']:,.0f} homes in the pipeline, "
                        f"{row['projects_total']:,.0f} projects, median "
                        f"{row['median_days']:,.0f} days from deposit to approval."
                    )
                else:
                    st.caption(
                        f"Urban renewal (mitar): {row['units_pipeline']:,.0f} homes in the pipeline."
                    )

    # -- Compare ---------------------------------------------------------------------------------------

    if page == "compare":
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
                key=f"compare_{level}_{market}_{rooms}", persist_state="session",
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
                ui.phone_rows(
                    "compare",
                    [
                        (
                            str(r["disp"]),
                            pr.money(r["price"], rent),
                            f"{pr.pct(r['change_pct'])} in a year",
                            f"{pr.ratio(r['vs_country'])} the Israel average",
                        )
                        for _, r in sel.iterrows()
                    ],
                )
                with st.container(key="desk_compare"):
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
                    since = ui.span_start("compare_span")
                    together = pd.concat(frames, axis=1).sort_index()
                    together.index = pd.to_datetime(together.index)
                    together = comparable_quarters(
                        together.rename_axis("date").reset_index(), market
                    ).set_index("date")
                    if since is not None:
                        together = together[together.index >= since]
                    ui.price_chart(together, rent, ui.SERIES, height=340)
                if no_history:
                    st.caption("No price history for: " + ", ".join(no_history) + ".")
                st.caption(
                    "Compare the same apartment size in each place. Amounts are nominal ₪, not adjusted for "
                    "inflation. Renewal figures come from a separate registry."
                )

    # -- Extra room ------------------------------------------------------------------------------------

    if page == "rooms":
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
                st.info("There are no figures for this choice yet. Try another apartment size, or switch to Towns.")
            else:
                gap = base.set_index("id")[["disp", "enough", "p3", "p4", "p5"]]
                gap["step_34"] = gap["p4"] - gap["p3"]
                gap["step_45"] = gap["p5"] - gap["p4"]
                gap["pct_34"] = gap["step_34"] / gap["p3"] * 100
                gap = gap.dropna(subset=["step_34"])
                all_n = len(gap)
                with_small_rooms = st.checkbox(
                    "Include places with few resale deals", value=False, key="rooms_small", persist_state="session"
                )
                if not with_small_rooms:
                    gap = gap[gap["enough"]]
                if gap.empty:
                    st.info("Not enough places with both 3 and 4-room figures yet. Include places with few resale deals above, or try Towns.")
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


if True:
    if page == "urban":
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
                index=[pr.town(n).split(" · ")[0] for n in top["name"]],
                name="Homes in pipeline",
            ),
            color=ACCENT,
            horizontal=True,
            sort="-Homes in pipeline",
            height=440,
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

    if page == "lotteries":
        st.markdown(
            "**Discounted new homes (Mechir LaMishtaken), by lottery.** Subsidised prices per m² from the "
            "Housing Ministry (data.gov.il). **Not resale prices**: don't compare them with resale prices elsewhere on this site."
        )
        recs, err = lottery_records()
        if recs is None or recs.empty:
            st.warning(
                "The Housing Ministry's lottery data could not be loaded right now. Please try again later."
                if recs is None
                else "The lottery data is empty right now. Please check back later; resale prices are on the Map view."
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
                dom = colors.domain(values)  # polygons, dots and legend share it
                fc = geo.choropleth(
                    map_towns[covered],
                    values[covered],
                    boundary,
                    False,
                    lambda v: f"₪{v:,.0f} per m² (median)",
                    tips=lot_tips,
                    domain=dom,
                )
                pts = map_towns[~covered].copy()
                pts["rgba"] = colors.scale(pts["median_price_m2"], domain=dom)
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
                            get_line_color=[255, 255, 255, 255],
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
                            get_line_color=[255, 255, 255, 255],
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
                    legend(values, False, lambda v: f"₪{v / 1e3:,.0f}K", domain=dom)
                    st.caption(
                        f"{int(covered.sum()):,} towns are shaded areas and {len(pts):,} are dots. "
                        "Only towns with a discounted lottery are coloured."
                    )
            st.subheader("Towns")
            query = st.text_input("Search towns", "", key="lot_q", persist_state="session")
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
            ui.phone_rows(
                "lotteries",
                [
                    (t["Town"], f"{t['Town median per m²']} per m²", f"{t['Homes offered']} homes", t["Latest lottery"])
                    for t in table.head(25).to_dict("records")
                ],
            )
            st.container(key="desk_lotteries").dataframe(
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

    if page == "deals":
        st.markdown("Every resale declared to the Tax Authority, town by town.")
        if not n_deals:
            st.info("The resale deals are still being loaded. Please check back later.")
        else:
            filters_box = st.expander("Period, rooms and minimum sales")
            c1, c2, c3 = filters_box.columns(3)
            period = c1.selectbox(
                "Period", [12, 24, 36, 60], index=0, format_func=lambda m: f"Last {m} months"
            )
            rooms_pick = c2.selectbox("Rooms", ["All", "2", "3", "4", "5+"])
            min_deals = c3.number_input("Fewest deals to show a place", 1, 100, 5)
            since = dealmod.since_months(_date.fromisoformat(newest_deal), int(period)).isoformat()
            d_all = resale_deals(since, str(n_deals))
            d = d_all
            if rooms_pick != "All":
                d = d[d["rooms"] >= 5] if rooms_pick == "5+" else d[d["rooms"] == float(rooms_pick)]
            if d.empty:
                st.info("No deals match these filters. Widen the period or rooms in the filters above.")
            else:
                places_df = dealmod.by_place(d)
                places_df = places_df[places_df["deals"] >= min_deals]
                recent_tab, rank_tab, map_tab, trend_tab = st.tabs(
                    ["Sales list", "By town", "Map", "Trend"]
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
                            domain=colors.domain(vals),
                        )
                        layers = [
                            pdk.Layer(
                                "GeoJsonLayer",
                                fc,
                                filled=True,
                                stroked=True,
                                pickable=True,
                                get_fill_color="properties.fill",
                                get_line_color=[255, 255, 255, 255],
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
                                f"The other {int((~covered).sum()):,} are listed under Places."
                            )
                        with side:
                            legend(vals, False, lambda v: f"₪{v / 1e3:,.0f}K", domain=colors.domain(vals))
                with rank_tab:
                    kpi = st.columns(4)
                    kpi[0].metric("Sales, all Israel", f"{len(d):,}")
                    kpi[1].metric("Places", f"{len(places_df):,}")
                    kpi[2].metric("Median price per m²", pr.full_money(d["ppm"].median()))
                    kpi[3].metric("Median price", fmt_money(d["amount"].median()))
                    q = st.text_input("Search places", "", key="deal_q", persist_state="session")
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
                        st.info("No place has enough deals to show. Lower the minimum sales in the filters above.")
                    else:
                        names = places_df.sort_values("settlement")
                        lookup = dict(zip(names["key"], names["settlement"], strict=True))
                        pick = st.selectbox(
                            "Place", names["key"].tolist(), format_func=lambda k: pr.town(lookup[k])
                        )
                        qd = dealmod.quarterly(d, pick)
                        if qd.empty:
                            st.info("No deals here in this period. Pick another place, or widen the period above.")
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
                        st.info("No place has enough deals to show. Lower the minimum sales in the filters above.")
                    else:
                        names = places_df.sort_values("settlement")
                        lookup = dict(zip(names["key"], names["settlement"], strict=True))
                        keys = names["key"].tolist()
                        wanted = normalize("תל אביב -יפו")
                        if st.query_params.get("town") and not df.empty:
                            hit = df[df["id"].astype(int).astype(str) == st.query_params["town"]]
                            if len(hit):
                                wanted = normalize(str(hit.iloc[0]["settlement_name"]))
                        pick2 = st.selectbox(
                            "Town",
                            keys,
                            index=keys.index(wanted) if wanted in keys else 0,
                            key="recent_pick", persist_state="session",
                            format_func=lambda k: pr.town(lookup[k]),
                        )
                        place_deals = d[d["key"] == pick2].sort_values("date", ascending=False)
                        town_kpi = st.container()
                        q1, q2 = st.columns([2, 1])
                        text = q1.text_input(
                            "Search address",
                            key="recent_addr", persist_state="session",
                            placeholder="street or street and number, e.g. חרמון 26",
                        )
                        street = q2.selectbox(
                            "Browse by street",
                            [""] + dealmod.streets(place_deals),
                            key="recent_street", persist_state="session",
                            format_func=lambda v: v or "All streets",
                        )
                        with town_kpi:
                            k = st.columns(3)
                            k[0].metric("Sales in this town", f"{len(place_deals):,}")
                            k[1].metric("Median price", fmt_money(place_deals["amount"].median()))
                            k[2].metric("Median per m²", pr.full_money(place_deals["ppm"].median()))
                            st.caption(
                                f"{len(place_deals):,} recorded deals in the last {period} months, "
                                f"median {fmt_money(place_deals['amount'].median())}. Recorded deals "
                                "and the published town averages cover different sales, so the "
                                "figures will not match."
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
                        ui.phone_rows("sales", sale_rows(rec.head(25)))
                        sales_box = st.container(key="desk_sales")
                        registry = sales_box.toggle(
                            "Show land-registry columns", key="recent_registry", persist_state="session"
                        )
                        sales_box.dataframe(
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
                            column_order=None
                            if registry
                            else ["Date", "Address", "Price", "Rooms", "Area", "Price per m²", "Built"],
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

    if page == "history":
        longrun.render()

    if page == "hoods":
        hoods.render()

    if page == "breakdown":
        sales_breakdown.render()


if True:
    if page == "estimate":
        valuation.render()
        st.markdown("### Another view: comparable recent sales")
        pro.render("estimate")

    if page == "pro":
        pro.render("tools")

    if page == "lookup":
        property_lookup.render()

    if page == "tenders":
        tenders.render()

    # -- CBS -------------------------------------------------------------------------------------------

    if page == "cbs":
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
                st.info("The Central Bureau of Statistics returned no data right now. Please try again later.")
            else:
                years = st.slider("Years back", 1, 15, 5)
                start = index["date"].max() - pd.DateOffset(years=years)
                rebased = cbs.rebase(index, start)
                wide = rebased.pivot(index="date", columns="region", values="rebased").rename(
                    columns=pr.district
                )
                long = wide.reset_index().melt("date", var_name="District", value_name="Index")
                st.altair_chart(
                    alt.Chart(long.dropna())
                    .mark_line(strokeWidth=2.5)
                    .encode(
                        x=alt.X("date:T", title=None),
                        y=alt.Y("Index:Q", scale=alt.Scale(zero=False), title=None),
                        color=alt.Color("District:N", legend=alt.Legend(orient="top", title=None)),
                        tooltip=[
                            alt.Tooltip("date:T", title="Month", format="%b %Y"),
                            "District:N",
                            alt.Tooltip("Index:Q", format=".1f"),
                        ],
                    )
                    .properties(height=380),
                    width="stretch",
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


if page == "streets":
    street_ranks.render()


if True:
    if page == "about":
        buy_towns = int(places("settlement", "buy", "all", stamp)["price"].notna().sum())
        buy_hoods = int(places("neighborhood", "buy", "all", stamp)["price"].notna().sum())
        st.markdown(
            f"""
    ### Where the numbers come from
    - **Average prices and rents:** the public Nadlan website of the Israel Tax Authority (nadlan.gov.il). The
      figures are based on reported sales and rental contracts, not asking prices. This site holds the Tax
      Authority's release of {RELEASE}. No open reuse licence was found on nadlan.gov.il
      (checked 29 December 2026), and the general gov.il terms reserve copyright to the State
      of Israel, so no licence is claimed for these figures; the source is credited here and
      beside the figures.
    - **Resale deals:** individual sales declared to the Tax Authority, as republished by over.org.il, from
      {pr.day(first_deal)} to {pr.day(newest_deal)}. They are used for the deal counts, Recent sales, and to decide
      which places have enough sales to be ranked. over.org.il's docs say use is open for any
      purpose, and that high-volume use should keep a local copy (this site does); no named
      licence is stated there.
    - **Town outlines:** © OpenStreetMap contributors (ODbL), simplified. Some West Bank boundaries are contested.
    - **Neighbourhood outlines:** the Israel Mapping Center layer, via over.org.il. The source says the layer is
      for information only and has no legal standing. Neighbourhoods are matched to an outline by town and name
      (allowing for spelling), then by where their point falls. Where one outline holds several of the Tax
      Authority's neighbourhoods, it is shared between them by nearest point, and the tooltip says the outline is
      approximate. The rest appear as dots. The GovMap terms reserve copyright in the layer to
      the Israel Mapping Center and require prior written consent to copy or publish it beyond
      fair-use quotation with the source stated; no such consent is recorded here.
    - **Urban renewal:** mitar.co.il, which compiles the Planning Administration and the Government Urban Renewal
      Authority registries ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Not an official publication.
      Towns are matched by name, so a few towns have no figure.
    - **Discounted lotteries:** the Ministry of Construction and Housing (data.gov.il), for the “Mechir LaMishtaken”
      programme. These are subsidised new homes sold by lottery, not resale prices. Licence as
      published on data.gov.il for that dataset.
    - **Long-run history:** the full Tax Authority deal archive from 1998, as republished by over.org.il, cleaned
      and reduced to medians by locality, district and year. The Audit and downloads section there lists
      every rule and how many sales it removes. Same over.org.il terms as the resale deals above:
      open for any purpose per its docs, no named licence stated.
    - **Price index:** the Central Bureau of Statistics (CBS), api.cbs.gov.il, under the
      [CBS open licence](https://www.cbs.gov.il/en/Pages/Enduser-license.aspx) (version 2.1),
      which allows copying, distribution and derivative works, commercial or not, with the
      source acknowledged and no suggestion of CBS endorsement. Acknowledgement: The Central
      Bureau of Statistics (CBS), price indices, available online at api.cbs.gov.il, copied and
      distributed under the CBS licence linked above.
    - **Town names:** the Central Bureau of Statistics locality list and OpenStreetMap, shown in English and
      Hebrew. District names are bilingual too. The OpenStreetMap part is ODbL; the CBS locality
      list is under the same CBS open licence as the price index above.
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
      not in the public place-level figures. Recent sales shows a price per m² from individual deals, and
      the Lotteries page shows the Ministry's price per m² for new subsidised homes.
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

if _loading_slot is not None:
    _loading_slot.empty()

st.markdown(
    "<p class='foot-note'>Figures are averages of declared sale prices and reported rents from the Israel Tax Authority "
    "(nadlan.gov.il), processed by this site. Closed deals only — asking prices are not closing prices. "
    "Not an appraisal and not advice. "
    "<a href='https://www.nadlan.gov.il/' target='_blank' rel='noopener noreferrer'>Official source: nadlan.gov.il</a></p>",
    unsafe_allow_html=True,
)
st.button("About the data · Method & limitations", on_click=ui.go_view, args=("more", "about"))
st.caption("[All projects](https://ziondata.link/)")
