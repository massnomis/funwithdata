"""Wholesale market: what fruit and vegetables cost at Tzrifin, Israel's main
wholesale market, every market morning (the Ministry of Agriculture's survey),
and how far the supermarket shelf price sits above it."""

from __future__ import annotations

import logging
import os

import altair as alt
import nav
import numpy as np
import pandas as pd
import produce
import streamlit as st
import ui
import wholesale as W

log = logging.getLogger(__name__)
HISTORY_UNAVAILABLE = (
    "The long-term history service isn't responding right now. Try again in a few minutes."
)
from categories import PRODUCE_BY_KEY
from config import AXIS, INK, INK_2, NEUTRAL, SURFACE

WHOLESALE_DOT, SHELF_DOT = NEUTRAL, INK
ALL = "All"


def _mtime(path: str) -> float:
    try:
        return os.path.getmtime(path)
    except OSError:
        return 0.0


@st.cache_data(ttl=900, show_spinner=False)
def _markup(stamp: tuple) -> pd.DataFrame:
    return W.markup(1)


@st.cache_data(ttl=12 * 3600, show_spinner=False)
def _monthly(product_id: int, site: int, day: str) -> pd.DataFrame:
    # A failure is not cached: the caller shows a notice and the next visit asks again.
    return W.monthly_history(product_id, site)


@st.cache_data(ttl=12 * 3600, show_spinner=False)
def _yearly(product_id: int, site: int, day: str) -> pd.DataFrame:
    # A failure is not cached: the caller shows a notice and the next visit asks again.
    return W.yearly_history(product_id, site)


def _label(r) -> str:
    return f"{r['item']} — {r['variety']}" if r["variety"] else r["item"]


def render() -> None:
    ui.page_intro(
        "Wholesale",
        ui.markup(
            "What greengrocers and supermarkets pay for fruit and vegetables at Tzrifin, Israel's "
            "main wholesale market, surveyed every market morning by the Ministry of Agriculture "
            f"(<a href='{W.SOURCE_SITE}' target='_blank'><bdi dir='rtl'>מחירי תוצרת הארץ</bdi></a>), and how far the "
            "supermarket shelf sits above it."
        ),
    )
    lat = W.latest(1)
    if lat.empty:
        st.info(
            "The first wholesale survey is still downloading; it takes under a minute after the "
            "site starts. Refresh shortly.",
            icon="⏳",
        )
        return
    day = W.survey_date(1)
    hist = W.daily(1)
    mk = _markup((_mtime(W.LATEST_FILE), _mtime(produce.PRICES_FILE)))

    _headline(lat, day, mk)
    _market_to_shelf(mk)
    _index()
    _board(hist)
    _movers(lat)
    _history(lat, hist)


# ---------------------------------------------------------------------------


def _headline(lat: pd.DataFrame, day: pd.Timestamp, mk: pd.DataFrame) -> None:
    ix = W.index(1)
    up = int((lat["change"] > 0.5).sum())
    down = int((lat["change"] < -0.5).sum())
    priced = lat.dropna(subset=["change"])
    top = priced.loc[priced["change"].idxmax()] if not priced.empty else None
    low = priced.loc[priced["change"].idxmin()] if not priced.empty else None
    when = day.strftime("%A %-d %B %Y")
    moves = ""
    if top is not None and low is not None:
        moves = (
            f" Biggest climb: <b>{ui.esc(_label(top))}</b> ({ui.esc(ui.pct(top['change']))}); "
            f"biggest drop: <b>{ui.esc(_label(low))}</b> ({ui.esc(ui.pct(low['change']))})."
        )
    if not ix.empty:
        now = float(ix["index"].iloc[-1])
        span = ix["date"].min().strftime("%B %Y")
        ui.hero(
            ui.pct(now - 100),
            "wholesale fruit & veg, against their average since " + span,
            ui.markup(
                f"Tzrifin survey of <b>{ui.esc(when)}</b>: {len(lat)} items. Since the previous "
                f"survey {up} got dearer and {down} cheaper.{moves}"
            ),
        )
    mid = float(mk["markup"].median()) if not mk.empty else np.nan
    ui.stat_tiles(
        [
            (
                "Latest survey",
                day.strftime("%a %-d %b"),
                "Tzrifin wholesale market, published from 06:00, Sunday to Thursday.",
            ),
            ("Items priced", f"{len(lat)}", "Fruit, vegetables and citrus, by variety and size."),
            (
                "Up · down since last survey",
                f"{up} ▲ · {down} ▼",
                "Items whose price moved more than 0.5% since the previous market day.",
            ),
            (
                "Typical shelf markup",
                ui.pct(mid),
                "Median, across the fruit and vegetables sold both ways, of the supermarket price "
                "over the wholesale price.",
            ),
        ]
    )


def _market_to_shelf(mk: pd.DataFrame) -> None:
    ui.section(
        "From market to shelf",
        "The wholesale price at Tzrifin (the week's median) beside the typical supermarket price, "
        "per kilo unless marked per unit. Sorted by the gap.",
    )
    if mk.empty:
        st.caption(
            "Shelf prices are still being collected (In season builds them every few hours)."
        )
        return
    share = float((mk["wholesale"] / mk["shelf"]).median() * 10)
    ui.render_html(
        ui.markup(
            "<div class='note'>Of every <b>₪10</b> paid at the till for these fruits and "
            f"vegetables, the typical wholesale price is about <b>₪{share:.2f}</b>. "
            "<b>Wholesale</b> is what a shop's buyer pays a wholesaler at the market: the median of "
            "the varieties surveyed, each one's median over the last week's market days (class A "
            "where graded). <b>Shelf</b> is, across the supermarkets that sell it, the median of "
            "each store's cheapest fresh version: not organic, not prepared, not cherry tomatoes. "
            "Fresh produce carries no VAT, so the gap pays for transport, sorting, waste, the "
            "shop's costs and its margin, not profit alone. Shops hold a price for weeks, so the "
            "gap moves slowly.</div>"
        )
    )
    ui.legend("", [("Wholesale (Tzrifin)", WHOLESALE_DOT), ("Supermarket shelf", SHELF_DOT)])
    d = mk.copy()
    d["label"] = d["item"] + np.where(d["basis"] == "unit", " (per unit)", "")
    d["mk_txt"] = d["markup"].map(lambda v: ui.pct(v))
    order = d["label"].tolist()
    tip = [
        alt.Tooltip("label:N", title="Item"),
        alt.Tooltip("wholesale:Q", title="Wholesale ₪", format=",.2f"),
        alt.Tooltip("shelf:Q", title="Shelf ₪ (median store)", format=",.2f"),
        alt.Tooltip("mk_txt:N", title="Markup"),
        alt.Tooltip("stores:Q", title="Stores", format=","),
        alt.Tooltip("names:N", title="Wholesale varieties"),
    ]
    base = alt.Chart(d).encode(
        y=alt.Y("label:N", sort=order, title=None, axis=ui._axis_y()), tooltip=tip
    )
    x = alt.X(
        "wholesale:Q",
        title="₪ per kilo (or per unit)",
        scale=alt.Scale(zero=True, nice=True),
        axis=ui._axis_x(format=",.0f"),
    )
    rule = base.mark_rule(color=AXIS, strokeWidth=3, strokeCap="round").encode(x=x, x2="shelf:Q")
    w_dot = base.mark_circle(
        size=95, opacity=1, color=WHOLESALE_DOT, stroke=SURFACE, strokeWidth=2
    ).encode(x="wholesale:Q")
    s_dot = base.mark_circle(
        size=95, opacity=1, color=SHELF_DOT, stroke=SURFACE, strokeWidth=2
    ).encode(x="shelf:Q")
    txt = base.mark_text(align="left", dx=9, color=INK_2, fontSize=11).encode(
        x="shelf:Q", text="mk_txt:N"
    )
    ui._show(alt.layer(rule, w_dot, s_dot, txt).properties(height=24 * len(d) + 50))

    left_out = [
        f"{PRODUCE_BY_KEY[k].en.lower()}{' by the kilo' if k == 'scallion' else ''} ({why})"
        for (k, _), why in W.NOT_COMPARABLE.items()
    ]
    st.caption(
        "Left out because the two prices aren't for the same thing: " + "; ".join(left_out) + "."
    )
    with st.expander("The numbers"):
        st.dataframe(
            d[["label", "wholesale", "shelf", "gap", "markup", "share", "stores", "names"]],
            hide_index=True,
            width="stretch",
            column_config={
                "label": st.column_config.TextColumn("Item"),
                "wholesale": st.column_config.NumberColumn("Wholesale", format="₪%.2f"),
                "shelf": st.column_config.NumberColumn("Shelf", format="₪%.2f"),
                "gap": st.column_config.NumberColumn("Gap", format="₪%.2f"),
                "markup": st.column_config.NumberColumn("Markup", format="%+.0f%%"),
                "share": st.column_config.ProgressColumn(
                    "Wholesale share of shelf", format="%.0f%%", min_value=0, max_value=100
                ),
                "stores": st.column_config.NumberColumn("Stores", format="localized"),
                "names": st.column_config.TextColumn("Wholesale varieties (Hebrew)", width="large"),
            },
        )


def _index() -> None:
    ix = W.index(1)
    if ix.empty or len(ix) < 10:
        return
    ui.section(
        "The wholesale produce index",
        "Each item's price as a share of its own average over the period; the line is the median "
        "across all items on each market day (100 = average). The faint line is the day itself, "
        "the bold one a two-week rolling average.",
    )
    d = ix.copy()
    d["smooth"] = d["index"].rolling(10, min_periods=4).mean()
    tip = [
        alt.Tooltip("date:T", title="Market day", format="%a %-d %b %Y"),
        alt.Tooltip("index:Q", title="Index", format=".1f"),
        alt.Tooltip("products:Q", title="Items priced", format=","),
    ]
    base = alt.Chart(d).encode(
        x=alt.X(
            "date:T",
            title=None,
            axis=ui._axis_x(format="%b %Y", labelAngle=0, grid=False, tickCount="month"),
        )
    )
    raw = base.mark_line(color=NEUTRAL, strokeWidth=1, opacity=0.55).encode(
        y=alt.Y(
            "index:Q",
            title="Index (100 = average)",
            scale=alt.Scale(zero=False),
            axis=ui._axis_x(format=".0f"),
        ),
        tooltip=tip,
    )
    smooth = base.mark_line(color=INK, strokeWidth=2).encode(y="smooth:Q", tooltip=tip)
    ref = (
        alt.Chart(pd.DataFrame({"y": [100]}))
        .mark_rule(color=INK_2, strokeDash=[4, 4], strokeWidth=1)
        .encode(y="y:Q")
    )
    ui._show(alt.layer(ref, raw, smooth).properties(height=260))


def _board(hist: pd.DataFrame) -> None:
    ui.section(
        "Today's prices", "Every item in the latest survey, with the Ministry's own averages."
    )
    c1, c2, c3 = st.columns([1.3, 1.6, 1.6], vertical_alignment="bottom")
    site = c1.selectbox(
        "Market",
        list(W.MARKETS),
        format_func=lambda s: f"{W.MARKETS[s]} ({W.MARKET_NOTES[s]})",
        key="ws_market",
    )
    cat = (
        c2.segmented_control(
            "Category", [ALL, "Vegetables", "Fruit", "Citrus"], default=ALL, key="ws_cat"
        )
        or ALL
    )
    q = c3.text_input("Search", placeholder="tomato, עגבניות, apple…", key="ws_q").strip()
    lat = W.latest(site)
    if lat.empty:
        st.caption("No survey from this market yet.")
        return
    full = st.toggle(
        "All columns",
        key="ws_full",
        help="Adds the three-month trend, the year average, the grade, the unit and the "
        "Hebrew name. The default is the few columns that fit a phone.",
    )
    d = lat.copy()
    if cat != ALL:
        d = d[d["category"] == cat]
    if q:
        ql = q.lower()
        d = d[
            d["item"].str.lower().str.contains(ql, regex=False)
            | d["variety"].str.lower().str.contains(ql, regex=False)
            | d["name"].str.contains(q, regex=False)
        ]
    d["per"] = np.where(d["basis"] == "unit", "unit", "kg")
    # One price per row (the grade shown), so no column is half empty.
    d["grade_txt"] = np.where(
        d["price_a"].notna() & d["price_m"].notna(),
        "Class A · premium " + d["price_m"].map(lambda v: ui.ils(v)),
        d["grade"],
    )
    # Item and variety in one column, and the numbers next to it, so a phone shows
    # them without scrolling sideways.
    d["board_item"] = np.where(d["variety"] != "", d["item"] + " — " + d["variety"], d["item"])
    cols = ["board_item", "price", "change"]
    if full:
        cols += ["vs_month", "vs_year", "per", "grade_txt", "name"]
    config = {
        "board_item": st.column_config.TextColumn("Item", width="medium"),
        "item": st.column_config.TextColumn("Item"),
        "variety": st.column_config.TextColumn("Variety"),
        "name": st.column_config.TextColumn("Hebrew name"),
        "per": st.column_config.TextColumn("Per", width="small"),
        "price": st.column_config.NumberColumn("Price", format="₪%.2f", width="small"),
        "grade_txt": st.column_config.TextColumn("Grade"),
        "change": st.column_config.NumberColumn(
            "Change",
            format="%+.0f%%",
            width="small",
            help="Since the previous market day (against the last day it was priced, for an item "
            "missing that day).",
        ),
        "vs_month": st.column_config.NumberColumn("vs month avg", format="%+.0f%%"),
        "vs_year": st.column_config.NumberColumn("vs year avg", format="%+.0f%%"),
    }
    if site == 1 and not hist.empty:
        today = d["date"].max()
        h = hist[hist["date"] < today]
        is_a = d["grade"] == "Class A"
        last = {
            col: h.dropna(subset=[col]).groupby("product_id")[col].last()
            for col in ("price_a", "price_m")
        }
        prev = np.where(
            is_a, d["product_id"].map(last["price_a"]), d["product_id"].map(last["price_m"])
        )
        d["change"] = d["change"].fillna((d["price"] / prev - 1) * 100)
        recent = hist[hist["date"] >= today - pd.Timedelta(days=90)]
        spark = {
            col: recent.dropna(subset=[col])
            .groupby("product_id")[col]
            .apply(lambda v: [round(float(x), 2) for x in v])
            for col in ("price_a", "price_m")
        }
        d["trend"] = np.where(
            is_a, d["product_id"].map(spark["price_a"]), d["product_id"].map(spark["price_m"])
        )
        if full:
            cols.append("trend")
        config["trend"] = st.column_config.LineChartColumn("Last 3 months", width="medium")
    st.caption(
        f"{W.MARKETS[site]} survey of {W.survey_date(site):%A %-d %B %Y} · {len(d)} items · "
        "₪ per kilo unless per unit · class A is the standard grade, premium (מובחר) the top one."
    )
    st.dataframe(
        d.sort_values(["category", "item", "variety"])[cols],
        hide_index=True,
        width="stretch",
        height=min(38 * len(d) + 40, 560),
        column_config=config,
    )


def _movers(lat: pd.DataFrame) -> None:
    d = lat.dropna(subset=["vs_month"]).copy()
    if len(d) < 6:
        return
    ui.section(
        "Biggest moves this month",
        "Today's price against its average over the past month (the Ministry's own 30-day "
        "average). Green is cheaper than usual, red dearer.",
    )
    d["label"] = d.apply(_label, axis=1).str.slice(0, 46)
    d = d.drop_duplicates("label")
    top = pd.concat([d.nlargest(8, "vs_month"), d.nsmallest(8, "vs_month")]).drop_duplicates(
        "label"
    )
    top = top.sort_values("vs_month", ascending=False)
    ui.diverging_bars(
        top,
        label="label",
        value="vs_month",
        x_title="Against the month's average (%)",
        fmt="+.0f",
        tooltip=[
            alt.Tooltip("label:N", title="Item"),
            alt.Tooltip("price:Q", title="Today ₪", format=",.2f"),
            alt.Tooltip("month:Q", title="Month average ₪", format=",.2f"),
            alt.Tooltip("grade:N", title="Grade"),
        ],
    )


def _history(lat: pd.DataFrame, hist: pd.DataFrame) -> None:
    ui.section("Price history", "Any item's wholesale price, day by day or month by month.")
    opts = lat.sort_values(["item", "variety"])
    labels = {int(r["product_id"]): f"{_label(r)}  ·  {r['name']}" for _, r in opts.iterrows()}
    default = next(
        (pid for pid, lbl in labels.items() if lbl.startswith("🍅") and "greenhouse" in lbl),
        next(iter(labels)),
    )
    c1, c2 = st.columns([2.4, 1.2], vertical_alignment="bottom")
    pid = c1.selectbox(
        "Item",
        list(labels),
        index=list(labels).index(default),
        format_func=labels.get,
        key="ws_item",
    )
    view = (
        c2.segmented_control(
            "Show",
            ["Daily, past year", "Monthly, two years", "Yearly, about six years"],
            default="Daily, past year",
            key="ws_view",
        )
        or "Daily, past year"
    )
    if view.startswith("Daily"):
        h = hist[hist["product_id"] == pid]
        when_fmt, title = "%a %-d %b %Y", "Market day"
    elif view.startswith("Monthly"):
        try:
            h = _monthly(pid, 1, str(W.survey_date(1).date()))
        except Exception:
            log.exception("wholesale monthly history for %s failed", pid)
            st.caption(HISTORY_UNAVAILABLE)
            return
        when_fmt, title = "%B %Y", "Month"
    else:
        try:
            h = _yearly(pid, 1, str(W.survey_date(1).date()))
        except Exception:
            log.exception("wholesale yearly history for %s failed", pid)
            st.caption(HISTORY_UNAVAILABLE)
            return
        when_fmt, title = "%Y", "Year"
    if h.empty:
        st.caption("No history for this item yet.")
        return
    long = h.melt(
        id_vars="date", value_vars=["price_a", "price_m"], var_name="grade", value_name="price"
    ).dropna(subset=["price"])
    long["grade"] = long["grade"].map({"price_a": "Class A", "price_m": "Premium"})
    grades = [g for g in ("Class A", "Premium") if g in set(long["grade"])]
    ui.legend(
        "",
        [
            (g, c)
            for g, c in zip(("Class A", "Premium"), (INK, NEUTRAL), strict=True)
            if g in grades
        ],
    )
    chart = (
        alt.Chart(long)
        .mark_line(
            strokeWidth=2,
            point=alt.OverlayMarkDef(size=18) if view != "Daily, past year" else False,
        )
        .encode(
            x=alt.X(
                "date:T",
                title=None,
                axis=ui._axis_x(
                    format="%Y" if view.startswith("Yearly") else "%b %Y",
                    labelAngle=0,
                    grid=False,
                    # Whole months only, or Vega can label one month twice.
                    tickCount=(
                        "month"
                        if view == "Daily, past year"
                        else "year"
                        if view.startswith("Yearly")
                        else {"interval": "month", "step": 3}
                    ),
                ),
            ),
            y=alt.Y(
                "price:Q", title="₪", scale=alt.Scale(zero=False), axis=ui._axis_x(format=",.2f")
            ),
            color=alt.Color(
                "grade:N",
                scale=alt.Scale(domain=["Class A", "Premium"], range=[INK, NEUTRAL]),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("date:T", title=title, format=when_fmt),
                alt.Tooltip("grade:N", title="Grade"),
                alt.Tooltip("price:Q", title="₪", format=",.2f"),
            ],
        )
        .properties(height=280)
    )
    ui._show(chart)
    key = lat.loc[lat["product_id"] == pid, "key"]
    if not key.empty and key.iloc[0]:
        # Opens In season on this item (its ?item= link), not on the first one.
        st.page_link(
            nav.page("season"),
            label="See this item at every supermarket on In season",
            icon=":material/nutrition:",
            query_params={"item": key.iloc[0]},
        )
