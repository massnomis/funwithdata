"""Exotic fruit: dragon fruit, mango, passion fruit, lychee and the rest, with more market
detail than In season gives them: each chain's and store's price, which chains carry
which fruit, the wholesale price at each market and the markup to the shelf, the price
trend and season, and where each is cheapest right now. Data work is in exotic.py."""

from __future__ import annotations

import calendar

import altair as alt
import data as D
import exotic as E
import nav
import numpy as np
import pandas as pd
import produce as P
import streamlit as st
from views import rows
import ui
import wholesale as W
from categories import PRODUCE_BY_KEY
from config import CANONICAL_RAMP, FAINT_SERIES, INK, INK_2, MUTED_SERIES, SERIES_1, SURFACE

from views.season import _calendar, _date_axis, _months_text

MONTHS = [calendar.month_abbr[m] for m in range(1, 13)]
TREND_RANGES = {"Month": 31, "3 months": 92, "Year": 366, "All": None}
TREND_SERIES = ("Typical store", "Cheapest chain", "Tzrifin market", "Jerusalem market")
NOT_PRICED = (
    "isn't in the chains' price files right now: none of the stores we price lists it "
    "as a fresh fruit today."
)


def _store(r) -> str:
    """A fruit's cheapest store, named in English where the app knows the town."""
    return ui.store_text(r["cheapest_store_banner"], r["cheapest_store"], r["cheapest_store_city"])


def _unit(basis: object) -> str:
    return "unit" if basis == "unit" else "kg"


# ---------------------------------------------------------------------------
#  Data for the page (cached by the modules underneath; cheap to call again)
# ---------------------------------------------------------------------------


def _frames():
    summ = P.summary()
    line = E.lineup(summ)
    prices = P.prices()
    std = P.main_basis(P.standard())
    std = std[std["key"].isin(E.EXOTIC_KEYS)] if not std.empty else std
    market = E.market_prices({site: W.latest(site) for site in E.MARKETS})
    shelf = E.shelf_floor(prices)
    return line, prices, std, market, E.markups(market, shelf)


def _market_row(market: pd.DataFrame, key: str, basis: str, site: int = 1):
    m = market[(market["key"] == key) & (market["site"] == site)]
    if m.empty:
        return None
    same = m[m["basis"] == basis]
    return (same if not same.empty else m).iloc[0]


# ---------------------------------------------------------------------------
#  Cards
# ---------------------------------------------------------------------------


def _card(r, market: pd.DataFrame, marks: pd.DataFrame) -> ui.Markup:
    head = (
        f"<div class='top'><span class='emo'>{ui.esc(r['emoji'])}</span>"
        f"<span class='badge {'low' if r['key'] == E.FEATURED_FIRST else 'flat'}'>"
        f"{'featured' if r['key'] == E.FEATURED_FIRST else ui.esc(_months_text(r['months']))}"
        "</span></div>"
        f"<div class='name'>{ui.esc(r['item'])} <span style='color:{INK_2};font-weight:500'>· "
        f"{ui.rtl(r['he'])}</span></div>"
    )
    if not r["priced"]:
        tz = market[(market["key"] == r["key"]) & (market["site"] == 1)]
        tail = (
            f"Tzrifin market {ui.ils(tz.iloc[0]['wholesale'])}/{_unit(tz.iloc[0]['basis'])}"
            if not tz.empty
            else "not surveyed at the wholesale markets either"
        )
        return ui.markup(
            f"<div class='card'>{head}<div class='price'>not on sale<small> in today's price files</small></div>"
            f"<div class='where'>{ui.esc(tail)}</div></div>"
        )
    unit = _unit(r["basis"])
    tz = _market_row(market, r["key"], r["basis"])
    mk = marks[(marks["key"] == r["key"]) & (marks["site"] == 1)] if not marks.empty else marks
    market_txt = (
        f"Tzrifin {ui.ils(tz['wholesale'])}/{_unit(tz['basis'])}"
        + (
            f" · shelf {ui.pct(mk.iloc[0]['markup'])} over it"
            if not mk.empty and np.isfinite(mk.iloc[0]["markup"])
            else ""
        )
        if tz is not None
        else "not surveyed at the markets"
    )
    return ui.markup(
        f"<div class='card'>{head}"
        f"<div class='price'>{ui.ils(r['typical'])}<small> /{unit} typical</small></div>"
        f"<div class='where'>cheapest now <b>{ui.esc(_store(r))}</b> {ui.ils(r['min'])}"
        f"<br>{ui.esc(market_txt)}</div></div>"
    )


# ---------------------------------------------------------------------------
#  Sections
# ---------------------------------------------------------------------------


def _cheapest_now(line: pd.DataFrame, market: pd.DataFrame) -> None:
    ui.section(
        "Where it's cheapest right now",
        "Each fruit's cheapest store and cheapest chain today, beside the typical price "
        "across all stores and the latest wholesale price at Tzrifin.",
    )
    priced = line[line["priced"]].copy()
    if priced.empty:
        st.caption("None of the exotic fruit is priced yet.")
        return
    priced["unit"] = priced["basis"].map(_unit)
    priced["tzrifin"] = [
        E.market_cell(market, k, b) for k, b in zip(priced["key"], priced["basis"], strict=True)
    ]
    priced["store"] = [
        ui.store_text(b, s, c)
        for b, s, c in zip(
            priced["cheapest_store_banner"],
            priced["cheapest_store"],
            priced["cheapest_store_city"],
            strict=True,
        )
    ]
    st.dataframe(
        priced[
            [
                "label",
                "unit",
                "min",
                "store",
                "cheapest_brand",
                "cheapest_brand_price",
                "typical",
                "tzrifin",
                "stores",
            ]
        ],
        hide_index=True,
        column_config={
            "label": "Fruit",
            "unit": "Per",
            "min": st.column_config.NumberColumn("Cheapest store", format="₪%.2f"),
            "store": st.column_config.TextColumn("…which is", width="large"),
            "cheapest_brand": "Cheapest chain",
            "cheapest_brand_price": st.column_config.NumberColumn("…typical there", format="₪%.2f"),
            "typical": st.column_config.NumberColumn("Typical, all stores", format="₪%.2f"),
            "tzrifin": st.column_config.TextColumn(
                "Tzrifin market",
                help="Same unit as the shop price, or marked /kg when the market only prices it by the kilo.",
            ),
            "stores": st.column_config.NumberColumn("Stores", format="localized"),
        },
    )
    missing = line.loc[~line["priced"], "item"].tolist()
    if missing:
        st.caption("Not in today's price files: " + ", ".join(missing) + ".")


def _price_range(line: pd.DataFrame) -> None:
    priced = line[line["priced"]]
    for unit in ("kg", "unit"):
        d = priced[priced["basis"] == unit].sort_values("typical")
        if d.empty:
            continue
        if unit == "unit":
            st.markdown("**Sold by the fruit**")
        ui.range_chart(
            d,
            label="label",
            low="cheapest_brand_price",
            mid="typical",
            high="dearest_brand_price",
            x_title=f"Price per {unit} (₪)",
            mid_suffix=f"/{unit}",
            tooltip=[
                alt.Tooltip("item:N", title="Fruit"),
                alt.Tooltip("typical:Q", title=f"Typical per {unit} (₪)", format=",.2f"),
                alt.Tooltip("cheapest_brand:N", title="Cheapest chain"),
                alt.Tooltip("cheapest_brand_price:Q", title="…its typical (₪)", format=",.2f"),
                alt.Tooltip("dearest_brand:N", title="Dearest chain"),
                alt.Tooltip("dearest_brand_price:Q", title="…its typical (₪)", format=",.2f"),
                alt.Tooltip("stores:Q", title="Stores", format=","),
            ],
        )


def _market_to_shelf(market: pd.DataFrame, marks: pd.DataFrame, line: pd.DataFrame) -> None:
    ui.section(
        "From market to shelf",
        ui.markup(
            "Wholesale price (Tzrifin daily, Jerusalem weekly) beside the median shelf price. Source: "
            f"<a href='{W.SOURCE_SITE}' target='_blank'>prices.moag.gov.il</a>."
        ),
    )
    if market.empty:
        st.info(
            "None of the exotic fruit is in the latest wholesale surveys, or the survey "
            "hasn't been fetched yet. Markups show here once it is.",
            icon=":material/agriculture:",
        )
        return
    good = marks.dropna(subset=["markup"]) if not marks.empty else marks
    tz = good[good["site"] == 1] if not good.empty else good
    if not tz.empty:
        tz = tz.assign(item=tz["key"].map(lambda k: PRODUCE_BY_KEY[k].label))
        ui.hbar_chart(
            tz,
            label="item",
            value="markup",
            value_title="Shelf price over the Tzrifin wholesale price (%)",
            fmt="+.0f",
            axis_fmt="~s",
            tooltip=[
                alt.Tooltip("item:N", title="Fruit"),
                alt.Tooltip("wholesale:Q", title="Tzrifin (₪)", format=",.2f"),
                alt.Tooltip("shelf:Q", title="Shelf (₪)", format=",.2f"),
                alt.Tooltip("markup:Q", title="Markup (%)", format="+.0f"),
                alt.Tooltip("share:Q", title="Market's share of shelf price (%)", format=".0f"),
            ],
        )
    table = market.merge(
        marks[["site", "key", "basis", "shelf", "markup", "note"]]
        if not marks.empty
        else pd.DataFrame(columns=["site", "key", "basis", "shelf", "markup", "note"]),
        on=["site", "key", "basis"],
        how="left",
    )
    table["fruit"] = table["key"].map(lambda k: PRODUCE_BY_KEY[k].label)
    table["unit"] = table["basis"].map(_unit)
    table = table.sort_values(["key", "site"])
    for col in ("wholesale", "shelf"):
        table[col] = table[col].map(E.money_cell)
    for col in ("vs_year", "markup"):
        table[col] = table[col].map(E.pct_cell)
    table["varieties"] = table["varieties"].map(lambda v: "—" if pd.isna(v) else f"{int(v)}")
    table["note"] = table["note"].map(lambda v: "" if pd.isna(v) else str(v))
    st.dataframe(
        table[
            [
                "fruit",
                "market",
                "unit",
                "wholesale",
                "varieties",
                "vs_year",
                "shelf",
                "markup",
                "date",
                "note",
            ]
        ],
        hide_index=True,
        column_config={
            "fruit": "Fruit",
            "market": "Market",
            "unit": "Per",
            "wholesale": st.column_config.TextColumn("Wholesale"),
            "varieties": st.column_config.TextColumn("Varieties"),
            "vs_year": st.column_config.TextColumn("vs. its year average"),
            "shelf": st.column_config.TextColumn("Shelf"),
            "markup": st.column_config.TextColumn("Markup"),
            "date": st.column_config.DateColumn("Survey", format="D MMM"),
            "note": st.column_config.TextColumn("Why no markup", width="medium"),
        },
    )
    surveyed = set(market["key"])
    absent = line.loc[~line["key"].isin(surveyed), "item"].tolist()
    if absent:
        st.caption(
            "Not in either market's latest survey, so no wholesale price: "
            + ", ".join(absent)
            + "."
        )


def _who_carries(prices: pd.DataFrame, line: pd.DataFrame) -> None:
    ui.section(
        "Who carries what",
        "Share of each chain's stores that sell the fruit fresh today. Chains with the "
        "widest exotic range first.",
    )
    carry = E.carriers(prices)
    if carry.empty:
        st.caption("No store carries any of these yet.")
        return
    prof = E.chain_profile(carry)
    keep = prof[prof["fruits"] >= 2]["brand"].tolist() or prof["brand"].tolist()
    carry = carry[carry["brand"].isin(keep)]
    carry = carry.assign(item=carry["key"].map(lambda k: PRODUCE_BY_KEY[k].label))
    y_order = [lbl for lbl in line["label"] if lbl in set(carry["item"])]
    chart = (
        alt.Chart(carry)
        .mark_rect(cornerRadius=3, stroke=SURFACE, strokeWidth=2)
        .encode(
            x=alt.X(
                "brand:N",
                sort=keep,
                title=None,
                axis=alt.Axis(
                    labelColor=INK,
                    labelAngle=-38,
                    labelLimit=190,
                    ticks=False,
                    domain=False,
                    orient="top",
                    labelFontSize=11,
                ),
            ),
            y=alt.Y("item:N", sort=y_order, title=None, axis=ui._axis_y()),
            color=alt.Color(
                "share:Q",
                scale=alt.Scale(domain=[0, 100], range=list(reversed(CANONICAL_RAMP))),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("item:N", title="Fruit"),
                alt.Tooltip("brand:N", title="Chain"),
                alt.Tooltip("stores:Q", title="Stores selling it", format=","),
                alt.Tooltip("chain_stores:Q", title="…of the chain's stores priced", format=","),
                alt.Tooltip("share:Q", title="Share (%)", format=".0f"),
            ],
        )
        .properties(height=max(220, 27 * len(y_order) + 150))
    )
    ui._show(chart)
    ui.ramp_legend("Share of the chain's stores", "few", "many \u00b7 all", tuple(reversed(CANONICAL_RAMP)))
    top = prof.iloc[0]
    st.caption(
        f"Widest range: {top['brand']}, with {int(top['fruits'])} of the {int(top['of'])} "
        "fruits on this page in at least one store. A blank cell: the chain sells none of it fresh."
    )


def _seasons(line: pd.DataFrame) -> None:
    ui.section(
        "Seasons",
        "The usual Israeli harvest for each (approximate: much of it is imported or stored "
        "the rest of the year). The outlined column is this month.",
    )
    _calendar(line.sort_values("item"))


# ---------------------------------------------------------------------------
#  Look closer: one fruit
# ---------------------------------------------------------------------------


def _follow_link(keys: list[str]) -> None:
    pre = st.query_params.get("fruit")
    if pre in keys and pre != st.session_state.get("ex_linked"):
        st.session_state["ex_linked"] = pre
        st.session_state["ex_fruit"] = pre


def _write_link() -> None:
    if st.session_state.get("ex_fruit"):
        st.query_params["fruit"] = st.session_state["ex_fruit"]


def _trend_chart(key: str, basis: str, unit: str) -> None:
    shelf = E.shelf_trend(P.history(), key, basis)
    frames = [shelf.rename(columns={"typical": TREND_SERIES[0], "cheapest_chain": TREND_SERIES[1]})]
    for site, name in ((1, TREND_SERIES[2]), (2, TREND_SERIES[3])):
        t = E.market_trend(W.series(W.daily(site)), key, basis)
        frames.append(t.rename(columns={"wholesale": name}))
    frames = [f.set_index("date") for f in frames if not f.empty]
    if not frames:
        st.caption(
            "No price history yet. The shelf history grows by one point a day; the market's "
            "comes from the Ministry's stored surveys."
        )
        return
    wide = pd.concat(frames, axis=1, sort=True).reset_index().rename(columns={"index": "date"})
    rng = (
        st.segmented_control(
            "Range",
            list(TREND_RANGES),
            default="Year",
            key=f"ex_range_{key}",
            label_visibility="collapsed",
        )
        or "Year"
    )
    days = TREND_RANGES[rng]
    if days is not None:
        wide = wide[wide["date"] >= pd.Timestamp(D.now_il().date()) - pd.Timedelta(days=days)]
    cols = [c for c in TREND_SERIES if c in wide]
    long = wide.melt(id_vars=["date"], value_vars=cols, var_name="series", value_name="price")
    long = long.dropna(subset=["price"])
    if long.empty:
        st.caption("No prices in this range. Try a longer range.")
        return
    shown = [s for s in TREND_SERIES if s in set(long["series"])]
    span = max(1, (long["date"].max() - long["date"].min()).days)
    ticks, fmt = _date_axis(span)
    legend = alt.Legend(orient="top", title=None, labelColor=INK, values=shown)
    chart = (
        alt.Chart(long)
        .mark_line(strokeWidth=2, point=bool(long.groupby("series")["date"].nunique().max() <= 31))
        .encode(
            x=alt.X(
                "date:T",
                title=None,
                axis=ui._axis_x(format=fmt, labelAngle=0, grid=False, tickCount=ticks),
            ),
            y=alt.Y("price:Q", title=f"₪ per {unit}", axis=ui._axis_x(format=",.2f")),
            color=alt.Color(
                "series:N",
                scale=alt.Scale(
                    domain=list(TREND_SERIES), range=[MUTED_SERIES, SERIES_1, INK_2, FAINT_SERIES]
                ),
                legend=legend,
            ),
            strokeDash=alt.StrokeDash(
                "series:N",
                scale=alt.Scale(domain=list(TREND_SERIES), range=[[1, 0], [1, 0], [5, 4], [2, 2]]),
                legend=legend,
            ),
            tooltip=[
                alt.Tooltip("date:T", title="Day", format="%a %d %b %Y"),
                alt.Tooltip("series:N", title=""),
                alt.Tooltip("price:Q", title="₪", format=",.2f"),
            ],
        )
        .properties(height=300)
    )
    ui._show(chart)
    st.caption(
        "Shelf lines: the daily snapshot of every store's everyday variety. Market lines: the "
        "Ministry of Agriculture's price (median over the surveyed varieties)."
    )


def _season_tab(key: str, basis: str, unit: str) -> None:
    p = PRODUCE_BY_KEY[key]
    trend = E.market_trend(W.series(W.daily(1)), key, basis)
    months = E.market_months(trend)
    low = E.cheapest_months(months)
    st.markdown(
        f"**Usual Israeli harvest:** {_months_text(p.months)}"
        + (
            f" · **cheapest at Tzrifin in:** {', '.join(calendar.month_name[m] for m in low)}"
            if low
            else ""
        )
    )
    if months.empty:
        st.caption(
            "Not enough market days stored to show the price month by month. The harvest "
            "months above come from the produce catalogue."
        )
        return
    months = months.assign(
        m=months["month"].map(lambda m: MONTHS[m - 1]),
        cheap=months["month"].isin(low).map({True: "Cheapest months", False: "Other months"}),
    )
    chart = (
        alt.Chart(months)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X("m:N", sort=MONTHS, title=None, axis=ui._axis_x(labelAngle=0, grid=False)),
            y=alt.Y("price:Q", title=f"Tzrifin ₪ per {unit}", axis=ui._axis_x(format=",.0f")),
            color=alt.Color(
                "cheap:N",
                scale=alt.Scale(
                    domain=["Cheapest months", "Other months"], range=[SERIES_1, MUTED_SERIES]
                ),
                legend=alt.Legend(orient="top", title=None, labelColor=INK),
            ),
            tooltip=[
                alt.Tooltip("m:N", title="Month"),
                alt.Tooltip("price:Q", title="Median ₪", format=",.2f"),
                alt.Tooltip("vs:Q", title="vs. all months (%)", format="+.0f"),
                alt.Tooltip("days:Q", title="Market days"),
            ],
        )
        .properties(height=240)
    )
    ui._show(chart)


def _store_map(std: pd.DataFrame, key: str, typical: float, unit: str) -> None:
    """Which towns stock the fruit, and at what typical price."""
    g = std[std["key"] == key]
    if g.empty or not np.isfinite(typical) or typical <= 0:
        st.caption("No store prices to map yet.")
        return
    g = g.assign(vs=(g["price"] / typical - 1) * 100)
    if not ui.gap_map(
        g,
        key=f"ex_map_{key}",
        title=f"Typical price per {unit} in the area",
        typical=typical,
        unit=f"/{unit}",
    ):
        st.caption("None of these stores is in a mapped town.")
        return
    st.caption(
        f"{g['store_id'].nunique():,} stores sell it. Hover an area for its typical and cheapest "
        "price and how many stores it covers."
    )


def _detail(line: pd.DataFrame, std: pd.DataFrame, market: pd.DataFrame, marks) -> None:
    ui.section(
        "Look closer",
        "Pick a fruit: every chain's and store's price, the markets, the trend and the season.",
    )
    keys = line["key"].tolist()
    _follow_link(keys)
    st.session_state.setdefault("ex_fruit", E.FEATURED_FIRST)
    labels = line.set_index("key")["label"]
    key = st.selectbox(
        "Fruit",
        keys,
        format_func=lambda k: (
            labels[k] + ("" if line.set_index("key").loc[k, "priced"] else " (not on sale)")
        ),
        key="ex_fruit",
        on_change=_write_link,
        label_visibility="collapsed",
    )
    r = line.set_index("key").loc[key]
    p = PRODUCE_BY_KEY[key]
    if not r["priced"]:
        ui.product_card(
            f"{p.en} · {p.he}",
            ui.markup(f"Usual Israeli season: <b>{_months_text(p.months)}</b>"),
            p.emoji,
        )
        st.info(
            f"{p.en} {NOT_PRICED} It's searched for under "
            + ", ".join(f"“{q}”" for q in p.queries)
            + " every week, so it shows up here once a chain lists it.",
            icon=":material/search_off:",
        )
        mk = market[market["key"] == key]
        if not mk.empty:
            st.markdown("**At the wholesale markets**")
            st.dataframe(
                mk[["market", "basis", "wholesale", "varieties", "date"]],
                hide_index=True,
                column_config={
                    "market": "Market",
                    "basis": "Per",
                    "wholesale": st.column_config.NumberColumn("Wholesale", format="₪%.2f"),
                    "varieties": "Varieties",
                    "date": st.column_config.DateColumn("Survey", format="D MMM"),
                },
            )
        else:
            st.caption("It isn't in the latest wholesale market surveys either.")
        _season_tab(key, "kg", "kg")
        return

    unit = _unit(r["basis"])
    ui.product_card(
        f"{p.en} · {p.he}",
        ui.markup(
            f"Usual Israeli season: <b>{_months_text(p.months)}</b> · sold at "
            f"{int(r['stores']):,} stores of {int(r['chains'])} chains · priced per {unit}"
        ),
        p.emoji,
    )
    tz = _market_row(market, key, r["basis"])
    mk = marks[(marks["key"] == key) & (marks["site"] == 1)] if not marks.empty else marks
    markup_val = mk.iloc[0]["markup"] if not mk.empty else np.nan
    ui.stat_tiles(
        [
            (
                f"Typical per {unit}",
                ui.ils(r["typical"]),
                "Median over every store's everyday variety.",
            ),
            (
                "Cheapest store now",
                ui.ils(r["min"]),
                _store(r),
            ),
            ("Cheapest chain", ui.ils(r["cheapest_brand_price"]), r["cheapest_brand"]),
            (
                "Tzrifin market",
                f"{ui.ils(tz['wholesale'])}/{_unit(tz['basis'])}" if tz is not None else "—",
                (
                    f"Shelf is {ui.pct(markup_val)} over it."
                    if np.isfinite(markup_val)
                    else "No like-for-like markup."
                )
                if tz is not None
                else "Not in the latest wholesale survey.",
            ),
        ]
    )
    c_q, c_b, _ = st.columns([1, 1.3, 3], vertical_alignment="bottom")
    qty = c_q.number_input(
        "Kilos" if unit == "kg" else "Units",
        0.25 if unit == "kg" else 1.0,
        30.0,
        1.0,
        0.25 if unit == "kg" else 1.0,
        key=f"ex_qty_{key}",
    )
    if c_b.button(
        "Add to basket", icon=":material/add_shopping_cart:", key=f"ex_add_{key}", width="stretch"
    ):
        nav.basket_add_produce(key, p.label, float(qty))
        st.toast(f"Added {p.label}", icon=":material/shopping_cart:")

    tabs = st.tabs(["By chain", "Stores", "Map", "Markets", "Trend", "Season", "Varieties"])
    with tabs[0]:
        by_chain = E.chain_prices(std, key)
        by_chain["store"] = [
            ui.store_text(b, s, c)
            for b, s, c in zip(by_chain["banner"], by_chain["store"], by_chain["city"], strict=True)
        ]
        ui.range_chart(
            by_chain,
            label="brand",
            x_title=f"Price per {unit} (₪)",
            reference=r["typical"],
            mid_suffix=f"/{unit}",
            tooltip=[
                alt.Tooltip("brand:N", title="Chain"),
                alt.Tooltip("stores:Q", title="Stores", format=","),
                alt.Tooltip("min:Q", title="Cheapest store (₪)", format=",.2f"),
                alt.Tooltip("store:N", title="…which is"),
                alt.Tooltip("median:Q", title="Typical (₪)", format=",.2f"),
                alt.Tooltip("max:Q", title="Dearest store (₪)", format=",.2f"),
                alt.Tooltip("vs:Q", title="vs. typical (%)", format="+.1f"),
            ],
        )
    with tabs[1]:
        g = std[std["key"] == key]
        towns = sorted(g["city"].dropna().loc[lambda s: s != ""].unique().tolist())
        town = st.selectbox(
            "Town",
            ["Anywhere"] + towns,
            key=f"ex_town_{key}",
            format_func=lambda t: t if t == "Anywhere" else ui.town_text(t),
        )
        rows = E.store_prices(std, key, None if town == "Anywhere" else town).head(60)
        rows = rows.assign(city=rows["city"].map(ui.town_text))
        st.dataframe(
            rows[["price", "name", "banner", "store_name", "city", "updated"]],
            hide_index=True,
            column_config={
                "price": st.column_config.NumberColumn(f"Per {unit}", format="₪%.2f"),
                "name": "Sold as",
                "banner": "Banner",
                "store_name": "Store",
                "city": "Town",
                "updated": st.column_config.DatetimeColumn("Price set", format="D MMM"),
            },
        )
        st.caption(f"{len(g):,} stores sell it; the 60 cheapest are listed.")
    with tabs[2]:
        _store_map(std, key, r["typical"], unit)
    with tabs[3]:
        cols = ["site", "basis", "shelf", "markup", "note"]
        mk_all = marks[marks["key"] == key][cols] if not marks.empty else pd.DataFrame(columns=cols)
        rows = market[market["key"] == key].merge(mk_all, on=["site", "basis"], how="left")
        if rows.empty:
            st.caption(f"{p.en} isn't in either market's latest wholesale survey.")
        else:
            rows = rows.copy()
            rows["vs_year"] = rows["vs_year"].map(E.pct_cell)
            st.dataframe(
                rows[
                    [
                        "market",
                        "basis",
                        "wholesale",
                        "low",
                        "high",
                        "varieties",
                        "vs_year",
                        "date",
                        "names",
                    ]
                ],
                hide_index=True,
                column_config={
                    "market": "Market",
                    "basis": "Per",
                    "wholesale": st.column_config.NumberColumn("Wholesale", format="₪%.2f"),
                    "low": st.column_config.NumberColumn("Cheapest variety", format="₪%.2f"),
                    "high": st.column_config.NumberColumn("Dearest variety", format="₪%.2f"),
                    "varieties": "Varieties",
                    "vs_year": st.column_config.TextColumn("vs. year average"),
                    "date": st.column_config.DateColumn("Survey", format="D MMM"),
                    "names": st.column_config.TextColumn("Surveyed as", width="large"),
                },
            )
            if not mk.empty and np.isfinite(markup_val):
                row = mk.iloc[0]
                st.markdown(
                    f"From Tzrifin's **{ui.ils(row['wholesale'])}** to a typical shelf price of "
                    f"**{ui.ils(row['shelf'])}** per {unit}: shops add **{ui.ils(row['gap'])}** "
                    f"({ui.pct(row['markup'])}); the market price is {row['share']:.0f}% of what you pay."
                )
            elif not mk.empty and mk.iloc[0]["note"]:
                st.caption(f"No markup: {mk.iloc[0]['note']}.")
    with tabs[4]:
        _trend_chart(key, r["basis"], unit)
    with tabs[5]:
        _season_tab(key, r["basis"], unit)
    with tabs[6]:
        st.dataframe(
            P.varieties(key),
            hide_index=True,
            column_config={
                "name": st.column_config.TextColumn("Product", width="large"),
                "brand": "Chain",
                "basis": "Per",
                "organic": "Organic",
                "price": st.column_config.NumberColumn("Typical", format="₪%.2f"),
                "low": st.column_config.NumberColumn("Lowest", format="₪%.2f"),
                "stores": st.column_config.NumberColumn("Stores", format="localized"),
            },
        )


# ---------------------------------------------------------------------------
#  Page
# ---------------------------------------------------------------------------


def render() -> None:
    ui.page_intro(
        "Exotic fruit",
        "Dragon fruit, mango, passion fruit, lychee and the rest: who sells them, and for how much.",
    )
    if P.summary().empty:
        ui.waiting(
            "Exotic fruit prices are on the way",
            "Dragon fruit, mango, lychee and more will be compared here. This page fills in on its own, usually within half an hour.",
            [
                (nav.page("prices"), "Compare a product", ":material/sell:"),
                (nav.page("index"), "Cheapest chains", ":material/leaderboard:"),
                (nav.page("wholesale"), "Wholesale prices", ":material/agriculture:"),
            ],
        )
        rows.meanwhile()
        return
    line, prices, std, market, marks = _frames()
    priced = line[line["priced"]]
    good = marks.dropna(subset=["markup"]) if not marks.empty else marks
    good = good[good["site"] == 1] if not good.empty else good
    ui.stat_tiles(
        [
            (
                "Fruits priced",
                f"{len(priced)} of {len(line)}",
                "Not in today's price files: "
                + (", ".join(line.loc[~line["priced"], "item"]) or "none"),
            ),
            (
                "Stores selling any",
                f"{prices[prices['key'].isin(E.EXOTIC_KEYS)]['store_id'].nunique():,}"
                if not prices.empty
                else "0",
                "Stores with at least one of these fruits on sale fresh.",
            ),
            E.kilo_tile(line),
            (
                "Biggest markup",
                ui.pct(good.iloc[0]["markup"]) if not good.empty else "—",
                f"{PRODUCE_BY_KEY[good.iloc[0]['key']].en}: Tzrifin market to shelf"
                if not good.empty
                else "No like-for-like market price yet.",
            ),
        ]
    )

    ui.section(
        "Featured",
        "Dragon fruit, and the most widely sold of the rest. Pick any of them below to look closer.",
    )
    by_key = line.set_index("key", drop=False)
    ui.cards([_card(by_key.loc[k], market, marks) for k in E.featured(line)])

    _cheapest_now(line, market)
    ui.section(
        "Price per kilo",
        "Dot: the typical price across all stores; line: from the cheapest chain's typical "
        "price to the dearest's.",
    )
    _price_range(line)
    _market_to_shelf(market, marks, line)
    _who_carries(prices, line)
    _seasons(line)
    _detail(line, std, market, marks)
    st.page_link(
        nav.page("season"),
        label="All fruit and vegetables: see In season",
        icon=":material/nutrition:",
    )
