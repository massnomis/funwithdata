"""In season: fresh fruit and vegetables priced per kilo, and which way
their prices are moving. A crop in season is plentiful and cheap, so falling
prices and low prices per kilo are the clearest sign of what's in season."""

from __future__ import annotations

import calendar

import altair as alt
import data as D
import nav
import numpy as np
import pandas as pd
import produce as P
import streamlit as st
import ui
from categories import PRODUCE_BY_KEY
from config import (
    DIV_HIGH,
    DIV_LOW,
    DIV_MID,
    EMPTY_CELL,
    FAINT_SERIES,
    INK,
    INK_2,
    MUTED_SERIES,
    SERIES_1,
    SURFACE,
)

SEASON_IN, SEASON_ALL, SEASON_OUT = "In season now", "All year", "Out of season"
SEASON_COLORS = {SEASON_IN: SERIES_1, SEASON_ALL: MUTED_SERIES, SEASON_OUT: FAINT_SERIES}
MONTHS = [calendar.month_abbr[m] for m in range(1, 13)]


def _season(row) -> str:
    if row["year_round"]:
        return SEASON_ALL
    return SEASON_IN if row["in_season"] else SEASON_OUT


def _months_text(months: tuple[int, ...]) -> str:
    if len(months) == 12:
        return "all year"
    ms = list(months)
    # Runs like (11, 12, 1, 2) read as "Nov–Feb".
    return f"{calendar.month_abbr[ms[0]]}–{calendar.month_abbr[ms[-1]]}"


def _unit(basis: str) -> str:
    return "kg" if basis == "kg" else "unit"


def _move_badge(r) -> str:
    cuts, rises, net = int(r["cuts_21d"]), int(r["rises_21d"]), r["net_move"]
    if net is None or not np.isfinite(net):
        return "<span class='badge flat'>≈ steady</span>"
    if net <= -30:
        return f"<span class='badge low' title='{cuts} cuts, {rises} rises in 3 weeks'>▼ getting cheaper</span>"
    if net >= 30:
        return f"<span class='badge high' title='{cuts} cuts, {rises} rises in 3 weeks'>▲ getting pricier</span>"
    return f"<span class='badge flat' title='{cuts} cuts, {rises} rises in 3 weeks'>≈ mixed</span>"


def _card(r) -> ui.Markup:
    unit = _unit(r["basis"])
    season = (
        "🌱 in season"
        if r["in_season"] and not r["year_round"]
        else ("all year" if r["year_round"] else "out of season")
    )
    return ui.markup(
        f"<div class='card'><div class='top'><span class='emo'>{ui.esc(r['emoji'])}</span>{_move_badge(r)}</div>"
        f"<div class='name'>{ui.esc(r['item'])} <span style='color:{INK_2};font-weight:500'>· "
        f"{ui.rtl(r['he'])}</span></div>"
        f"<div class='price'>{ui.ils(r['typical'])}<small> /{unit} typical</small></div>"
        f"<div class='where'>cheapest chain <b>{ui.esc(r['cheapest_brand'])}</b> "
        f"{ui.ils(r['cheapest_brand_price'])} · {season}</div></div>"
    )


def _status() -> bool:
    """Show collection progress; True when data is ready."""
    summ = P.summary()
    if not summ.empty:
        age = P.built_age()
        note = (
            f"Prices refreshed {age:.0f} h ago"
            if age is not None and age >= 1
            else "Prices refreshed just now"
        )
        if P.is_building():
            note += " · updating now"
        st.caption(
            f"{note}. Each chain's everyday (non-organic) variety, priced per kilo at each of its stores."
        )
        return True
    s = P.STATUS
    if P.is_building() and s.total:
        st.progress(
            s.progress,
            text=f"Collecting fruit & veg prices for the first time: {s.step.lower()}… "
            f"{s.done:,} of {s.total:,}",
        )
    else:
        st.info(
            "Fruit and vegetable prices are being collected in the background (the first run takes about "
            "15 minutes). Check back soon.",
            icon=":material/hourglass_top:",
        )
    return False


def _calendar(df: pd.DataFrame) -> None:
    month = D.now_il().month
    rows = []
    for r in df.itertuples():
        for m in range(1, 13):
            rows.append(
                {
                    "item": r.label,
                    "month": MONTHS[m - 1],
                    "m": m,
                    "state": "Harvest season" if m in r.months else "Outside the usual season",
                    "on": 1 if m in r.months else 0,
                }
            )
    cal = pd.DataFrame(rows)
    order = df["label"].tolist()
    base = alt.Chart(cal).encode(
        x=alt.X(
            "month:N",
            sort=MONTHS,
            title=None,
            axis=alt.Axis(orient="top", labelColor=INK, ticks=False, domain=False, labelAngle=0),
        ),
        y=alt.Y("item:N", sort=order, title=None, axis=ui._axis_y()),
        tooltip=[
            alt.Tooltip("item:N", title="Item"),
            alt.Tooltip("month:N", title="Month"),
            alt.Tooltip("state:N", title=""),
        ],
    )
    cells = base.mark_rect(cornerRadius=3, stroke=SURFACE, strokeWidth=2).encode(
        color=alt.Color(
            "on:Q", scale=alt.Scale(domain=[0, 1], range=[EMPTY_CELL, SERIES_1]), legend=None
        )
    )
    now = (
        alt.Chart(pd.DataFrame({"month": [MONTHS[month - 1]]}))
        .mark_rect(fillOpacity=0, stroke=INK, strokeWidth=1.5, cornerRadius=4)
        .encode(x=alt.X("month:N", sort=MONTHS))
    )
    ui._show(alt.layer(cells, now).properties(height=22 * len(order) + 40))


def _price_chart(df: pd.DataFrame, basis: str) -> None:
    d = df[df["basis"] == basis].sort_values("typical")
    if d.empty:
        return
    d = d.assign(season=d.apply(_season, axis=1))
    unit = _unit(basis)
    ui.range_chart(
        d,
        label="label",
        low="cheapest_brand_price",
        mid="typical",
        high="dearest_brand_price",
        x_title=f"Price per {unit} (₪)",
        color="season",
        color_domain=list(SEASON_COLORS),
        color_range=list(SEASON_COLORS.values()),
        mid_suffix=f"/{unit}",
        tooltip=[
            alt.Tooltip("item:N", title="Item"),
            alt.Tooltip("he:N", title="Hebrew"),
            alt.Tooltip("typical:Q", title=f"Typical per {unit} (₪)", format=",.2f"),
            alt.Tooltip("cheapest_brand:N", title="Cheapest chain"),
            alt.Tooltip("cheapest_brand_price:Q", title="…its typical (₪)", format=",.2f"),
            alt.Tooltip("dearest_brand:N", title="Dearest chain"),
            alt.Tooltip("dearest_brand_price:Q", title="…its typical (₪)", format=",.2f"),
            alt.Tooltip("season:N", title="Season"),
            alt.Tooltip("stores:Q", title="Stores", format=","),
        ],
    )


_KIND_LABEL = {"fruit": "Fruit", "veg": "Vegetables"}


def _follow_item_link(summ: pd.DataFrame) -> None:
    """A link such as /season?item=tomato opens on that item, with the Fruit or
    Vegetables switch set to the item's own kind. Once per link, so the switch and the
    item menu can still be changed afterwards."""
    pre = st.query_params.get("item")
    kinds = summ.drop_duplicates("key").set_index("key")["kind"]
    if pre in kinds.index and pre != st.session_state.get("ss_linked"):
        st.session_state["ss_linked"] = pre
        st.session_state["ss_kind"] = _KIND_LABEL.get(kinds[pre], "Fruit")
        st.session_state["ss_item"] = pre


def _write_item_to_link() -> None:
    """Keep the address on the item shown, so a reload or a shared link opens the same
    item (and a later link to another item is not mistaken for the old one)."""
    if st.session_state.get("ss_item"):
        st.query_params["item"] = st.session_state["ss_item"]


def _detail(summ: pd.DataFrame) -> None:
    ui.section(
        "Look closer",
        "Pick a fruit or vegetable: every chain's price, the cheapest stores and towns, "
        "and every variety on sale.",
    )
    keys = summ["key"].tolist()
    labels = summ.set_index("key")["label"]
    key = st.selectbox(
        "Fruit or vegetable",
        keys,
        format_func=lambda k: labels[k],
        key="ss_item",
        on_change=_write_item_to_link,
        label_visibility="collapsed",
    )
    r = summ.set_index("key").loc[key]
    p = PRODUCE_BY_KEY[key]
    unit = _unit(r["basis"])
    ui.product_card(
        f"{p.en} · {p.he}",
        ui.markup(
            f"Usual Israeli season: <b>{_months_text(p.months)}</b> · sold at {int(r['stores']):,} stores "
            f"of {int(r['chains'])} chains · priced per {unit}"
        ),
        p.emoji,
    )
    move = r["move_30d"]
    ui.stat_tiles(
        [
            (
                f"Typical per {unit}",
                ui.ils(r["typical"]),
                "Median over every store's everyday variety.",
            ),
            ("Cheapest chain", ui.ils(r["cheapest_brand_price"]), r["cheapest_brand"]),
            (
                "Cheapest store",
                ui.ils(r["min"]),
                ui.store_text(
                    r["cheapest_store_banner"], r["cheapest_store"], r["cheapest_store_city"]
                ),
            ),
            (
                "Price changes, 3 weeks",
                f"▼{int(r['cuts_21d'])} ▲{int(r['rises_21d'])}",
                f"Stores that cut (▼) or raised (▲) the price lately. Average change over 30 days: "
                f"{ui.pct(move, 1) if np.isfinite(move) else 'not enough history'}.",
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
        key=f"ss_qty_{key}",
    )
    if c_b.button(
        "Add to basket", icon=":material/add_shopping_cart:", key=f"ss_add_{key}", width="stretch"
    ):
        nav.basket_add_produce(key, p.label, float(qty))
        st.toast(f"Added {p.label}", icon=":material/shopping_cart:")

    std = P.main_basis(P.standard())
    g = std[std["key"] == key]
    tabs = st.tabs(["By chain", "By town", "Cheapest stores", "Varieties", "History"])
    with tabs[0]:
        by_brand = (
            g.groupby("brand")
            .agg(
                min=("price", "min"),
                median=("price", "median"),
                max=("price", "max"),
                stores=("store_id", "nunique"),
            )
            .reset_index()
            .sort_values("median")
        )
        by_brand["vs"] = (by_brand["median"] / r["typical"] - 1) * 100
        ui.range_chart(
            by_brand,
            label="brand",
            x_title=f"Price per {unit} (₪)",
            reference=r["typical"],
            mid_suffix=f"/{unit}",
            tooltip=[
                alt.Tooltip("brand:N", title="Chain"),
                alt.Tooltip("stores:Q", title="Stores", format=","),
                alt.Tooltip("min:Q", title="Cheapest store (₪)", format=",.2f"),
                alt.Tooltip("median:Q", title="Typical (₪)", format=",.2f"),
                alt.Tooltip("max:Q", title="Dearest store (₪)", format=",.2f"),
                alt.Tooltip("vs:Q", title="vs. typical (%)", format="+.1f"),
            ],
        )
    with tabs[1]:
        areas = (
            g.dropna(subset=["area_id"])
            .groupby("area_id")
            .agg(median=("price", "median"), min=("price", "min"), stores=("store_id", "nunique"))
            .reset_index()
            .merge(D.area_meta(), on="area_id", how="left")
        )
        if areas.empty:
            st.caption("No town information for these stores.")
        else:
            areas["vs"] = (areas["median"] / r["typical"] - 1) * 100
            limit = min(30.0, max(5.0, float(areas["vs"].abs().quantile(0.9))))
            areas["_fill"] = areas["vs"].map(lambda v: ui.diverging_rgb(v, limit))
            areas["_med"] = areas["median"].map(lambda v: f"{ui.ils(v)}/{unit}")
            areas["_min"] = areas["min"].map(lambda v: f"{ui.ils(v)}/{unit}")
            areas["_vs"] = areas["vs"].map(lambda v: ui.pct(v, 1))
            ui.ramp_legend(
                f"Typical price per {unit} in the area",
                f"cheaper ({ui.pct(-limit)})",
                f"pricier ({ui.pct(limit)})",
                (DIV_LOW, DIV_MID, DIV_HIGH),
                mid="unshaded = not sold there",
            )
            tip = ui.tooltip_html(
                [
                    ("Typical", "{_med}"),
                    ("vs. national", "{_vs}"),
                    ("Cheapest", "{_min}"),
                    ("Stores", "{stores}"),
                ],
                title="{area}",
            )
            dots = g.drop_duplicates("store_id")
            dot_fill = [
                ui.diverging_rgb((p / r["typical"] - 1) * 100, limit) for p in dots["price"]
            ]
            dot_tips = [
                ui.store_tip(
                    d, price=d["price"], unit=f"/{unit}", median=r["typical"], date=d["updated"]
                )
                for d in dots.to_dict("records")
            ]
            ui.map_deck(
                ui.choropleth(areas, tooltip=tip)
                + ui.store_dots(dots, fill=dot_fill, tips=dot_tips, outline=(235, 235, 235, 170)),
                height=560,
                key=f"ss_map_{key}",
            )
    with tabs[2]:
        towns = sorted(g["city"].dropna().loc[lambda s: s != ""].unique().tolist())
        town = st.selectbox(
            "Town",
            ["Anywhere"] + towns,
            key=f"ss_town_{key}",
            format_func=lambda t: t if t == "Anywhere" else ui.town_text(t),
        )
        cheap = g if town == "Anywhere" else g[g["city"] == town]
        cheap = cheap.sort_values("price").head(40)
        cheap = cheap.assign(city=cheap["city"].map(ui.town_text))
        st.dataframe(
            cheap[["price", "name", "banner", "store_name", "city", "updated"]],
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
    with tabs[3]:
        var = P.varieties(key)
        st.dataframe(
            var,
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
        st.caption(
            "Fresh produce only: jars, tins, salads, dried fruit and frozen packs named after "
            "the item are left out. Per-kilo prices for packed items are worked out from the pack "
            "weight in the chain's file."
        )
    with tabs[4]:
        _history_tab(key, r["basis"], unit)


# The History tab's ranges, in days (None = everything stored).
HISTORY_RANGES = {"Month": 31, "3 months": 92, "Year": 366, "All": None}
SERIES_NAMES = ("Typical store", "Cheapest chain", "Wholesale market")


def _date_axis(span_days: int) -> tuple[object, str]:
    """Tick spacing and label format for a date axis covering `span_days`. Ticks sit on
    whole days, weeks or months, so a date is never labelled twice."""
    if span_days <= 10:
        return {"interval": "day", "step": 1}, "%d %b"
    if span_days <= 45:
        return {"interval": "week", "step": 1}, "%d %b"
    if span_days <= 200:
        return "month", "%b"
    return {"interval": "month", "step": 2}, "%b %Y"


def _history_tab(key: str, basis: str, unit: str) -> None:
    import wholesale as W  # noqa: PLC0415 (only this tab needs the market series)

    hist = P.history()
    h = hist[(hist["key"] == key) & (hist["basis"] == basis)] if not hist.empty else hist
    shelf = (
        h[["date", "typical", "cheapest_chain", "rebuilt"]]
        if not h.empty
        else pd.DataFrame(columns=["date", "typical", "cheapest_chain", "rebuilt"])
    )
    market = W.item_history(key, basis)
    if shelf["date"].nunique() < 2 and market.empty:
        st.caption(
            "The price history grows by one point a day, and fills in earlier days from the "
            "chains' own older price records after the next update. Come back soon to see the "
            "trend. Meanwhile, 'Price changes, 3 weeks' above uses each store's previous prices."
        )
        return

    rng = (
        st.segmented_control(
            "Range",
            list(HISTORY_RANGES),
            default="3 months",
            key=f"ss_hist_range_{key}",
            label_visibility="collapsed",
        )
        or "3 months"
    )
    days = HISTORY_RANGES[rng]
    frames = [f.set_index("date") for f in (shelf.drop(columns="rebuilt"), market) if not f.empty]
    wide = pd.concat(frames, axis=1, sort=True).reset_index()
    for col in ("typical", "cheapest_chain", "wholesale"):
        if col not in wide:
            wide[col] = np.nan
    if days is not None:
        since = pd.Timestamp(D.now_il().date()) - pd.Timedelta(days=days)
        wide = wide[wide["date"] >= since]
    long = wide.melt(
        id_vars=["date"],
        value_vars=["typical", "cheapest_chain", "wholesale"],
        var_name="series",
        value_name="price",
    ).dropna(subset=["price"])
    if long.empty:
        st.caption("No prices in this range yet. Try a longer range.")
        return
    long["series"] = long["series"].map(
        {
            "typical": SERIES_NAMES[0],
            "cheapest_chain": SERIES_NAMES[1],
            "wholesale": SERIES_NAMES[2],
        }
    )
    shown = [s for s in SERIES_NAMES if s in set(long["series"])]
    span = max(1, (long["date"].max() - long["date"].min()).days)
    ticks, fmt = _date_axis(span)
    few = bool(long.groupby("series")["date"].nunique().max() <= 31)
    legend = alt.Legend(orient="top", title=None, labelColor=INK, values=shown)
    chart = (
        alt.Chart(long)
        .mark_line(strokeWidth=2, point=few)
        .encode(
            x=alt.X(
                "date:T",
                title=None,
                axis=ui._axis_x(format=fmt, labelAngle=0, grid=False, tickCount=ticks),
            ),
            y=alt.Y("price:Q", title=f"₪ per {unit}", axis=ui._axis_x(format=",.2f")),
            color=alt.Color(
                "series:N",
                scale=alt.Scale(domain=list(SERIES_NAMES), range=[MUTED_SERIES, SERIES_1, INK_2]),
                legend=legend,
            ),
            # The market price is a third series: dashed, since the palette has two hues.
            # Same field and legend as the colour, so Vega draws one legend with both.
            strokeDash=alt.StrokeDash(
                "series:N",
                scale=alt.Scale(domain=list(SERIES_NAMES), range=[[1, 0], [1, 0], [5, 4]]),
                legend=legend,
            ),
            tooltip=[
                alt.Tooltip("date:T", title="Day", format="%a %d %b %Y"),
                alt.Tooltip("series:N", title=""),
                alt.Tooltip("price:Q", title="₪", format=",.2f"),
            ],
        )
        .properties(height=280)
    )
    ui._show(chart)

    notes = []
    recorded = shelf.loc[~shelf["rebuilt"].astype(bool), "date"]
    if shelf["rebuilt"].astype(bool).any() and not recorded.empty:
        notes.append(
            f"Store prices before {recorded.min():%d %b %Y} are rebuilt from the chains' "
            "own earlier price records: each store's price on a day is the last one it set "
            "by then."
        )
    if not market.empty:
        notes.append(
            "Wholesale market is the Ministry of Agriculture's daily price at the Tzrifin "
            "market (the median of its varieties), kept for about a year."
        )
    if notes:
        st.caption(" ".join(notes))


def render() -> None:
    ui.page_intro(
        "In season",
        "What's cheap in the produce aisle right now. Fresh fruit and vegetables priced "
        "per kilo at every store: a crop in season is plentiful, so its price is low and falling.",
    )
    if not _status():
        return
    summ = P.summary()
    if not summ.empty:
        _follow_item_link(summ)
    # Fruit is the first view; a link to an item sets the switch before this runs.
    st.session_state.setdefault("ss_kind", "Fruit")
    kind = (
        st.segmented_control(
            "Show",
            ["Fruit", "Vegetables", "Both"],
            key="ss_kind",
            label_visibility="collapsed",
        )
        or "Fruit"
    )
    df = summ if kind == "Both" else summ[summ["kind"] == ("fruit" if kind == "Fruit" else "veg")]
    if df.empty:
        st.info("Nothing priced yet for this group.")
        return
    month = calendar.month_name[D.now_il().month]
    noun = {"Fruit": "fruit", "Vegetables": "vegetables", "Both": "fruit & veg"}[kind]

    kg = df[df["basis"] == "kg"]
    in_now = df[df["in_season"] & ~df["year_round"]]
    falling = df[df["net_move"] <= -30]
    cheapest = kg.sort_values("typical").iloc[0] if not kg.empty else None
    biggest_drop = df.dropna(subset=["net_move"]).sort_values(
        ["net_move", "cuts_21d"], ascending=[True, False]
    )
    biggest_drop = (
        biggest_drop.iloc[0]
        if not biggest_drop.empty and biggest_drop.iloc[0]["net_move"] < 0
        else None
    )
    if cheapest is not None:
        ui.hero(
            f"{ui.ils(cheapest['typical'])}/kg",
            f"{cheapest['emoji']} {cheapest['item']}: the cheapest {noun} this {month}",
            ui.markup(
                f"cheapest at <b>{ui.esc(cheapest['cheapest_brand'])}</b> "
                f"({ui.ils(cheapest['cheapest_brand_price'])}/kg typical there)"
            ),
        )
    ui.stat_tiles(
        [
            (
                f"In season in {month}",
                f"{len(in_now)}",
                ", ".join(in_now.sort_values("typical")["item"].head(6))
                or "Nothing seasonal this month",
            ),
            (
                "Getting cheaper",
                f"{len(falling)}",
                "Items where most stores that changed the price in the last three "
                "weeks cut it: "
                + (", ".join(falling.sort_values("net_move")["item"].head(5)) or "none"),
            ),
            (
                "Most price cuts",
                f"{int(biggest_drop['cuts_21d']):,}" if biggest_drop is not None else "—",
                f"stores cut the price of {biggest_drop['item']} in three weeks (and {int(biggest_drop['rises_21d'])} "
                "raised it)"
                if biggest_drop is not None
                else None,
            ),
            (
                "Stores priced",
                f"{int(df['stores'].max()):,}",
                "Most stores selling a single item in this group.",
            ),
        ]
    )

    ui.section(
        f"In season in {month}",
        "Items whose usual Israeli harvest includes this month, cheapest first. "
        "The badge shows how the typical price moved over the last 30 days.",
    )
    seasonal = df[df["in_season"] & ~df["year_round"]].sort_values("typical")
    ui.cards([_card(r) for _, r in seasonal.iterrows()] or [])
    if seasonal.empty:
        st.caption("Nothing in this group has its usual harvest this month.")
    with st.expander("All year round and out-of-season items", icon=":material/calendar_month:"):
        rest = df[~(df["in_season"] & ~df["year_round"])].sort_values("typical")
        ui.cards([_card(r) for _, r in rest.iterrows()])

    ui.section(
        "Price per kilo",
        "Dot: the typical price across all stores; line: from the cheapest chain's "
        "typical price to the dearest's. Cheap and in season usually go together.",
    )
    ui.legend("Season", [(k, v) for k, v in SEASON_COLORS.items()])
    _price_chart(df, "kg")
    if (df["basis"] == "unit").any():
        st.markdown("**Sold by the unit** (bunches, heads, single fruit)")
        _price_chart(df, "unit")

    ui.section(
        "Which way prices are moving",
        "Of the stores that changed an item's price in the last three "
        "weeks: the share that raised it minus the share that cut it. Green (cuts) usually means the crop "
        "is coming into season; red, that it's ending.",
    )
    moves = df.dropna(subset=["net_move"]).sort_values("net_move")
    if moves.empty:
        st.caption("Not enough recent price changes yet.")
    else:
        ui.diverging_bars(
            moves,
            label="label",
            value="net_move",
            x_title="Raised minus cut (% of price changes)",
            fmt="+.0f",
            tooltip=[
                alt.Tooltip("item:N", title="Item"),
                alt.Tooltip("cuts_21d:Q", title="Stores that cut the price", format=","),
                alt.Tooltip("rises_21d:Q", title="Stores that raised it", format=","),
                alt.Tooltip("move_30d:Q", title="Avg. change over 30 days (%)", format="+.1f"),
            ],
        )

    ui.section(
        "Harvest calendar",
        "The usual Israeli season for each (approximate; stored and imported "
        "produce fills the rest of the year). The outlined column is this month.",
    )
    _calendar(df.sort_values(["kind", "item"]))

    ui.section(
        "Which chain is cheapest for what",
        "Each chain's typical price against the item's typical "
        "price across all chains. Green is cheaper, red pricier.",
    )
    m = P.brand_matrix()
    m = m[m["key"].isin(df["key"])]
    if not m.empty:
        counts = m.groupby("brand")["key"].nunique()
        keep = counts[counts >= max(3, int(len(df) * 0.3))].index
        m = m[m["brand"].isin(keep)]
        x_order = m.groupby("brand")["vs_typical"].median().sort_values().index.tolist()
        y_order = df.sort_values("typical")["label"].tolist()
        m = m.assign(_p=m["price"].map(ui.ils))
        ui.heatmap(
            m,
            x="brand",
            y="item",
            value="vs_typical",
            x_order=x_order,
            y_order=[y for y in y_order if y in set(m["item"])],
            tooltip=[
                alt.Tooltip("item:N", title="Item"),
                alt.Tooltip("brand:N", title="Chain"),
                alt.Tooltip("_p:N", title="Typical there"),
                alt.Tooltip("vs_typical:Q", title="vs. all chains (%)", format="+.1f"),
                alt.Tooltip("stores:Q", title="Stores", format=","),
            ],
        )
        st.caption("Chains ordered cheapest first, by their median across items.")

    _detail(df.sort_values("typical"))
    st.page_link(
        nav.page("deals"),
        label="Bargain fruit & veg at single stores: see Deals",
        icon=":material/local_offer:",
    )
