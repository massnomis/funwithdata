"""Price check: look up a product, compare every chain and store."""

from __future__ import annotations

import altair as alt
import data as D
import nav
import numpy as np
import pandas as pd
import streamlit as st
import ui
from categories import CATEGORY_EMOJI, categorize, category_name
from config import (
    DIV_HIGH,
    DIV_LOW,
    DIV_MID,
    SEARCH_SUGGESTIONS,
    STAPLE_EMOJI,
    STAPLE_LABELS,
    STAPLES,
)
from osm_client import OSMError

ALL_ISRAEL = "All of Israel"
VIEWS = ["By banner", "By town", "Every store", "Deals", "Price spread"]


def _set_query_from_pill() -> None:
    choice = st.session_state.get("pc_pill")
    if choice:
        st.session_state["pc_query"] = choice


def _search_block() -> int | None:
    """Search box + results. Returns a barcode the visitor picked, if any."""
    if "pc_query" not in st.session_state:
        incoming = (st.query_params.get("q") or "").strip()
        if incoming:
            st.session_state["pc_query"] = incoming
    st.text_input(
        "Search products",
        key="pc_query",
        label_visibility="collapsed",
        placeholder="Search in Hebrew (קוטג', נוטלה, במבה…) or type a barcode such as 7290000066318",
        icon=":material/search:",
    )
    hints = {q: f"{q}  ·  {en}" for q, en in SEARCH_SUGGESTIONS}
    st.pills(
        "Try",
        list(hints),
        format_func=hints.get,
        key="pc_pill",
        on_change=_set_query_from_pill,
        label_visibility="collapsed",
    )
    query = (st.session_state.get("pc_query") or "").strip()
    if not query:
        return None

    try:
        with st.spinner("Searching every chain's catalogue…"):
            results = D.search_products(query)
    except OSMError as err:
        ui.report_error(err, "the product search")
        return None
    if results.empty:
        st.info(
            "Nothing matched. Product names are in Hebrew; try a shorter word, or paste a barcode.",
            icon=":material/search_off:",
        )
        return None
    if D.is_barcode(query) and len(results) == 1:
        return int(results.iloc[0]["barcode"])

    results = results.assign(cat=results["name"].map(categorize))
    cats = [c for c in dict.fromkeys(results["cat"]) if c]
    if len(cats) > 1:
        only = st.pills(
            "Aisle",
            cats,
            selection_mode="multi",
            key=f"pc_cats_{query}",
            format_func=category_name,
            label_visibility="collapsed",
        )
        if only:
            results = results[results["cat"].isin(only)]
    shown = results.head(40).assign(aisle=lambda d: d["cat"].map(category_name))
    st.caption(
        f"{len(results)} products match; the most widely listed first. Pick one to compare prices."
    )
    event = st.dataframe(
        shown[["name", "aisle", "manufacturer", "feeds", "barcode"]],
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        key=f"pc_results_{query}",
        height=min(36 * len(shown) + 40, 330),
        column_config={
            "name": st.column_config.TextColumn("Product", width="large"),
            "aisle": st.column_config.TextColumn("Aisle", width="small"),
            "manufacturer": st.column_config.TextColumn("Maker", width="medium"),
            "feeds": st.column_config.ProgressColumn(
                "Listed by",
                help="How many chain feeds list this barcode in the search results",
                format="%d feeds",
                min_value=0,
                max_value=int(shown["feeds"].max()),
            ),
            "barcode": st.column_config.NumberColumn("Barcode", format="%d"),
        },
    )
    rows = event.selection.rows if event and event.selection else []
    if rows:
        return int(shown.iloc[rows[0]]["barcode"])
    return None


def _quick_picks() -> None:
    ui.section("Or start from a staple")
    cols = st.columns(4)
    for i, (bc, label, emoji) in enumerate(STAPLES):
        cols[i % 4].page_link(
            nav.page("prices"), label=f"{emoji} {label}", query_params={"barcode": str(bc)}
        )


def _add_to_basket(pp: D.ProductPrices) -> None:
    label = STAPLE_LABELS.get(pp.barcode)
    label = f"{STAPLE_EMOJI[pp.barcode]} {label}" if label else pp.name
    c1, c2, c3 = st.columns([1, 2, 3], vertical_alignment="bottom")
    qty = c1.number_input(
        "Quantity", min_value=1, max_value=50, value=1, key=f"pc_qty_{pp.barcode}"
    )
    if c2.button(
        "Add to basket",
        icon=":material/add_shopping_cart:",
        type="primary",
        key=f"pc_add_{pp.barcode}",
    ):
        nav.basket_add(pp.barcode, label, int(qty))
        st.toast(f"Added {qty} × {label}", icon=":material/shopping_cart:")
    n = len(nav.basket())
    if n:
        c3.page_link(
            nav.page("basket"),
            label=f"Open basket ({n} item{'s' if n != 1 else ''})",
            icon=":material/shopping_cart_checkout:",
        )


def _render_product(barcode: int) -> None:
    try:
        with st.spinner("Collecting prices from every chain…"):
            pp = D.product_prices(barcode)
    except OSMError as err:
        ui.report_error(err, "this product's prices")
        return
    if pp.empty:
        st.warning(
            f"No store currently lists a price for barcode {barcode}.", icon=":material/info:"
        )
        return

    info = D.product_info(barcode) or {}
    maker = pp.manufacturer or info.get("manufacturerOrImporterName") or ""
    n_stores = pp.stores["store_id"].nunique()
    n_banners = pp.stores["banner"].nunique()
    meta = [f"Barcode <code>{ui.esc(barcode)}</code>"]
    if maker:
        meta.append(ui.rtl(maker))
    if barcode in STAPLE_LABELS:
        meta.append(ui.esc(STAPLE_LABELS[barcode]))
    cat = categorize(pp.name)
    meta.append(ui.esc(category_name(cat)))
    meta.append(f"{n_stores:,} stores · {n_banners} banners")
    ui.product_card(
        pp.name,
        ui.markup(" · ".join(meta)),
        STAPLE_EMOJI.get(barcode, CATEGORY_EMOJI.get(cat, "🛒")),
    )

    # --- where -------------------------------------------------------------
    town_counts = (
        pp.stores[pp.stores["city_key"] != ""]
        .groupby(["city_key", "city", "city_en"])["store_id"]
        .nunique()
        .reset_index()
        .sort_values("store_id", ascending=False)
    )
    options = [ALL_ISRAEL] + town_counts["city_key"].tolist()
    labels = {ALL_ISRAEL: ALL_ISRAEL} | {
        r.city_key: f"{ui.plain_bilingual(r.city_en, r.city)} · {r.store_id:,} store{'s' if r.store_id != 1 else ''}"
        for r in town_counts.itertuples()
    }
    where = st.selectbox(
        "Where are you shopping?",
        options,
        format_func=labels.get,
        key=f"pc_town_{barcode}",
        help="Narrows every view below to one town. Towns are listed by how many stores sell it.",
    )
    local = pp.stores if where == ALL_ISRAEL else pp.stores[pp.stores["city_key"] == where]
    place = (
        "in Israel"
        if where == ALL_ISRAEL
        else f"in {local['city_en'].iloc[0] or ui.iso(local['city'].iloc[0])}"
    )

    best = local.iloc[0]
    typical_local = float(local["price"].median())
    saving = (1 - best["price"] / typical_local) * 100 if typical_local else np.nan
    sub = (
        f"at {ui.place(best['banner'], best['store_name'], best['city'], best['city_en'])}"
        + f" · typical price {place}: <b>{ui.ils(typical_local)}</b>"
    )
    if np.isfinite(saving) and saving >= 0.5:
        sub += f" · <span class='good'>{saving:.0f}% below typical</span>"
    ui.hero(ui.ils(best["price"]), f"cheapest shelf price {place}", ui.markup(sub))

    priciest = local.iloc[-1]
    spread = (priciest["price"] / best["price"] - 1) * 100 if best["price"] else np.nan
    ui.stat_tiles(
        [
            (
                "Typical price",
                ui.ils(typical_local),
                "The median across the stores below: half charge less, half more.",
            ),
            (
                "Most expensive",
                ui.ils(priciest["price"]),
                ui.plain_place(
                    priciest["banner"],
                    priciest["store_name"],
                    priciest["city"],
                    priciest["city_en"],
                ),
            ),
            (
                "Price gap",
                ui.pct(spread, signed=False) if np.isfinite(spread) else "—",
                "How much more the most expensive store charges than the cheapest.",
            ),
            (
                "Stores selling it",
                f"{local['store_id'].nunique():,}",
                f"{local['banner'].nunique()} banners {place}",
            ),
        ]
    )
    _add_to_basket(pp)

    view = (
        st.segmented_control(
            "View", VIEWS, default=VIEWS[0], key=f"pc_view_{barcode}", label_visibility="collapsed"
        )
        or VIEWS[0]
    )
    if view == "By banner":
        _by_banner(pp, local, typical_local)
    elif view == "By town":
        _by_town(pp)
    elif view == "Every store":
        _every_store(local)
    elif view == "Deals":
        _deals(pp)
    else:
        _spread(pp, local, typical_local)


def _by_banner(pp: D.ProductPrices, local: pd.DataFrame, typical: float) -> None:
    summary = D.banner_summary(local, typical)
    shown = summary.head(30)
    ui.section(
        "Price by banner",
        "Line: cheapest to dearest store of that banner. Dot and label: its typical "
        "(median) price. Dashed: the typical price across all stores here.",
    )
    ui.range_chart(
        shown,
        reference=typical,
        tooltip=[
            alt.Tooltip("banner:N", title="Banner"),
            alt.Tooltip("stores:Q", title="Stores", format=","),
            alt.Tooltip("min:Q", title="Cheapest store (₪)", format=",.2f"),
            alt.Tooltip("median:Q", title="Typical (₪)", format=",.2f"),
            alt.Tooltip("max:Q", title="Dearest store (₪)", format=",.2f"),
            alt.Tooltip("vs_typical:Q", title="vs. typical (%)", format="+.1f"),
        ],
    )
    if len(summary) > len(shown):
        st.caption(f"Showing the 30 cheapest of {len(summary)} banners; all are in the table.")
    with st.expander("Table", icon=":material/table:"):
        st.dataframe(
            summary,
            hide_index=True,
            column_config=_money_cols(
                {
                    "banner": "Banner",
                    "brand": "Group",
                    "stores": "Stores",
                    "min": "Cheapest",
                    "median": "Typical",
                    "max": "Dearest",
                }
            )
            | {"vs_typical": st.column_config.NumberColumn("vs. typical", format="%+.1f%%")},
        )


def _by_town(pp: D.ProductPrices) -> None:
    towns = D.area_prices(pp)
    if towns.empty:
        st.caption("No town information for these stores.")
        return
    limit = min(30.0, max(5.0, float(towns["vs_typical"].abs().quantile(0.9))))
    towns["_fill"] = towns["vs_typical"].map(lambda v: ui.diverging_rgb(v, limit))
    towns["_median"] = towns["median"].map(ui.ils)
    towns["_min"] = towns["min"].map(ui.ils)
    towns["_vs"] = towns["vs_typical"].map(lambda v: ui.pct(v, 1))
    ui.section(
        "Price by town",
        f"Each town or council shaded by its typical price against the national "
        f"typical ({ui.ils(pp.typical)}). Hover an area for its cheapest store, or a dot for one "
        "store's price, how it compares with the median, and when it was set.",
    )
    ui.ramp_legend(
        "Typical price in the area",
        f"cheaper ({ui.pct(-limit)})",
        f"pricier ({ui.pct(limit)})",
        (DIV_LOW, DIV_MID, DIV_HIGH),
        mid="gray = about typical · unshaded = not sold there",
    )
    left, right = st.columns([3, 2], gap="large")
    with left:
        tip = ui.tooltip_html(
            [
                ("Typical", "{_median}"),
                ("vs. national", "{_vs}"),
                ("Cheapest", "{_min}"),
                ("at", "{cheapest_banner}"),
                ("in", "{cheapest_city}"),
                ("Stores", "{stores}"),
            ],
            title="{area}",
        )
        st_ = pp.stores
        dot_fill = [ui.diverging_rgb((p / pp.typical - 1) * 100, limit) for p in st_["price"]]
        dot_tips = [
            ui.store_tip(r, price=r["price"], median=pp.typical, date=r["last_changed"])
            for r in st_.to_dict("records")
        ]
        ui.map_deck(
            ui.choropleth(towns, tooltip=tip)
            + ui.store_dots(st_, fill=dot_fill, tips=dot_tips, outline=(235, 235, 235, 170)),
            height=600,
            key=f"pc_map_{pp.barcode}",
        )
    with right:
        st.dataframe(
            towns.sort_values(["min", "median"])[
                ["area", "min", "median", "vs_typical", "stores", "cheapest_banner"]
            ],
            hide_index=True,
            height=600,
            column_config=_money_cols(
                {
                    "area": "Town / council",
                    "min": "Cheapest",
                    "median": "Typical",
                    "stores": "Stores",
                    "cheapest_banner": "Cheapest at",
                }
            )
            | {"vs_typical": st.column_config.NumberColumn("vs. national", format="%+.1f%%")},
        )


def _every_store(local: pd.DataFrame) -> None:
    ui.section(
        "Every store", "Cheapest first. 'Price set' is when the store last changed this price."
    )
    q = st.text_input(
        "Filter stores",
        placeholder="Filter by banner, store, town or street",
        key="pc_store_filter",
        label_visibility="collapsed",
        icon=":material/filter_list:",
    )
    df = local
    if q:
        hay = (
            df["banner"].fillna("")
            + " "
            + df["store_name"].fillna("")
            + " "
            + df["city"].fillna("")
            + " "
            + df["city_en"].fillna("")
            + " "
            + df["address"].fillna("")
        )
        df = df[hay.str.contains(q, case=False, regex=False)]
    st.dataframe(
        df[["price", "banner", "store_name", "address", "city_en", "city", "last_changed"]],
        hide_index=True,
        height=520,
        column_config=_money_cols(
            {
                "price": "Price",
                "banner": "Banner",
                "store_name": "Store",
                "address": "Address",
                "city_en": "Town",
                "city": "Town (Hebrew)",
            }
        )
        | {"last_changed": st.column_config.DateColumn("Price set", format="D MMM YYYY")},
    )
    st.caption(f"{len(df):,} stores")


def _deals(pp: D.ProductPrices) -> None:
    ui.section(
        "Deals on this product",
        "Current promotions at the 16 biggest banners that sell it. "
        "'Per unit' is what one item works out to under the deal; savings compare it with that banner's "
        "typical shelf price. Club and coupon deals need a membership or coupon.",
    )
    try:
        with st.spinner("Checking each chain's promotions…"):
            promos = D.product_promotions(pp)
    except OSMError as err:
        ui.report_error(err, "promotions")
        return
    if promos.empty:
        st.info("No current promotions found for this product.", icon=":material/sell:")
        return
    item = promos[promos["item_deal"]].sort_values("per_unit")
    other = promos[~promos["item_deal"]]
    if not item.empty:
        best = item.iloc[0]
        ui.render_html(
            ui.markup(
                f"<div class='hero-sub'>Best deal: <b>{ui.ils(best['per_unit'])}</b> per unit at "
                f"<b>{ui.esc(best['banner'])}</b> ({ui.rtl(best['deal'])}), "
                f"<span class='good'>{best['saving_pct']:.0f}% off</span> its shelf price.</div>"
            )
        )
        st.dataframe(
            item[
                [
                    "banner",
                    "deal",
                    "kind",
                    "buy",
                    "pay",
                    "per_unit",
                    "shelf",
                    "saving_pct",
                    "branches",
                    "ends",
                ]
            ],
            hide_index=True,
            column_config=_money_cols(
                {
                    "banner": "Banner",
                    "deal": "Deal (as published)",
                    "kind": "Type",
                    "buy": "Buy",
                    "pay": "Pay",
                    "per_unit": "Per unit",
                    "shelf": "Shelf price",
                }
            )
            | {
                "saving_pct": st.column_config.ProgressColumn(
                    "Saving", format="%.0f%%", min_value=0, max_value=100
                ),
                "branches": st.column_config.NumberColumn(
                    "Branches", help="Branches publishing this deal"
                ),
                "ends": st.column_config.DateColumn("Ends", format="D MMM YYYY"),
            },
        )
    if not other.empty:
        with st.expander(f"Other offers that include it ({len(other)})", icon=":material/redeem:"):
            st.caption(
                "Basket-level offers (spend ₪X, get a gift), member perks, or deals whose price "
                "isn't below the shelf price."
            )
            st.dataframe(
                other[["banner", "deal", "kind", "buy", "pay", "min_basket", "branches", "ends"]],
                hide_index=True,
                column_config=_money_cols(
                    {
                        "banner": "Banner",
                        "deal": "Offer",
                        "kind": "Type",
                        "buy": "Buy",
                        "pay": "Pay",
                        "min_basket": "Min. spend",
                    }
                )
                | {"ends": st.column_config.DateColumn("Ends", format="D MMM YYYY")},
            )


def _spread(pp: D.ProductPrices, local: pd.DataFrame, typical: float) -> None:
    ui.section(
        "How prices are spread",
        "How many stores charge each price. Most products cluster at a "
        "few 'list' prices with a tail of discounters and convenience stores.",
    )
    ui.histogram(local["price"], title="Shelf price (₪)", reference=typical)
    changed = local.dropna(subset=["last_changed"])
    if not changed.empty:
        recent = (
            changed["last_changed"] > pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=30)
        ).mean() * 100
        st.caption(f"{recent:.0f}% of these stores changed this price in the last 30 days.")
    if not pp.outliers.empty:
        st.caption(
            f"{len(pp.outliers)} store prices were left out as unit mix-ups (a whole case or a per-100 g "
            f"price published as the item price): "
            + ", ".join(f"₪{p:,.2f}" for p in pp.outliers["price"].head(8))
        )


def _money_cols(names: dict[str, str]) -> dict:
    money = {
        "price",
        "min",
        "median",
        "max",
        "pay",
        "per_unit",
        "shelf",
        "min_basket",
        "total",
        "typical",
        "cheapest_price",
    }
    cfg = {}
    for key, title in names.items():
        if key in money:
            cfg[key] = st.column_config.NumberColumn(title, format="₪%.2f")
        else:
            cfg[key] = st.column_config.Column(title)
    return cfg


def render() -> None:
    ui.page_intro(
        "Price check",
        "Look up any product and see what every chain and store charges for it, "
        "where it's cheapest near you, and what deals are running.",
    )
    picked = _search_block()
    if picked is not None and str(picked) != st.query_params.get("barcode"):
        st.query_params["barcode"] = str(picked)
    raw = st.query_params.get("barcode")
    barcode = int(raw) if raw and raw.isdigit() else None
    if barcode is None:
        _quick_picks()
        return
    _render_product(barcode)
