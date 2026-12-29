"""Compare prices: look up a product, compare every chain and store."""

from __future__ import annotations

import re

import altair as alt
import catalog as C
import data as D
import nav
import numpy as np
import pandas as pd
import streamlit as st
import ui
from categories import CATEGORY_EMOJI, categorize, category_name
from config import (
    is_vat_free_city,
    DIV_HIGH,
    DIV_LOW,
    DIV_MID,
    CHAIN_MIN_STORES,
    ENGLISH_TERMS,
    SEARCH_SUGGESTIONS,
    STAPLE_EMOJI,
    STAPLE_LABELS,
    STAPLES,
)
from osm_client import OSMError

ALL_ISRAEL = "All of Israel"
VIEWS = ["Chains", "Towns", "Stores", "Deals", "Range"]


def _set_query_from_pill() -> None:
    choice = st.session_state.get("pc_pill")
    if choice:
        st.session_state["pc_query"] = choice


def _result_list(shown: pd.DataFrame) -> None:
    """Tap-to-open result rows that fit a phone: full name, typical price.

    Replaces the canvas data-grid, which clipped Hebrew names to
    fragments at phone width, hid every price column off-screen and
    left rows out of the accessibility tree."""
    for r in shown.to_dict("records"):
        bits = []
        if r.get("manufacturer"):
            bits.append(str(ui.bdi(r["manufacturer"])))
        if r.get("aisle"):
            bits.append(ui.esc(str(r["aisle"]).split(" ", 1)[-1]))
        if pd.notna(r.get("stores")):
            bits.append(f"{int(r['stores']):,} stores")
        typical = r.get("typical")
        price = (
            f"<span class='tag'>{ui.ils(float(typical))}</span><small>typical</small>"
            if pd.notna(typical)
            else "<small>tap for prices</small>"
        )
        # The key must start row_: ui's whole-row link overlay, hover
        # and focus rules key off the st-key-row_ prefix, so any other
        # name leaves a visible duplicate link under an untappable row.
        # class row search: no emoji cell, so the name takes the
        # flexible grid column instead of the 2rem emoji column.
        with st.container(key=f"row_pc_{int(r['barcode'])}"):
            ui.render_html(
                ui.markup(
                    f"<div class='row search'><span class='nm'>{ui.bdi(r['name'])}"
                    f"<small>{' · '.join(bits)}</small></span>"
                    f"<span class='p'>{price}</span><span class='go'>›</span></div>"
                )
            )
            st.page_link(
                nav.page("prices"),
                label=f"Compare prices for {ui.iso(r['name'])}",
                query_params={"barcode": str(int(r["barcode"]))},
            )


def _instant_matches(term: str, query: str) -> bool:
    """Everyday matches already collected, shown before any wide search.

    Returns True when matches were shown, so the caller can stop there:
    the every-chain search (up to a minute on a cold cache) runs only
    when the visitor asks for more."""
    try:
        instant = C.search_catalogue(term)
    except Exception:
        return False
    if instant.empty:
        return False
    age = C.built_age()
    when = (
        f"collected {age:.0f} h ago"
        if age is not None and age >= 1
        else "collected just now"
        if age is not None
        else "already collected"
    )
    st.caption(
        f"Everyday matches, {when} — tap one to compare prices. {D.price_age_label()}"
    )
    _result_list(instant.assign(aisle=instant["category"].map(category_name)))
    if st.button(
        "Search every chain for more (can take up to a minute)",
        key=f"pc_wide_btn_{query}",
    ):
        st.session_state[f"pc_wide_{query}"] = True
        st.rerun()
    return True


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
        placeholder="Product name (milk, במבה…) or barcode",
        icon=":material/search:",
    )
    hints = {q: f"{en}  ·  \u2067{q}\u2069" for q, en in SEARCH_SUGGESTIONS}
    if not st.query_params.get("barcode") and not D.is_barcode(
        (st.session_state.get("pc_query") or "").strip()
    ):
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

    term = ENGLISH_TERMS.get(query.lower(), query)
    if term != query:
        st.caption(f"Showing products named {ui.iso(term)} ({query}).")
    if (
        not D.is_barcode(query)
        and not st.session_state.get(f"pc_wide_{query}")
        and _instant_matches(term, query)
    ):
        return None
    try:
        with st.spinner(
            "Searching every chain's catalogue — this can take up to a minute…"
        ):
            results = D.search_products(term)
    except OSMError as err:
        ui.report_error(err, "the product search")
        return None
    complete = results.attrs.get("complete", True)
    if results.empty:
        if complete:
            st.info(
                "Nothing matched. Product names are in Hebrew; try a Hebrew word, a common English one like milk, or a barcode.",
                icon=":material/search_off:",
            )
        else:
            st.warning(
                "Some chains didn't answer in time, so nothing came back. Try again in a minute.",
                icon="⏳",
            )
        return None
    if not complete:
        st.caption(
            "Some chains didn't answer in time, so this list may be missing products. "
            "Search again in a minute for a fuller list."
        )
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
    # Most stores first: merge the catalogue's real store counts where the
    # product is collected; uncollected hits keep their feed count.
    try:
        cat = C.products()[["barcode", "stores", "typical"]]
        results = results.merge(cat, on="barcode", how="left")
    except Exception:
        results["stores"] = pd.NA
        results["typical"] = pd.NA
    results["popularity"] = results["stores"].fillna(results["feeds"] * 50)
    norm = results["name"].str.lower()
    results["relevance"] = [
        2 if n.startswith(term.lower()) else 1 if term.lower() in n else 0 for n in norm
    ]
    results = results.sort_values(
        ["relevance", "popularity"], ascending=False, ignore_index=True
    )
    shown = results.head(40).assign(aisle=lambda d: d["cat"].map(category_name))
    st.caption(
        f"{len(results)} products match; stocked by the most stores first. Pick one to compare prices."
        f" {D.price_age_label()}"
    )
    _result_list(shown)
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
    c1, c2, c3 = st.columns([2, 2, 2], vertical_alignment="bottom")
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
        st.toast(f"Added {qty} × {ui.iso(label)}", icon=":material/shopping_cart:")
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
    left, right = st.columns(2, gap="large")
    with left:
        meta = []
        if barcode in STAPLE_LABELS:
            meta.append(f"<b>{ui.esc(STAPLE_LABELS[barcode])}</b>")
        cat = categorize(pp.name)
        meta.append(ui.esc(category_name(cat).split(" ", 1)[-1]))
        if maker:
            meta.append(str(ui.rtl(maker)))
        head = meta[:1] if barcode in STAPLE_LABELS else []
        details = [*meta[len(head):], f"barcode&nbsp;{ui.esc(barcode)}"]
        ui.product_card(
            pp.name,
            ui.markup("<br>".join([*head, " · ".join(details)])),
            STAPLE_EMOJI.get(barcode, CATEGORY_EMOJI.get(cat, "🛒")),
        )
        if nav.home_town() in options and f"pc_town_{barcode}" not in st.session_state:
            st.session_state[f"pc_town_{barcode}"] = nav.home_town()
        where = st.selectbox(
            "Where are you shopping?",
            options,
            format_func=labels.get,
            key=f"pc_town_{barcode}",
            on_change=lambda: nav.set_home_town(
                ""
                if st.session_state[f"pc_town_{barcode}"] == ALL_ISRAEL
                else st.session_state[f"pc_town_{barcode}"]
            ),
        )
    local = pp.stores if where == ALL_ISRAEL else pp.stores[pp.stores["city_key"] == where]
    place = (
        "in Israel"
        if where == ALL_ISRAEL
        else f"in {local['city_en'].iloc[0] or ui.iso(local['city'].iloc[0])}"
    )

    best = local.iloc[0]
    priciest = local.iloc[-1]
    typical_local = float(local["price"].median())
    saving = (1 - best["price"] / typical_local) * 100 if typical_local else np.nan
    sub = f"at {ui.place(best['banner'], best['store_name'], best['city'], best['city_en'])}"
    if np.isfinite(saving) and saving >= 0.5:
        sub += f", <span class='good'><b>{saving:.0f}% below typical</b></span>"
    n = local["store_id"].nunique()
    with right:
        usual = D.banner_summary(local, typical_local)
        usual = usual[usual["stores"] >= CHAIN_MIN_STORES]
        if where == ALL_ISRAEL and not usual.empty:
            top = usual.iloc[0]
            ui.answer(
                ui.ils(top["median"]),
                f"usual price at {top['banner']}, the cheapest chain",
                ui.markup(
                    f"Lowest single store: <b>{ui.ils(best['price'])}</b> {sub}"
                    f"<br>Typical price in Israel: <b>{ui.ils(typical_local)}</b>, dearest "
                    f"<b>{ui.ils(priciest['price'])}</b>. Pick your town for prices near you."
                ),
            )
        else:
            ui.answer(
                ui.ils(best["price"]),
                f"cheapest single store {place}",
                ui.markup(
                    f"{sub}<br>Typical price {place}: <b>{ui.ils(typical_local)}</b>, dearest "
                    f"<b>{ui.ils(priciest['price'])}</b>. Sold at {n:,} store{'s' if n != 1 else ''}."
                ),
            )
        st.caption(
            f"{D.price_age_label()} Shelf prices from the chains' own published files."
        )
        with st.container(key="pc_buy"):
            _add_to_basket(pp)

    view = (
        st.segmented_control(
            "View", VIEWS, default=VIEWS[0], key=f"pc_view_{barcode}", label_visibility="collapsed"
        )
        or VIEWS[0]
    )
    if view == "Chains":
        _by_banner(pp, local, typical_local)
    elif view == "Towns":
        _by_town(pp)
    elif view == "Stores":
        _every_store(local)
    elif view == "Deals":
        _deals(pp)
    else:
        _spread(pp, local, typical_local)


def _branch(r: dict) -> str:
    """A second line naming the branch, unless its name only repeats the town."""
    name = (r.get("store_name") or "").strip()
    return f"<br>{ui.bdi(name)}" if name and name != (r.get("city") or "").strip() else ""


def _by_banner(pp: D.ProductPrices, local: pd.DataFrame, typical: float) -> None:
    summary = D.banner_summary(local, typical)
    def chain_rows(part: pd.DataFrame, start: int) -> None:
        out = []
        for i, r in enumerate(part.to_dict("records"), start):
            vs = r["vs_typical"]
            word = (
                "about typical"
                if abs(vs) < 0.5
                else f"{abs(vs):.0f}% {'below' if vs < 0 else 'above'} typical"
            )
            out.append(
                f"<div class='row rank'><span class='emo'>{i}</span>"
                f"<span class='nm'>{ui.esc(r['banner'])}<small>{int(r['stores']):,} "
                f"store{'s' if r['stores'] != 1 else ''}, from {ui.ils(r['min'])}</small></span>"
                f"<span class='p'>{ui.ils(r['median'])}"
                f"<small class='{'less' if vs <= -0.5 else ''}'>{word}</small></span></div>"
            )
        ui.render_html(ui.markup("".join(out)))

    # Chains with one or two stores go last: one corner shop isn't "the cheapest chain".
    ranked = summary.assign(_small=summary["stores"] < CHAIN_MIN_STORES).sort_values(["_small", "median", "min"])
    left, right = st.columns([3, 2], gap="large")
    with left:
        ui.section(
            "Cheapest chains",
            f"The usual price at each chain. Chains with fewer than {CHAIN_MIN_STORES} stores are listed last.",
        )
        chain_rows(ranked.head(8), 1)
        if len(ranked) > 8:
            with st.expander(f"Show all {len(ranked)}"):
                chain_rows(ranked.iloc[8:], 9)
    with right:
        ui.section("Cheapest stores", "The lowest shelf prices, store by store.")
        ui.render_html(
            ui.markup(
                "".join(
                    f"<div class='row rank'><span class='emo'>{i}</span>"
                    f"<span class='nm'>{ui.esc(r['banner'])}<small>"
                    f"{ui.bilingual(r['city_en'], r['city']) or 'Town not listed'}"
                    f"{' (VAT-free)' if is_vat_free_city(r['city']) else ''}"
                    f"{_branch(r)}</small></span>"
                    f"<span class='p'>{ui.ils(r['price'])}</span></div>"
                    for i, r in enumerate(local.head(6).to_dict("records"), 1)
                )
            )
        )
    with st.expander("Price range chart and table", icon=":material/bar_chart:"):
        st.caption(
            "Line: cheapest to dearest store of that chain. Dot and label: its typical price. "
            "Dashed: the typical price across all stores here."
        )
        ui.range_chart(
            summary.head(30),
            reference=typical,
            tooltip=[
                alt.Tooltip("banner:N", title="Chain"),
                alt.Tooltip("stores:Q", title="Stores", format=","),
                alt.Tooltip("min:Q", title="Cheapest store (₪)", format=",.2f"),
                alt.Tooltip("median:Q", title="Typical (₪)", format=",.2f"),
                alt.Tooltip("max:Q", title="Dearest store (₪)", format=",.2f"),
                alt.Tooltip("vs_typical:Q", title="vs. typical (%)", format="+.1f"),
            ],
        )
        st.dataframe(
            summary,
            hide_index=True,
            column_config=_money_cols(
                {
                    "banner": "Chain",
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
        f"typical ({ui.ils(pp.typical)}). Hover an area for its typical price, cheapest store, "
        "and how many stores it covers.",
    )
    ui.ramp_legend(
        "Typical price in the area",
        f"cheaper ({ui.pct(-limit)})",
        f"pricier ({ui.pct(limit)})",
        (DIV_LOW, DIV_MID, DIV_HIGH),
        mid="amber = about typical · unshaded = not sold there",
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
        ui.map_deck(
            ui.choropleth(towns, tooltip=tip),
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
        "At the 16 biggest banners that sell it. 'Per unit' is the price of one under the deal. "
        "Club and coupon deals need a membership or coupon.",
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
        "Compare prices",
        "Look up any product and see what every chain and store charges for it, "
        "where it's cheapest near you, and what deals are running.",
    )
    picked = _search_block()
    if picked is not None and str(picked) != st.query_params.get("barcode"):
        st.query_params["barcode"] = str(picked)
    raw = st.query_params.get("barcode")
    barcode = int(raw) if raw and re.fullmatch(r"[0-9]{1,14}", raw) else None
    if barcode is None:
        _quick_picks()
        return
    _render_product(barcode)
