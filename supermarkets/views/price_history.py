"""Price history: one product's shelf price over time at every chain over.org.il tracks."""

from __future__ import annotations

import altair as alt
import data as D
import over_prices as O
import pandas as pd
import streamlit as st


def _label(item: dict) -> str:
    names = item.get("names") or [""]
    return f"{names[0]} · {item['item_code']} · {len(item.get('chains') or [])} chains"


def _english_chains(frame: pd.DataFrame) -> None:
    """over.org.il names chains in Hebrew; show this site's English name where it has one."""
    if "chain_name" not in frame or frame.empty:
        return
    keys = frame["chain"] if "chain" in frame else [""] * len(frame)
    frame["chain_name"] = [D.chain_en(n, k) for n, k in zip(frame["chain_name"], keys, strict=True)]


def render() -> None:
    st.title("Price history")
    st.caption(
        "Shelf prices over time from the files every food chain publishes, as collected by "
        "over.org.il for 33 chains (including some this site's other pages don't cover). "
        "How far back the record goes depends on the product; the chart gives each one's start."
    )
    q = st.text_input(
        "Product name or barcode",
        st.query_params.get("item", ""),
        key="ph_q",
        placeholder="חלב תנובה 3%",
    )
    try:
        items = O.search(q)
    except O.OverError:
        st.warning("over.org.il did not answer just now. Try again in a minute.")
        return
    if not items:
        if q.strip():
            st.info("No product matched. Try a shorter name or the barcode.")
        return
    item = st.selectbox("Product", items, format_func=_label, key="ph_item")
    code = item["item_code"]
    if st.query_params.get("item") != code:
        st.query_params["item"] = code
    try:
        with st.spinner(
            "Fetching every chain's price history from over.org.il. The first look at a "
            "product can take up to a minute; after that it is kept for 6 hours."
        ):
            hist = O.history(code)
            promos = O.promotions(code)
    except O.OverError:
        st.warning("over.org.il did not answer just now. Try again in a minute.")
        return

    states = [
        {**s, "chain_name": D.chain_en(s.get("chain_name"), s.get("chain"))}
        for s in hist.get("states") or []
    ]
    current = O.current_by_chain(states)
    if not current.empty:
        st.subheader("Today, by chain")
        st.dataframe(
            current.rename(
                columns={
                    "chain_name": "Chain",
                    "stores": "Stores",
                    "min": "Cheapest ₪",
                    "median": "Typical ₪",
                    "max": "Dearest ₪",
                }
            ),
            hide_index=True,
            width="stretch",
        )
        if hist.get("truncated"):
            st.caption(
                "This product is sold in more stores than one answer holds; the table covers the first 2,000."
            )

    steps = O.timeline_steps(hist.get("timeline") or [], pd.Timestamp.now().strftime("%Y-%m-%d"))
    if not steps.empty:
        st.subheader("Price changes over time")
        names = {s["chain"]: s["chain_name"] for s in states if s.get("chain_name")}
        steps["chain_name"] = steps["chain"].map(names).fillna(steps["chain"]).map(D.chain_en)
        low = steps[steps["band"].eq("min_price")]
        st.altair_chart(
            alt.Chart(low)
            .mark_line(interpolate="step-after")
            .encode(
                x=alt.X("date:T", title=None),
                y=alt.Y("price:Q", title="Cheapest store price ₪", scale=alt.Scale(zero=False)),
                color=alt.Color("chain_name:N", title=None, legend=alt.Legend(orient="bottom")),
                tooltip=["chain_name", alt.Tooltip("date:T"), alt.Tooltip("price:Q", format=".2f")],
            )
            .properties(height=320),
            width="stretch",
        )
        start = O.record_start(steps)
        st.caption(
            "A line moves only on the days a chain's cheapest store changed its price."
            + (f" This product's record starts on {start:%-d %B %Y}." if start is not None else "")
        )

    st.subheader("Cheapest in a town")
    city = st.text_input("Town (Hebrew)", "", key="ph_city", placeholder="חיפה")
    if city.strip():
        try:
            local = O.in_town(code, city)
        except O.OverError:
            local = None
            st.warning("over.org.il did not answer just now. Try again in a minute.")
        if local is not None and local["chains"].empty:
            st.info("No store in that town lists this product. Try the town's official spelling.")
        elif local is not None:
            for frame in (local["chains"], local["stores"]):
                _english_chains(frame)
            cols = {
                "chain_name": "Chain",
                "stores": "Stores",
                "min_price": "Cheapest ₪",
                "median_price": "Typical ₪",
                "as_of": "Prices from",
            }
            st.dataframe(
                local["chains"][[c for c in cols if c in local["chains"]]].rename(columns=cols),
                hide_index=True,
                width="stretch",
            )
            if not local["stores"].empty:
                scols = {
                    "chain_name": "Chain",
                    "store_name": "Store",
                    "address": "Address",
                    "price": "Price ₪",
                    "since": "At this price since",
                }
                st.markdown(
                    f"**Cheapest stores** (of {local['store_count']:,} in town that list it)"
                )
                st.dataframe(
                    local["stores"][[c for c in scols if c in local["stores"]]].rename(
                        columns=scols
                    ),
                    hide_index=True,
                    width="stretch",
                )

    if not promos.empty:
        _english_chains(promos)
        st.subheader("Promotions now")
        cols = {
            "chain_name": "Chain",
            "description": "Promotion",
            "discounted_price": "Price ₪",
            "min_qty": "Min. quantity",
            "end_date": "Ends",
            "stores": "Stores",
        }
        show = promos[[c for c in cols if c in promos]].rename(columns=cols)
        st.dataframe(show, hide_index=True, width="stretch")
        st.caption("Many promotions need a club card, a coupon or a minimum quantity.")
    st.caption("Source: chains' price files under the Food Act, via over.org.il's open API.")
