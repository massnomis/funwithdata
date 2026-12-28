"""Price history: shelf prices over time, plus longer-term Tzrifin and staple series."""

from __future__ import annotations

import logging

import altair as alt
import catalog as C
import data as D
import over_prices as O
import pandas as pd
import streamlit as st
import ui
import wholesale as W
from config import SEARCH_SUGGESTIONS, STAPLES

log = logging.getLogger(__name__)
HISTORY_UNAVAILABLE = (
    "The long-term history service isn't responding right now. Try again in a few minutes."
)


def _label(item: dict) -> str:
    names = item.get("names") or [""]
    return f"{names[0]} · {item['item_code']} · {len(item.get('chains') or [])} chains"


def _english_chains(frame: pd.DataFrame) -> None:
    """over.org.il names chains in Hebrew; show this site's English name where it has one."""
    if "chain_name" not in frame or frame.empty:
        return
    keys = frame["chain"] if "chain" in frame else [""] * len(frame)
    frame["chain_name"] = [D.chain_en(n, k) for n, k in zip(frame["chain_name"], keys, strict=True)]


@st.cache_data(ttl=12 * 3600, show_spinner=False)
def _monthly_history(product_id: int, site: int, day: str) -> pd.DataFrame:
    # A failure is not cached: the caller shows a notice and the next visit asks again.
    return W.monthly_history(product_id, site)


@st.cache_data(ttl=12 * 3600, show_spinner=False)
def _yearly_history(product_id: int, site: int, day: str) -> pd.DataFrame:
    # A failure is not cached: the caller shows a notice and the next visit asks again.
    return W.yearly_history(product_id, site)


def _shelf_history() -> None:
    if "ph_q" not in st.session_state:
        st.session_state["ph_q"] = st.query_params.get("item", "")
    q = st.text_input("Product name or barcode", key="ph_q", placeholder="חלב תנובה 3%")
    if not q.strip():
        st.pills(
            "Try",
            [term for term, _ in SEARCH_SUGGESTIONS[:5]],
            format_func=lambda t: f"{dict(SEARCH_SUGGESTIONS)[t]}  ·  \u2067{t}\u2069",
            key="ph_pill",
            on_change=lambda: st.session_state.update(ph_q=st.session_state["ph_pill"] or ""),
            label_visibility="collapsed",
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


def _tzrifin_history() -> None:
    lat = W.latest(1)
    if lat.empty:
        st.info("The Tzrifin wholesale survey is still loading. Try again shortly.")
        return
    hist = W.daily(1)
    day = str(W.survey_date(1).date())
    st.markdown("#### Tzrifin wholesale market")
    st.caption(
        "Wholesale fruit and vegetable prices at Tzrifin, from the Ministry of Agriculture's "
        "daily survey. Daily covers the stored year, monthly about two years, and yearly about six."
    )
    opts = lat.sort_values(["item", "variety"])
    labels = {
        int(r["product_id"]): f"{r['item']} — {r['variety']}  ·  {r['name']}"
        for _, r in opts.iterrows()
    }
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
        key="ph_tz_item",
    )
    view = (
        c2.segmented_control(
            "Show",
            ["Daily, past year", "Monthly, two years", "Yearly, about six years"],
            default="Daily, past year",
            key="ph_tz_view",
        )
        or "Daily, past year"
    )
    if view.startswith("Daily"):
        h = hist[hist["product_id"] == pid]
        when_fmt, title = "%a %-d %b %Y", "Market day"
    elif view.startswith("Monthly"):
        try:
            h = _monthly_history(pid, 1, day)
        except Exception:
            log.exception("monthly history for %s failed", pid)
            st.caption(HISTORY_UNAVAILABLE)
            return
        when_fmt, title = "%B %Y", "Month"
    else:
        try:
            h = _yearly_history(pid, 1, day)
        except Exception:
            log.exception("yearly history for %s failed", pid)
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
    chart = (
        alt.Chart(long)
        .mark_line(
            strokeWidth=2,
            point=alt.OverlayMarkDef(size=18) if not view.startswith("Daily") else False,
        )
        .encode(
            x=alt.X(
                "date:T",
                title=None,
                axis=ui._axis_x(
                    format="%Y" if view.startswith("Yearly") else "%b %Y",
                    labelAngle=0,
                    grid=False,
                    tickCount="year" if view.startswith("Yearly") else "month",
                ),
            ),
            y=alt.Y(
                "price:Q",
                title="Wholesale ₪",
                scale=alt.Scale(zero=False),
                axis=alt.Axis(format=",.2f"),
            ),
            color=alt.Color(
                "grade:N",
                title=None,
                scale=alt.Scale(domain=["Class A", "Premium"], range=["#d5dbd7", "#56615b"]),
                legend=alt.Legend(orient="bottom"),
            ),
            tooltip=[
                alt.Tooltip("date:T", title=title, format=when_fmt),
                alt.Tooltip("grade:N", title="Grade"),
                alt.Tooltip("price:Q", title="₪", format=",.2f"),
            ],
        )
        .properties(height=280)
    )
    st.altair_chart(chart, width="stretch")
    if view.startswith("Yearly"):
        st.caption("Yearly points are the Ministry's own yearly averages.")


def _staples_history() -> None:
    st.markdown("#### Staple items")
    st.caption(
        "Typical shelf price over the long run. Dashed: an estimate from under 10% of today's stores. "
        "Exact recent changes are on the Supermarket shelf tab."
    )
    labels = {bc: f"{emoji} {label}" for bc, label, emoji in STAPLES}
    # Top-100 most widely stocked items join the picker; their series uses
    # the same reconstructed monthly typical, labelled as such below.
    try:
        top = C.products().sort_values("stores", ascending=False).head(100)
        for r in top.itertuples():
            labels.setdefault(int(r.barcode), f"{r.name} · {int(r.stores):,} stores")
    except Exception:
        pass
    default_bc = 7290000041445 if 7290000041445 in labels else next(iter(labels))
    bc = st.selectbox(
        "Staple or top-100 popular item",
        list(labels),
        index=list(labels).index(default_bc),
        format_func=labels.get,
        key="ph_st_item",
    )
    try:
        prices = D.staples_prices(block=False)
        pp = (prices or {}).get(int(bc))
        if pp is None:
            pp = D.product_prices(int(bc))
    except Exception:
        pp = None
    if pp is None or pp.empty:
        st.info("The staples' prices aren't available right now. Try again in a minute.")
        return
    long = D.long_price_history(
        pp.stores,
        min_stores=31,
        min_share=0.02,
        start=pd.Timestamp("2020-01-01"),
    )
    if long.empty:
        st.info("Not enough stores have a long-enough unchanged price to chart this item yet.")
        return
    first, last = long.iloc[0], long.iloc[-1]
    st.caption(
        f"Typical today: ₪{last['typical']:,.2f} across {int(last['stores']):,} stores. "
        f"The line starts {first['date']:%B %Y}, when {int(first['stores']):,} stores were on record."
    )
    low = long[long["low_coverage"]]
    full = long[~long["low_coverage"]]

    def line(frame: pd.DataFrame, dashed: bool) -> alt.Chart:
        if dashed:
            chart = alt.Chart(frame).mark_line(point=True, strokeDash=[4, 2], strokeWidth=2)
        else:
            chart = alt.Chart(frame).mark_line(point=True, strokeWidth=2)
        return chart.encode(
            x=alt.X(
                "date:T",
                title=None,
                axis=ui._axis_x(format="%b %Y", labelAngle=0, grid=False, tickCount="month"),
            ),
            y=alt.Y(
                "typical:Q",
                title="Typical shelf price ₪",
                scale=alt.Scale(zero=False),
                axis=alt.Axis(format=",.2f"),
            ),
            tooltip=[
                alt.Tooltip("date:T", title="Month", format="%B %Y"),
                alt.Tooltip("typical:Q", title="Typical ₪", format=",.2f"),
                alt.Tooltip("stores:Q", title="Stores on record", format=","),
            ],
        )

    layers = [line(low, True)] if len(low) else []
    if len(full):
        layers.append(line(full, False))
    chart = layers[0] if len(layers) == 1 else alt.layer(*layers)
    chart = chart.properties(height=280)
    st.altair_chart(chart, width="stretch")
    if len(low):
        st.caption(
            f"The dashed part is an estimate from {int(first['stores']):,} stores on record in "
            f"{first['date']:%B %Y}; most never published a newer "
            "price, so a flat line does not prove prices stood still."
        )


def render() -> None:
    st.title("Price history")
    st.caption("Shelf prices over time at 33 chains, plus wholesale prices at Tzrifin.")
    tabs = st.tabs(["Supermarket shelf", "Tzrifin wholesale", "Staples"])
    with tabs[0]:
        _shelf_history()
    with tabs[1]:
        _tzrifin_history()
    with tabs[2]:
        _staples_history()
    st.caption("Shelf source: chains' price files under the Food Act, via over.org.il's open API.")
