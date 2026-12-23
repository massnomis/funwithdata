"""Who sells what: a stores-by-items matrix and a profile of every chain and store."""

from __future__ import annotations

import altair as alt
import assortment as A
import catalog as C
import jobs
import pandas as pd
import produce as P
import streamlit as st
import ui
from categories import CATEGORY_LABEL, CATEGORY_ORDER, category_name
from config import DIV_HIGH, DIV_LOW, NEUTRAL, SEQ_GREEN, SURFACE
from osm_client import OSMError

TIER_COLOR = {"Discount": DIV_LOW, "Mid-priced": NEUTRAL, "Premium": DIV_HIGH}


def _failure_where() -> str | None:
    """Name the data source that actually failed on this page."""
    catalogue_failed = C.STATUS.state == "error"
    produce_failed = P.STATUS.state == "error"
    if catalogue_failed and produce_failed:
        return "the product catalogue and fruit and vegetable prices"
    if catalogue_failed:
        return "the product catalogue"
    if produce_failed:
        return "fruit and vegetable prices"
    return None


def render() -> None:
    ui.page_intro(
        "Who sells what",
        "How wide each banner's range is, how its prices compare, and which aisles it is strong in.",
    )
    try:
        a = A.load()
    except OSMError as err:
        ui.report_error(err, "the store directory")
        st.stop()
    if a.empty:
        where = _failure_where()
        if where:
            ui.error_card(where, retry=jobs.retry_failed, retry_active=jobs.retry_active)
            return
        st.info(
            "The product catalogue and produce prices are still being built in the background. "
            "This page fills in once they are ready.",
            icon="⏳",
        )
        return

    ranked = a.banners[a.banners["ranked"]]
    ui.stat_tiles(
        [
            (
                "Items compared",
                f"{a.inputs.items['item_id'].nunique():,}",
                "Catalogue products plus fruit and vegetables",
            ),
            (
                "Banners profiled",
                f"{len(ranked):,}",
                f"Banners with at least {A.MIN_PROFILE_STORES} pricing stores",
            ),
            ("Stores profiled", f"{len(a.stores):,}", None),
            (
                "Discount · mid · premium",
                " · ".join(str(int((ranked["tier"] == t).sum())) for t in A.TIERS),
                f"Discount: usual price {abs(A.DISCOUNT_AT):.0f}% or more under typical. "
                f"Premium: {A.PREMIUM_AT:.0f}% or more over.",
            ),
        ]
    )
    if not a.has_store_prices:
        st.caption(
            "Store-by-store catalogue prices arrive with the next catalogue build; until then the "
            "store profiles use fruit and vegetable prices only."
        )

    ui.section("How the chains differ")
    lines = A.differences(a.banners, a.aisles, a.stores)
    ui.render_html(
        ui.markup("<div class='note'>" + "<br>".join(f"• {ui.esc(s)}" for s in lines) + "</div>")
    )

    _profiles(a)
    _aisle_matrix(a)
    _item_matrix(a)
    _stores(a)


# ---------------------------------------------------------------------------


def _profiles(a: A.Assortment) -> None:
    ui.section(
        "Chain profiles",
        "Each banner placed by how much of the compared range it sells (across) and its usual "
        "price against the typical price (up is dearer). Bigger dots have more stores.",
    )
    b = a.banners[a.banners["ranked"]].dropna(subset=["level"]).copy()
    if b.empty:
        st.caption("Not enough data yet.")
        return
    b["breadth_pct"] = b["breadth"] * 100
    b["strong_txt"] = b["strong"].map(
        lambda k: ", ".join(CATEGORY_LABEL.get(x, x) for x in k) or "–"
    )
    lim = max(10.0, float(b["level"].abs().max()) + 2)
    dots = (
        alt.Chart(b)
        .mark_circle(opacity=0.85, stroke=SURFACE, strokeWidth=1)
        .encode(
            x=alt.X(
                "breadth_pct:Q",
                title="Share of compared items it sells (%)",
                axis=ui._axis_x(),
                scale=alt.Scale(zero=False),
            ),
            y=alt.Y(
                "level:Q",
                title="Usual price vs typical (%)",
                axis=ui._axis_x(format="+~f"),
                scale=alt.Scale(domain=[-lim, lim]),
            ),
            size=alt.Size("stores:Q", scale=alt.Scale(range=[40, 900]), legend=None),
            color=alt.Color(
                "tier:N",
                scale=alt.Scale(domain=list(TIER_COLOR), range=list(TIER_COLOR.values())),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("banner:N", title="Banner"),
                alt.Tooltip("brand:N", title="Chain"),
                alt.Tooltip("tier:N", title="Price tier"),
                alt.Tooltip("level:Q", title="Usual price vs typical (%)", format="+.1f"),
                alt.Tooltip("breadth_pct:Q", title="Items it sells (%)", format=".0f"),
                alt.Tooltip("stores:Q", title="Stores"),
                alt.Tooltip("strong_txt:N", title="Stocks more than most"),
            ],
        )
    )
    labels = (
        alt.Chart(_label_rows(b, lim))
        .mark_text(align="left", dx=8, fontSize=11, color=ui.INK_2)
        .encode(x="breadth_pct:Q", y="level:Q", text="banner:N")
    )
    zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color=ui.AXIS).encode(y="y:Q")
    ui._show(alt.layer(zero, dots, labels).properties(height=440))
    ui.legend("Price tier", list(TIER_COLOR.items()))

    brands = sorted(b["brand"].unique())
    pick = st.multiselect("Chains", brands, placeholder="All chains", key="as_brands")
    shown = b[b["brand"].isin(pick)] if pick else b
    ui.cards([_card(r) for r in shown.sort_values("stores", ascending=False).to_dict("records")])


LABEL_WIDTH = 340  # px of plot width assumed when spacing names: a phone's, so none collide there


def _label_rows(
    b: pd.DataFrame, lim: float, keep: int = 12, width: float = LABEL_WIDTH
) -> pd.DataFrame:
    """The biggest banners whose name would not run into a name already placed.
    Altair has no label collision, so this keeps a label only when its box, roughly
    sized from the chart's scales (width by 440 pixels), clears the others and the
    dots of bigger banners. The width is a phone's, so a wide screen shows fewer
    names than it could, but no screen shows them on top of each other."""
    if b.empty:
        return b
    x_span = max(float(b["breadth_pct"].max() - b["breadth_pct"].min()), 1.0)
    px_x, px_y = width / x_span, 440 / (2 * lim)
    placed: list[tuple[float, float, float, float]] = []
    dots = {
        r.Index: (
            r.breadth_pct * px_x - 5,
            r.breadth_pct * px_x + 5,
            -r.level * px_y - 5,
            -r.level * px_y + 5,
        )
        for r in b.itertuples()
    }
    rows = []

    def hits(box, others) -> bool:
        x0, x1, y0, y1 = box
        return any(x0 < bx1 and bx0 < x1 and y0 < by1 and by0 < y1 for bx0, bx1, by0, by1 in others)

    order = b.sort_values("stores", ascending=False)
    for n, r in enumerate(order.itertuples()):
        bigger = order.index[:n]
        x0 = r.breadth_pct * px_x + 8
        x1 = x0 + 6.2 * len(str(r.banner))
        y0 = -r.level * px_y - 8
        y1 = y0 + 16
        box = (x0, x1, y0, y1)
        if hits(box, placed) or hits(box, [dots[i] for i in bigger]):
            continue
        placed.append((x0, x1, y0, y1))
        rows.append(r.Index)
        if len(rows) >= keep:
            break
    return b.loc[rows]


def _card(r: dict) -> ui.Markup:
    cls = {"Discount": "low", "Premium": "high"}.get(r["tier"], "flat")
    badge = f"{r['tier']} {A.signed(r['level'])}"
    return ui.markup(
        f"<div class='card'><div class='top'><span class='name' style='min-height:0'>{ui.esc(r['banner'])}</span>"
        f"<span class='badge {cls}'>{ui.esc(badge)}</span></div>"
        f"<div class='was'>{ui.esc(r['brand'])} · {int(r['stores']):,} stores · {ui.esc(r['range'].lower())}, "
        f"{r['breadth'] * 100:.0f}% of items</div>"
        f"<div class='where'>{ui.esc(r['summary'])}</div></div>"
    )


def _banner_order(a: A.Assortment, banners: pd.DataFrame) -> list[str]:
    return banners.sort_values(["level", "stores"], ascending=[True, False])["banner"].tolist()


def _aisle_matrix(a: A.Assortment) -> None:
    ui.section(
        "Who sells what, by aisle",
        "Share of each aisle's compared items sold in at least half the banner's stores. "
        "Cheapest banner at the top.",
    )
    b = a.banners[a.banners["ranked"]]
    d = a.aisles[a.aisles["banner"].isin(b["banner"])].copy()
    if d.empty:
        st.caption("Nothing to chart.")
        return
    d["share_pct"] = d["share"] * 100
    d["aisle_name"] = d["category"].map(category_name)
    d["level_txt"] = d["level"].map(A.signed)
    x_order = [
        category_name(k)
        for k in sorted(d["category"].unique(), key=lambda k: CATEGORY_ORDER.get(k, 99))
    ]
    y_order = _banner_order(a, b)
    chart = (
        alt.Chart(d)
        .mark_rect(cornerRadius=3, stroke=SURFACE, strokeWidth=2)
        .encode(
            x=alt.X(
                "aisle_name:N",
                sort=x_order,
                title=None,
                axis=alt.Axis(
                    labelColor=ui.INK,
                    labelAngle=-38,
                    labelLimit=190,
                    ticks=False,
                    domain=False,
                    orient="top",
                ),
            ),
            y=alt.Y("banner:N", sort=y_order, title=None, axis=ui._axis_y(labelFontSize=11)),
            color=alt.Color(
                "share_pct:Q",
                scale=alt.Scale(domain=[0, 100], range=list(reversed(SEQ_GREEN))),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("banner:N", title="Banner"),
                alt.Tooltip("aisle_name:N", title="Aisle"),
                alt.Tooltip("share_pct:Q", title="Items it sells (%)", format=".0f"),
                alt.Tooltip("sold:Q", title="Items sold"),
                alt.Tooltip("aisle_items:Q", title="Items in the aisle"),
                alt.Tooltip("level_txt:N", title="Its prices here vs typical"),
            ],
        )
        .properties(height=22 * len(y_order) + 140)
    )
    ui._show(chart)
    ui.ramp_legend("Items it sells", "none", "all", tuple(reversed(SEQ_GREEN)))


def _item_matrix(a: A.Assortment) -> None:
    ui.section(
        "Item by item",
        "Coloured by the banner's price against the item's typical price. A gap: not sold there.",
    )
    cats = sorted(a.matrix["category"].unique(), key=lambda k: CATEGORY_ORDER.get(k, 99))
    cat = st.selectbox("Aisle", cats, format_func=category_name, key="as_aisle")
    b = a.banners[a.banners["ranked"]]
    d = a.matrix[
        (a.matrix["category"] == cat) & a.matrix["banner"].isin(b["banner"]) & a.matrix["sells"]
    ].copy()
    if d.empty:
        st.caption("No banner sells this aisle's items yet.")
        return
    d["coverage_pct"] = d["coverage"] * 100
    reach = d.groupby("item")["banner"].nunique().sort_values(ascending=False)
    ui.heatmap(
        d,
        x="item",
        y="banner",
        value="vs",
        x_order=reach.index.tolist(),
        y_order=_banner_order(a, b[b["banner"].isin(d["banner"])]),
        tooltip=[
            alt.Tooltip("item:N", title="Item"),
            alt.Tooltip("banner:N", title="Banner"),
            alt.Tooltip("median:Q", title="Usual price (₪)", format=",.2f"),
            alt.Tooltip("typical:Q", title="Typical price (₪)", format=",.2f"),
            alt.Tooltip("vs:Q", title="vs typical (%)", format="+.0f"),
            alt.Tooltip("coverage_pct:Q", title="Its stores listing it (%)", format=".0f"),
        ],
        limit=25,
    )
    ui.legend("", [("Cheaper than typical", DIV_LOW), ("Dearer than typical", DIV_HIGH)])
    niche = (
        a.reach[(a.reach["category"] == cat) & (a.reach["reach"] < 0.34)]
        if not a.reach.empty
        else pd.DataFrame()
    )
    if not niche.empty:
        st.caption(
            "Sold by only a few banners: "
            + "; ".join(
                f"{r['item']} ({int(r['banners'])})" for r in niche.head(8).to_dict("records")
            )
        )


def _stores(a: A.Assortment) -> None:
    ui.section(
        "Store profiles",
        "Every store's usual price against the typical price, and against the other stores of "
        "its banner, with how many of the compared items it lists.",
    )
    s = a.stores
    if s.empty:
        st.caption("Store profiles need the store-level prices, which aren't built yet.")
        return
    counts = s["banner"].value_counts()
    options = counts.index.tolist()
    banner = st.selectbox(
        "Banner",
        options,
        format_func=lambda x: f"{x} · {counts[x]:,} stores",
        key="as_store_banner",
    )
    d = s[s["banner"] == banner].copy()
    towns = sorted(t for t in d["city"].astype(str).unique() if t)
    town = st.selectbox(
        "Town",
        ["All towns", *towns],
        format_func=lambda t: t if t == "All towns" else ui.town_text(t),
        key="as_store_town",
    )
    if town != "All towns":
        d = d[d["city"] == town]
    d["Store"] = d["store_name"]
    d["Town"] = d["city"].map(ui.town_text)
    view = d.sort_values("level")[
        ["Store", "Town", "level", "vs_banner", "listed", "summary"]
    ].rename(
        columns={
            "level": "vs typical (%)",
            "vs_banner": "vs its banner (%)",
            "listed": "Items listed",
            "summary": "Profile",
        }
    )
    st.dataframe(
        view,
        hide_index=True,
        width="stretch",
        column_config={
            "vs typical (%)": st.column_config.NumberColumn(format="%+.1f"),
            "vs its banner (%)": st.column_config.NumberColumn(format="%+.1f"),
        },
    )
