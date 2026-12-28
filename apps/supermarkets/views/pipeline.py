"""Data pipeline: how fresh each feed is and what was processed lately."""

from __future__ import annotations

import altair as alt
import data as D
import nav
import numpy as np
import pandas as pd
import streamlit as st
import ui
import weekday as W
from config import (
    AXIS,
    GRID,
    INK,
    INK_2,
    LIVE_FEED_DAYS,
    STATUS_CRITICAL,
    STATUS_GOOD,
    STATUS_WARNING,
)
from osm_client import OSMError

STATUS_COLORS = {"Fresh": STATUS_GOOD, "Late": STATUS_WARNING, "Stale": STATUS_CRITICAL}
STATUS_ICONS = {"Fresh": "✓", "Late": "!", "Stale": "✕", "No data": "–"}


def _freshness_chart(df: pd.DataFrame) -> None:
    d = df.dropna(subset=["hours"]).copy()
    d["label"] = d.apply(lambda r: f"{STATUS_ICONS[r['status']]} {r['hours']:.0f} h", axis=1)
    d["_updated"] = d["last_update"].dt.tz_convert(D.ISRAEL_TZ).dt.strftime("%a %d %b, %H:%M")
    base = alt.Chart(d).encode(
        y=alt.Y(
            "banner:N",
            sort=d["banner"].tolist(),
            title=None,
            axis=alt.Axis(
                labelColor=INK, labelLimit=320, ticks=False, domain=False, labelPadding=8
            ),
        ),
        tooltip=[
            alt.Tooltip("banner:N", title="Feed"),
            alt.Tooltip("status:N", title="Status"),
            alt.Tooltip("hours:Q", title="Hours since newest file", format=".1f"),
            alt.Tooltip("_updated:N", title="Newest file (Israel time)"),
            alt.Tooltip("stores:Q", title="Stores", format=","),
        ],
    )
    bars = base.mark_bar(size=12, cornerRadiusEnd=4).encode(
        x=alt.X(
            "hours:Q",
            title="Hours since the newest file",
            scale=alt.Scale(type="symlog"),
            axis=alt.Axis(
                labelColor=INK_2,
                titleColor=INK_2,
                titleFontWeight="normal",
                gridColor=GRID,
                domainColor=AXIS,
                values=[0, 1, 3, 6, 12, 24, 48, 96, 240, 720, 2000],
            ),
        ),
        color=alt.Color(
            "status:N",
            scale=alt.Scale(domain=list(STATUS_COLORS), range=list(STATUS_COLORS.values())),
            legend=None,
        ),
    )
    text = base.mark_text(align="left", dx=5, color=INK_2, fontSize=11).encode(
        x="hours:Q", text="label:N"
    )
    chart = (
        (bars + text)
        .properties(height=22 * len(d) + 50)
        .configure(background="transparent", font=ui.FONT)
        .configure_view(strokeWidth=0)
    )
    st.altair_chart(chart, theme=None, width="stretch")


def render() -> None:
    ui.page_intro(
        "Data pipeline",
        "How fresh each chain's price feed is.",
    )
    try:
        raw, feeds = D.pipeline()
    except OSMError as err:
        ui.waiting(
            "Feed status isn't available right now",
            "The data service didn't answer. Prices elsewhere come from the last saved copy.",
            [(nav.page("overview"), "Back to prices", ":material/storefront:")],
        )
        st.button("Try again", icon=":material/refresh:")
        st.stop()

    if raw.get("_saved_at"):
        st.warning(
            "The pipeline status service is slow right now, so this shows the status saved "
            f"{D.ago(pd.Timestamp(raw['_saved_at']))}. Feed ages are counted from now. "
            "It switches back to live figures on its own.",
            icon="⏳",
        )

    # The upstream calls itself healthy even when no feed is fresh
    # (2026-12-28: 0 of 79 fresh, status "healthy"); derive the word
    # from feed ages so the chip never overstates freshness.
    _fresh = int((feeds["hours"] <= 26).sum()) if len(feeds) else 0
    if len(feeds) and _fresh == 0:
        status = "behind"
    elif len(feeds) and _fresh * 2 < len(feeds):
        status = "degraded"
    else:
        status = (raw.get("status") or "unknown").lower()
    color = {"healthy": STATUS_GOOD, "degraded": STATUS_WARNING}.get(status, STATUS_CRITICAL)
    icon = {"healthy": "✓", "degraded": "!"}.get(status, "✕")
    last = pd.to_datetime(raw.get("lastOverallUpdate"), utc=True, errors="coerce")
    ui.render_html(ui.chip(f"{icon} Pipeline {status}", color))
    n = feeds["status"].value_counts()
    cut_h = LIVE_FEED_DAYS * 24
    stale = feeds[feeds["hours"].isna() | (feeds["hours"] > cut_h)].sort_values(
        "hours", ascending=False, na_position="first"
    )
    newest = feeds["last_update"].max()
    ui.hero(
        D.ago(last),
        "the pipeline last processed a file",
        ui.markup(
            "That is the pipeline's own clock, not the age of the chains' prices: "
            f"the newest file any chain published is <b>{ui.esc(D.ago(newest))}</b>, and "
            f"<b>{len(stale)}</b> feeds have published nothing for over {LIVE_FEED_DAYS} days "
            "(listed below).<br>"
            f"<b>{raw.get('totalChains', len(feeds))}</b> chain feeds · <b>{n.get('Fresh', 0)}</b> updated within "
            f"a day · <b>{n.get('Late', 0)}</b> late (1–3 days) · <b>{n.get('Stale', 0) + n.get('No data', 0)}</b> "
            f"stale or empty"
        ),
    )
    ui.stat_tiles(
        [
            (
                "Price rows held",
                ui.compact(feeds["price_rows"].sum()),
                "Price records stored for all feeds, incl. history.",
            ),
            (
                "Shelf prices current",
                ui.compact(feeds["listings_now"].sum()),
                "Rows in each feed's latest price file.",
            ),
            (
                "Promotion rows",
                ui.compact(feeds["promo_rows"].sum()),
                "Deal records held, one per deal per branch.",
            ),
            ("Stores covered", f"{int(feeds['stores'].sum()):,}", "Stores across all feeds."),
        ]
    )

    if not stale.empty:
        ui.section(
            f"Stale feeds: no new file for over {LIVE_FEED_DAYS} days",
            'These feeds are left out of the headline counts, the price comparisons, "cheapest at" '
            "and the deals; their old prices are not shown as current.",
        )
        st_tbl = stale.assign(
            days=(stale["hours"] / 24).round(0),
            kind=np.where(stale["is_real"], "Left out of the counts", "Empty or placeholder feed"),
        )
        st.dataframe(
            st_tbl[["banner", "days", "last_update", "stores", "listings_now", "kind"]],
            hide_index=True,
            column_config={
                "banner": "Feed",
                "days": st.column_config.NumberColumn("Days since newest file", format="%d"),
                "last_update": st.column_config.DatetimeColumn("Newest file", format="D MMM YYYY"),
                "stores": st.column_config.NumberColumn("Stores", format="localized"),
                "listings_now": st.column_config.NumberColumn("Old prices", format="localized"),
                "kind": "Status",
            },
        )

    ui.section(
        "Freshness by feed",
        "Hours since each feed's newest file (log scale). Daily files are normal; "
        "some chains publish several times a day.",
    )
    ui.legend(
        "",
        [
            (
                f"{STATUS_ICONS[s]} {s}{' (≤ 26 h)' if s == 'Fresh' else ' (≤ 3 days)' if s == 'Late' else ''}",
                c,
            )
            for s, c in STATUS_COLORS.items()
        ],
    )
    _freshness_chart(feeds)

    ui.section(
        "Day-of-week prices",
        "Friday/Saturday against Monday/Tuesday, per chain, from our own daily "
        "produce snapshots. Shown only with enough days and items behind it; "
        "until then this says so instead of guessing.",
    )
    try:
        _eff = W.weekend_effect(W.load_chain_history())
        _chains = D.chains_df()
        _brand = dict(zip(_chains["chain_id"].astype(str), _chains["banner"], strict=False))
        if _eff.empty:
            st.caption(
                "Not enough per-chain history yet. Daily snapshots now record "
                "each chain's median, so this fills in over the coming weeks."
            )
        else:
            _tbl = _eff.assign(
                brand=_eff["chain_id"].map(_brand).fillna("Unknown chain")
            )[["brand", "weekend_pct", "items", "weeks"]]
            st.dataframe(
                _tbl,
                hide_index=True,
                column_config={
                    "brand": "Chain",
                    "weekend_pct": st.column_config.NumberColumn(
                        "Weekend vs Mon/Tue (%)", format="%+.1f%%"
                    ),
                    "items": "Items",
                    "weeks": "Weeks",
                },
            )
    except Exception:
        st.caption("Day-of-week check unavailable right now.")

    try:
        files = D.files_timeline(48, 60)
        rows = D.rows_timeline(48, 60)
    except OSMError as err:
        ui.report_error(err, "the processing timeline")
        return

    ui.section(
        "Files processed per hour, last 48 hours",
        "One row per source site; red = few files that hour, green = many. Grey cells: nothing processed.",
    )
    if not files.empty:
        active = files.groupby("site")["files"].sum()
        files = files[files["site"].isin(active[active > 0].index)]
        ui.time_heatmap(
            files,
            x="start",
            y="site",
            value="files",
            value_title="Files",
            tooltip=[
                alt.Tooltip("site:N", title="Source"),
                alt.Tooltip("start:T", title="Hour", format="%a %d %b, %H:%M"),
                alt.Tooltip("files:Q", title="Files", format=","),
            ],
        )
        st.caption(
            f"{int(files['files'].sum()):,} files from {files['site'].nunique()} sources in 48 hours."
        )

    if not rows.empty:
        per_hour = rows.groupby("start", as_index=False)[["loaded", "published"]].sum()
        ui.section(
            "Rows published per hour",
            "Price and promotion rows parsed from those files and published to the API.",
        )
        ui.column_chart(
            per_hour,
            x="start",
            y="published",
            y_title="Rows",
            tooltip=[
                alt.Tooltip("start:T", title="Hour", format="%a %d %b, %H:%M"),
                alt.Tooltip("published:Q", title="Rows published", format=","),
                alt.Tooltip("loaded:Q", title="Rows read", format=","),
            ],
        )
        top = (
            rows.groupby("site", as_index=False)["published"]
            .sum()
            .sort_values("published", ascending=False)
        )
        top = top[top["published"] > 0].head(15)
        ui.hbar_chart(
            top,
            label="site",
            value="published",
            value_title="Rows published in 48 h",
            keep_order=True,
            fmt="~s",
            tooltip=[
                alt.Tooltip("site:N", title="Source"),
                alt.Tooltip("published:Q", title="Rows", format=","),
            ],
        )

    with st.expander("All feeds", icon=":material/table:"):
        st.dataframe(
            feeds[
                [
                    "banner",
                    "status",
                    "hours",
                    "last_update",
                    "stores",
                    "listings_now",
                    "price_rows",
                    "promo_rows",
                ]
            ],
            hide_index=True,
            column_config={
                "banner": "Feed",
                "status": "Status",
                "hours": st.column_config.NumberColumn("Hours since", format="%.1f"),
                "last_update": st.column_config.DatetimeColumn(
                    "Newest file", format="D MMM, HH:mm"
                ),
                "stores": "Stores",
                "listings_now": st.column_config.NumberColumn("Current prices", format="localized"),
                "price_rows": st.column_config.NumberColumn("Price rows held", format="localized"),
                "promo_rows": st.column_config.NumberColumn("Deal rows", format="localized"),
            },
        )
