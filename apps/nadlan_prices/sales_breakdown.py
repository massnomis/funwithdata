"""Sales breakdown tab: what an apartment sells for by rooms, size, age, town and quarter.

Built from the individual deals in the app's SQLite database (``deals`` table), dwellings and full
ownership only (``deals.apartments`` and ``deals.full_share``). The functions above ``render`` are
plain pandas and need no Streamlit, so they can be tested alone.

Rules for the messy columns (each one is checked in tests/test_sales_breakdown.py):

- ``rooms`` 0 or missing is *unknown*, never a studio. Unknown-room deals are kept for the size
  and age views and left out of anything that splits by rooms. Half rooms round up (3.5 -> 4);
  the matrix shows 1 to 6+.
- ``year_built`` 0 or missing is unknown. A year after the deal year means the flat was sold off
  plan or while under construction: bucket "New / planned". Other years go to their decade.
- New vs resale: a deal is *new* when ``year_built`` is the deal year or later (just completed or
  under construction), *resale* when it was built earlier, and *unknown* when the year is missing.
  The Tax Authority data has no explicit new/resale flag, so this is an age-based proxy.
- Price per m² is the published normalised figure; where it is missing it is price / area. Rows
  outside 15-500 m², under ₪100,000, or outside ₪1,000-₪250,000 per m² are dropped as data errors.
- A cell or bar with fewer deals than the chosen minimum is greyed out and has no number.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import date
from pathlib import Path

import deals as dealmod
import numpy as np
import pandas as pd
import present as pr
import quality

HERE = Path(__file__).resolve().parent
HEDONIC_FILE = HERE / "sources" / "hedonic.json"

SIZE_EDGES = [0, 45, 60, 75, 90, 120, np.inf]
SIZE_LABELS = ["<45", "45-60", "60-75", "75-90", "90-120", "120+"]
ROOM_LABELS = ["1", "2", "3", "4", "5", "6+"]
AGE_LABELS = [
    "pre-1960",
    "1960s",
    "1970s",
    "1980s",
    "1990s",
    "2000s",
    "2010s",
    "2020s",
    "New / planned",
]
NEW_LABEL = "New / planned"
STATUS_LABELS = ["new", "resale", "unknown"]
MIN_AREA, MAX_AREA = 15, 500
MIN_PPM, MAX_PPM = 1_000, 250_000
MIN_AMOUNT = 100_000  # below this a 'sale' is almost always a family transfer or a share
DEFAULT_MIN_SAMPLE = 25


# -- cleaning and binning ----------------------------------------------------------------------


def room_bucket(rooms: pd.Series) -> pd.Series:
    """'1'..'5' and '6+'; NaN when the room count is missing or 0 (unknown, not a studio)."""
    r = pd.to_numeric(rooms, errors="coerce")
    r = r.where(r > 0)
    whole = np.floor(r + 0.5)  # half rooms round up
    whole = whole.where(whole >= 1)  # 0.2 rooms is junk, not a studio
    out = pd.Series(np.nan, index=r.index, dtype="object")
    ok = whole.notna()
    out[ok] = whole[ok].clip(upper=6).astype(int).astype(str)
    out[ok & (whole >= 6)] = "6+"
    return out


def size_band(area: pd.Series) -> pd.Series:
    """Size band label for each area, NaN where the area is missing or not positive."""
    a = pd.to_numeric(area, errors="coerce").where(lambda s: s > 0)
    cut = pd.cut(a, SIZE_EDGES, labels=SIZE_LABELS, right=False)
    return cut.astype("object")


def age_bucket(year_built: pd.Series, deal_year: pd.Series) -> pd.Series:
    """Building decade, or 'New / planned' when built after the deal year; NaN when unknown."""
    y = pd.to_numeric(year_built, errors="coerce").where(lambda s: s > 0)
    dy = pd.to_numeric(deal_year, errors="coerce")
    out = pd.Series(np.nan, index=y.index, dtype="object")
    known = y.notna()
    out[known & (y < 1960)] = AGE_LABELS[0]
    for i, decade in enumerate(range(1960, 2030, 10)):
        out[known & (y >= decade) & (y < decade + 10)] = AGE_LABELS[1 + i]
    out[known & (y > dy)] = NEW_LABEL  # sold before it was finished
    out[known & (y >= 2030)] = NEW_LABEL
    return out


def new_status(year_built: pd.Series, deal_year: pd.Series) -> pd.Series:
    """'new' when built in the deal year or later, 'resale' when earlier, 'unknown' without a year."""
    y = pd.to_numeric(year_built, errors="coerce").where(lambda s: s > 0)
    dy = pd.to_numeric(deal_year, errors="coerce")
    out = pd.Series("unknown", index=y.index, dtype="object")
    out[y.notna() & (y >= dy)] = "new"
    out[y.notna() & (y < dy)] = "resale"
    return out


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Add the derived columns the tab uses and drop rows that cannot be priced sensibly.

    ``df`` is the output of deals.load (already full ownership) after deals.apartments.
    """
    if df.empty:
        return df.assign(
            rooms_b=pd.Series(dtype="object"),
            size_b=pd.Series(dtype="object"),
            age_b=pd.Series(dtype="object"),
            status=pd.Series(dtype="object"),
            deal_year=pd.Series(dtype="int64"),
        )
    d = df.copy()
    area = pd.to_numeric(d["area_sqm"], errors="coerce")
    amount = pd.to_numeric(d["amount"], errors="coerce")
    d["area_sqm"] = area
    d["amount"] = amount
    ppm = pd.to_numeric(d["ppm"], errors="coerce")
    d["ppm"] = ppm.fillna(amount / area.where(area > 0))
    d = d[
        d["area_sqm"].between(MIN_AREA, MAX_AREA)
        & (d["amount"] >= MIN_AMOUNT)
        & d["ppm"].between(MIN_PPM, MAX_PPM)
    ].copy()
    d["deal_year"] = d["date"].dt.year
    d["rooms_b"] = room_bucket(d["rooms"])
    d["size_b"] = size_band(d["area_sqm"])
    d["age_b"] = age_bucket(d["year_built"], d["deal_year"])
    d["status"] = new_status(d["year_built"], d["deal_year"])
    return d


def load_prepared(conn: sqlite3.Connection, since: date) -> pd.DataFrame:
    """Dwellings, full ownership, cleaned and binned, from ``since`` on."""
    return prepare(dealmod.apartments(dealmod.load(conn, since)))


# -- filters -----------------------------------------------------------------------------------


def select(
    df: pd.DataFrame,
    towns: list[str] | None = None,
    start: date | pd.Timestamp | None = None,
    end: date | pd.Timestamp | None = None,
    status: str = "all",
    rooms: str | None = None,
    size: str | None = None,
    age: str | None = None,
) -> pd.DataFrame:
    """Filter by town names (empty/None = all Israel), date range, new/resale and optional slice."""
    m = pd.Series(True, index=df.index)
    if towns:
        m &= df["settlement"].isin(towns)
    if start is not None:
        m &= df["date"] >= pd.Timestamp(start)
    if end is not None:
        m &= df["date"] <= pd.Timestamp(end)
    if status in ("new", "resale"):
        m &= df["status"] == status
    if rooms:
        m &= df["rooms_b"] == rooms
    if size:
        m &= df["size_b"] == size
    if age:
        m &= df["age_b"] == age
    return df[m]


# -- aggregates --------------------------------------------------------------------------------


def _agg(df: pd.DataFrame, by: list[str], min_n: int) -> pd.DataFrame:
    g = (
        df.groupby(by, observed=True)
        .agg(
            n=("amount", "size"),
            median_ppm=("ppm", "median"),
            median_amount=("amount", "median"),
            median_area=("area_sqm", "median"),
        )
        .reset_index()
    )
    g["enough"] = g["n"] >= min_n
    return g


def mask_small(g: pd.DataFrame, min_n: int) -> pd.DataFrame:
    """Blank the medians of rows with fewer than ``min_n`` deals (the count stays visible)."""
    g = g.copy()
    g["enough"] = g["n"] >= min_n
    for col in ("median_ppm", "median_amount", "median_area"):
        if col in g:
            g[col] = g[col].where(g["enough"])
    return g


def matrix(df: pd.DataFrame, min_n: int = DEFAULT_MIN_SAMPLE) -> pd.DataFrame:
    """Long table, one row per rooms x size band (all 36 cells), with medians blanked below min_n."""
    full = pd.MultiIndex.from_product([ROOM_LABELS, SIZE_LABELS], names=["rooms_b", "size_b"])
    g = _agg(df.dropna(subset=["rooms_b", "size_b"]), ["rooms_b", "size_b"], min_n)
    g = g.set_index(["rooms_b", "size_b"]).reindex(full).reset_index()
    g["n"] = g["n"].fillna(0).astype(int)
    return mask_small(g, min_n)


def matrix_wide(m: pd.DataFrame, value: str) -> pd.DataFrame:
    """Rooms (rows) by size band (columns) grid of one column of ``matrix``."""
    return m.pivot(index="rooms_b", columns="size_b", values=value).reindex(
        index=ROOM_LABELS, columns=SIZE_LABELS
    )


def by_age(df: pd.DataFrame, min_n: int = DEFAULT_MIN_SAMPLE) -> pd.DataFrame:
    """One row per building age bucket in AGE_LABELS order (unknown year left out)."""
    g = _agg(df.dropna(subset=["age_b"]), ["age_b"], min_n)
    g = g.set_index("age_b").reindex(AGE_LABELS).reset_index()
    g["n"] = g["n"].fillna(0).astype(int)
    return mask_small(g, min_n)


def by_size(df: pd.DataFrame, min_n: int = DEFAULT_MIN_SAMPLE) -> pd.DataFrame:
    g = _agg(df.dropna(subset=["size_b"]), ["size_b"], min_n)
    g = g.set_index("size_b").reindex(SIZE_LABELS).reset_index()
    g["n"] = g["n"].fillna(0).astype(int)
    return mask_small(g, min_n)


def by_quarter(df: pd.DataFrame, min_n: int = DEFAULT_MIN_SAMPLE) -> pd.DataFrame:
    return mask_small(_agg(df, ["quarter"], min_n).sort_values("quarter"), min_n)


def quarter_mix(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Share of deals per quarter by ``column`` (status, rooms_b or size_b); rows sum to 1.

    Deals with that column unknown are left out of the shares of that quarter.
    """
    d = df.dropna(subset=[column])
    if d.empty:
        return pd.DataFrame(columns=["quarter", column, "n", "share"])
    g = d.groupby(["quarter", column], observed=True).size().rename("n").reset_index()
    g["share"] = g["n"] / g.groupby("quarter")["n"].transform("sum")
    return g


def comparables(df: pd.DataFrame, limit: int = 500) -> pd.DataFrame:
    """The most recent individual deals, with the columns shown and downloaded."""
    return df.sort_values("date", ascending=False).head(limit)


def hedonic_card(path: Path = HEDONIC_FILE) -> dict | None:
    """Precomputed hedonic coefficients, or None if build_hedonic.py has not been run."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


# =================================================================================================
# Streamlit tab
# =================================================================================================

import altair as alt  # noqa: E402
import streamlit as st  # noqa: E402
import ui  # noqa: E402
from db import default_path  # noqa: E402

KEEP_FROM = date(2022, 1, 1)
PERIODS = {
    "Last 12 months": 12,
    "Last 24 months": 24,
    "Last 36 months": 36,
    "Everything on file": 0,
    "Custom years": -1,
}
STATUS_CHOICES = {"All": "all", "New (built this year or later)": "new", "Resale": "resale"}
GREY = "#8a8a8a"  # solid grey: too few deals
AGE_COLOR = "#0f6b8f"
# Canonical green (cheaper) -> red (dearer), solid fills only.
HEAT_RAMP = ["#0f7a45", "#8cc63f", "#f2c14e", "#ef8a4c", "#d63b3b"]


@st.cache_data(ttl=3600, show_spinner="Loading deals…")
def base_deals(stamp: str) -> pd.DataFrame:
    conn = sqlite3.connect(default_path())
    try:
        d = load_prepared(conn, KEEP_FROM)
    finally:
        conn.close()
    d["quarter"] = pd.to_datetime(d["quarter"])
    for c in ("rooms_b", "size_b", "age_b", "status", "settlement"):
        d[c] = d[c].astype("category")
    return d


def _stamp() -> str:
    conn = sqlite3.connect(default_path())
    try:
        row = conn.execute(
            f"SELECT MAX(date), COUNT(*) FROM {dealmod.sales_table(conn)}"
        ).fetchone()
    except sqlite3.OperationalError:
        return ""
    finally:
        conn.close()
    return f"{row[0]}|{row[1]}"


@st.cache_data(ttl=3600, show_spinner=False)
def _aggregates(stamp, towns, start, end, status, rooms, size, age, min_n):
    """Every aggregate for one filter set, cached so changing a widget back is instant."""
    base = base_deals(stamp)
    whole = select(base, list(towns), start, end, status)  # matrix: no rooms/size slice
    sl = select(whole, rooms=rooms, size=size, age=age)
    return {
        "matrix": matrix(whole, min_n),
        "age": by_age(select(whole, rooms=rooms, size=size), min_n),
        "size": by_size(select(whole, rooms=rooms, age=age), min_n),
        "quarter": by_quarter(sl, min_n),
        "mix_status": quarter_mix(select(whole, rooms=rooms, size=size, age=age), "status"),
        "mix_rooms": quarter_mix(select(whole, size=size, age=age), "rooms_b"),
        "mix_size": quarter_mix(select(whole, rooms=rooms, age=age), "size_b"),
        "n_whole": len(whole),
        "n_slice": len(sl),
    }


def _fmt_cell(v: float, value: str) -> str:
    if pd.isna(v):
        return ""
    return f"{v:,.0f}" if value == "median_ppm" else f"{v / 1000:,.0f}K"


def _heatmap(m: pd.DataFrame, value: str, title: str):
    d = m.assign(
        label=[_fmt_cell(v, value) for v in m[value]],
        count_label=[f"n={n:,}" for n in m["n"]],
    )
    sel = alt.selection_point(name="cell", fields=["rooms_b", "size_b"])
    base = alt.Chart(d).encode(
        x=alt.X("size_b:N", sort=SIZE_LABELS, title="Size (m²)", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("rooms_b:N", sort=ROOM_LABELS, title="Rooms"),
    )
    shown_vals = d.loc[d["enough"], value]
    lo = float(shown_vals.min()) if len(shown_vals) else 0.0
    hi = float(shown_vals.max()) if len(shown_vals) else 1.0
    rect = base.mark_rect(opacity=1).encode(
        color=alt.condition(
            alt.datum.enough,
            alt.Color(
                f"{value}:Q",
                title=f"{title} (green cheaper, red dearer)",
                scale=alt.Scale(domain=[lo, hi], range=HEAT_RAMP, clamp=True),
            ),
            alt.value(GREY),
        ),
        # Selection is a thick dark ring; unselected cells stay fully solid.
        stroke=alt.condition(sel, alt.value("#10242f"), alt.value("white")),
        strokeWidth=alt.condition(sel, alt.value(3), alt.value(1)),
        tooltip=[
            alt.Tooltip("rooms_b:N", title="Rooms"),
            alt.Tooltip("size_b:N", title="Size m²"),
            alt.Tooltip("median_ppm:Q", title="Median ₪/m²", format=",.0f"),
            alt.Tooltip("median_amount:Q", title="Median price ₪", format=",.0f"),
            alt.Tooltip("n:Q", title="Deals"),
        ],
    )
    # White text on the dark green/red ends, dark text on amber/orange/grey.
    mid_lo, mid_hi = lo + 0.32 * (hi - lo), lo + 0.82 * (hi - lo)
    ink = alt.condition(
        (alt.datum.enough) & (alt.datum[value] >= mid_lo) & (alt.datum[value] <= mid_hi),
        alt.value("#10242f"),
        alt.value("#fff"),
    )
    text = base.mark_text(dy=-6, fontSize=12).encode(text="label:N", color=ink)
    cnt = base.mark_text(dy=9, fontSize=10).encode(text="count_label:N", color=ink)
    if ui.is_phone():  # the numbers overlap in narrow cells; the table below has them
        return rect.add_params(sel).properties(height=260)
    return (rect + text + cnt).add_params(sel).properties(height=300)


def _bars(g: pd.DataFrame, x: str, value: str, title: str, order: list[str]):
    d = g.assign(label=[_fmt_cell(v, value) for v in g[value]])
    d["fill"] = np.where(d["enough"], AGE_COLOR, GREY)
    bar = (
        alt.Chart(d)
        .mark_bar()
        .encode(
            x=alt.X(f"{x}:N", sort=order, title=None, axis=alt.Axis(labelAngle=-30)),
            y=alt.Y(f"{value}:Q", title=title),
            color=alt.Color("fill:N", scale=None),
            tooltip=[
                alt.Tooltip(f"{x}:N", title="Group"),
                alt.Tooltip("median_ppm:Q", title="Median ₪/m²", format=",.0f"),
                alt.Tooltip("median_amount:Q", title="Median price ₪", format=",.0f"),
                alt.Tooltip("n:Q", title="Deals"),
            ],
        )
    )
    text = (
        alt.Chart(d)
        .mark_text(dy=-6, fontSize=11)
        .encode(x=alt.X(f"{x}:N", sort=order), y=alt.Y(f"{value}:Q"), text="label:N")
    )
    return (bar + text).properties(height=280)


def _table(g: pd.DataFrame, key: str, label: str) -> pd.DataFrame:
    t = g[[key, "n", "median_ppm", "median_amount", "median_area"]].copy()
    t.columns = [label, "Deals", "Median ₪/m²", "Median price ₪", "Median m²"]
    return t


def _period(newest: date, oldest: date, key: str):
    choice = st.selectbox("Period", list(PERIODS), key=f"sb_period_{key}", persist_state="session")
    months = PERIODS[choice]
    if months > 0:
        return pd.Timestamp(dealmod.since_months(newest, months)), pd.Timestamp(newest)
    if months == 0:
        return pd.Timestamp(oldest), pd.Timestamp(newest)
    lo, hi = st.slider(
        "Years", oldest.year, newest.year, (newest.year - 1, newest.year), key=f"sb_years_{key}", persist_state="session"
    )
    return pd.Timestamp(date(lo, 1, 1)), min(pd.Timestamp(date(hi, 12, 31)), pd.Timestamp(newest))


def _raw_rows() -> int:
    conn = sqlite3.connect(default_path())
    try:
        return dealmod.raw_rows(conn)
    finally:
        conn.close()


def render() -> None:
    stamp = _stamp()
    if not stamp or stamp.startswith("None"):
        st.info("The resale deals are still being loaded. Please check back later.")
        return
    base = base_deals(stamp)
    if base.empty:
        st.info("There are no priced apartment deals on file yet.")
        return
    if _raw_rows():
        st.caption(dealmod.RAW_NOTE)
    newest = base["date"].max().date()
    oldest = base["date"].min().date()
    st.markdown(
        "**Sales breakdown.** What apartments sold for, by rooms, size, building age and quarter. "
        "Full-ownership sales; medians, not adjusted for inflation."
    )

    # -- filters ---------------------------------------------------------------------------
    towns_all = sorted(base["settlement"].dropna().astype(str).unique())
    f1, f2 = st.columns([3, 2])
    towns = f1.multiselect(
        "Towns (leave empty for all Israel)",
        towns_all,
        key="sb_towns", persist_state="session",
        format_func=pr.town,
        placeholder="All Israel",
    )
    with f2:
        start, end = _period(newest, oldest, "main")
    measure_box = st.container()
    more = st.expander("More filters")
    f3, f4 = more.columns(2)
    status_label = f3.radio("New vs resale", list(STATUS_CHOICES), horizontal=True, key="sb_status", persist_state="session")
    min_n = int(f4.number_input("Minimum deals per cell", 1, 500, DEFAULT_MIN_SAMPLE, key="sb_min", persist_state="session"))
    measure = measure_box.radio("Measure", ["₪ per m²", "Price (₪)"], horizontal=True, key="sb_measure", persist_state="session")
    value = "median_ppm" if measure == "₪ per m²" else "median_amount"
    unit_title = "Median ₪/m²" if value == "median_ppm" else "Median price ₪"

    if len(towns) == 1:
        t = quality.town_trust(base, towns[0])
        if t.get("status") == "ok":
            bits = [
                f"Trust: **{t['grade']}**",
                f"{t['n_12m']:,} sales in 12m",
                f"latest {t['latest_date']}",
                f"missing build year {t['missing_year_pct']:.0f}%",
                f"missing rooms {t['missing_rooms_pct']:.0f}%",
                f"outliers {t['outlier_pct']:.0f}%",
            ]
            if t.get("partial_quarter"):
                bits.append("latest quarter partial")
            st.caption(" · ".join(bits))
    elif quality.partial_quarter(base):
        st.caption("⚠ The latest quarter is partial (the archive ends before quarter end).")

    s1, s2, s3 = more.columns(3)
    rooms_pick = s1.selectbox("Slice: rooms", ["Any", *ROOM_LABELS], key="sb_rooms", persist_state="session")
    size_pick = s2.selectbox("Slice: size (m²)", ["Any", *SIZE_LABELS], key="sb_size", persist_state="session")
    age_pick = s3.selectbox("Slice: building age", ["Any", *AGE_LABELS], key="sb_age", persist_state="session")
    rooms = None if rooms_pick == "Any" else rooms_pick
    size = None if size_pick == "Any" else size_pick
    age = None if age_pick == "Any" else age_pick

    t_matrix, t_age, t_size, t_dist, t_time = st.tabs(
        [
            "Rooms × size",
            "Building age",
            "Size curve",
            "Distribution & deals",
            "Over time & mix",
        ]
    )

    # The matrix needs no slice; a click on it sets one for the other views.
    agg0 = _aggregates(
        stamp, tuple(towns), start, end, STATUS_CHOICES[status_label], None, None, None, min_n
    )
    with t_matrix:
        st.caption(
            f"{agg0['n_whole']:,} deals in view. Green = cheaper, red = dearer "
            f"(solid colours). Grey cells have fewer than {min_n} deals. "
            "Click a cell to slice the other views to it (the thick ring is the "
            "selected cell; click empty space to clear)."
        )
        if agg0["n_whole"] == 0:
            st.info("No deals match these filters.")
        else:
            ev = st.altair_chart(
                _heatmap(agg0["matrix"], value, unit_title),
                use_container_width=True,
                on_select="rerun",
                key="sb_heatmap",
            )
            picked = (ev.selection.get("cell") if ev and ev.selection else None) or []
            if picked:
                rooms = str(picked[0]["rooms_b"])
                size = str(picked[0]["size_b"])
                st.info(f"Other views are sliced to {rooms} rooms, {size} m².")
            wide = matrix_wide(agg0["matrix"], value)
            counts = matrix_wide(agg0["matrix"], "n")
            shown = wide.apply(lambda col: col.map(lambda v: _fmt_cell(v, value)))
            shown = shown.where(wide.notna(), "·")
            cells = shown + "  (" + counts.astype(int).astype(str) + ")"
            cells.index.name = "Rooms"
            with st.expander("The same figures as a table"):
                st.dataframe(cells, use_container_width=True)
                st.caption("Each cell: median, then (deals). “·” means too few deals.")

    # Slice-dependent aggregates (a heatmap click wins over the slice selectboxes).
    agg = _aggregates(
        stamp, tuple(towns), start, end, STATUS_CHOICES[status_label], rooms, size, age, min_n
    )
    slice_bits = [
        f"{rooms} rooms" if rooms else None,
        f"{size} m²" if size else None,
        f"built {age}" if age else None,
    ]
    slice_text = ", ".join(b for b in slice_bits if b) or "all apartments in view"

    with t_age:
        st.caption(f"Median by building age. Slice: {slice_text} (age itself is not filtered).")
        g = agg["age"]
        if g["n"].sum() == 0:
            st.info("No deals with a known build year in this slice.")
        else:
            st.altair_chart(
                _bars(g, "age_b", value, unit_title, AGE_LABELS), use_container_width=True
            )
            st.dataframe(
                _table(g, "age_b", "Building age"), hide_index=True, use_container_width=True
            )
            st.caption("Deals with no build year are left out of this view.")

    with t_size:
        st.caption(f"Median by size band. Slice: {slice_text} (size band itself is not filtered).")
        g = agg["size"]
        if g["n"].sum() == 0:
            st.info("No deals in this slice.")
        else:
            st.altair_chart(
                _bars(g, "size_b", value, unit_title, SIZE_LABELS), use_container_width=True
            )
            sl = select(
                base_deals(stamp),
                list(towns),
                start,
                end,
                STATUS_CHOICES[status_label],
                rooms=rooms,
                age=age,
            )
            if len(sl) > 6000:
                sl = sl.sample(6000, random_state=0)
            scatter = (
                alt.Chart(
                    sl[["area_sqm", "ppm", "amount", "rooms_b"]].astype({"rooms_b": "object"})
                )
                .mark_circle(size=14, opacity=1)
                .encode(
                    x=alt.X("area_sqm:Q", title="Area (m²)", scale=alt.Scale(domain=[20, 250])),
                    y=alt.Y("ppm:Q", title="₪ per m²"),
                    tooltip=["area_sqm", "ppm", "amount"],
                )
            )
            trend = (
                alt.Chart(sl)
                .transform_loess("area_sqm", "ppm", bandwidth=0.4)
                .mark_line(color="#d95f0e", size=3)
                .encode(x="area_sqm:Q", y="ppm:Q")
            )
            st.altair_chart((scatter + trend).properties(height=320), use_container_width=True)
            st.caption("Dots: a random sample of up to 6,000 deals; line: smoothed median trend.")

    with t_dist:
        sl = select(
            base_deals(stamp),
            list(towns),
            start,
            end,
            STATUS_CHOICES[status_label],
            rooms=rooms,
            size=size,
            age=age,
        )
        st.caption(f"{len(sl):,} deals. Slice: {slice_text}.")
        if sl.empty:
            st.info("No deals match this slice.")
        else:
            col = "ppm" if value == "median_ppm" else "amount"
            cap = sl[col].quantile(0.99)
            hist = (
                alt.Chart(sl[sl[col] <= cap][[col]])
                .mark_bar(color=AGE_COLOR)
                .encode(
                    x=alt.X(
                        f"{col}:Q", bin=alt.Bin(maxbins=40), title=unit_title.replace("Median ", "")
                    ),
                    y=alt.Y("count()", title="Deals"),
                )
                .properties(height=240)
            )
            st.altair_chart(hist, use_container_width=True)
            q = sl[col].quantile([0.1, 0.25, 0.5, 0.75, 0.9])
            k = st.columns(5)
            for c, label, v in zip(k, ["10%", "25%", "Median", "75%", "90%"], q, strict=True):
                c.metric(label, pr.full_money(v))
            st.caption("The chart stops at the 99th percentile; the figures above use every deal.")
            comps = comparables(sl, 500)
            show = comps.assign(
                date=comps["date"].dt.strftime("%Y-%m-%d"),
                settlement=[pr.town(s) for s in comps["settlement"]],
                year_built=comps["year_built"].where(comps["year_built"] > 0),
                rooms=comps["rooms"].where(comps["rooms"] > 0),
            )[
                [
                    "date",
                    "settlement",
                    "addresses",
                    "amount",
                    "area_sqm",
                    "rooms",
                    "year_built",
                    "ppm",
                ]
            ]
            show.columns = [
                "Date",
                "Town",
                "Address",
                "Price ₪",
                "m²",
                "Rooms",
                "Year built",
                "₪/m²",
            ]
            st.dataframe(show, hide_index=True, use_container_width=True)
            st.caption("The 500 most recent deals in the slice.")
            st.download_button(
                "Download these deals (CSV)",
                dealmod.to_csv(comparables(sl, 50_000)),
                file_name="sales_breakdown_deals.csv",
                mime="text/csv",
                key="sb_csv",
            )

    with t_time:
        st.caption(f"Quarterly median. Slice: {slice_text}. The last quarter may be partial.")
        g = agg["quarter"]
        if g.empty:
            st.info("No deals in this slice.")
        else:
            line_d = g.assign(value=g[value].where(g["enough"]))
            line = (
                alt.Chart(line_d)
                .mark_line(point=True, color=AGE_COLOR)
                .encode(
                    x=alt.X("quarter:T", title=None),
                    y=alt.Y("value:Q", title=unit_title),
                    tooltip=[
                        alt.Tooltip("quarter:T"),
                        alt.Tooltip("value:Q", title=unit_title, format=",.0f"),
                        alt.Tooltip("n:Q", title="Deals"),
                    ],
                )
                .properties(height=260)
            )
            st.altair_chart(line, use_container_width=True)
            for key, col, title, order in (
                ("mix_status", "status", "New vs resale", STATUS_LABELS),
                ("mix_rooms", "rooms_b", "Room mix", ROOM_LABELS),
                ("mix_size", "size_b", "Size mix", SIZE_LABELS),
            ):
                m = agg[key]
                if m.empty:
                    continue
                st.markdown(f"**{title}** (share of deals per quarter)")
                area = (
                    alt.Chart(m.assign(**{col: m[col].astype(str)}))
                    .mark_area()
                    .encode(
                        x=alt.X("quarter:T", title=None),
                        y=alt.Y(
                            "share:Q", stack="normalize", axis=alt.Axis(format="%"), title=None
                        ),
                        color=alt.Color(f"{col}:N", sort=order, title=None),
                        order=alt.Order(f"{col}:N", sort="ascending"),
                        tooltip=["quarter:T", f"{col}:N", alt.Tooltip("share:Q", format=".0%")],
                    )
                    .properties(height=180)
                )
                st.altair_chart(area, use_container_width=True)
            qt = g.assign(
                q=g["quarter"].dt.year.astype(str) + " Q" + g["quarter"].dt.quarter.astype(str)
            )
            st.dataframe(_table(qt, "q", "Quarter"), hide_index=True, use_container_width=True)

    card = hedonic_card()
    if card:
        with st.expander("What the model says: price effects with everything else held equal"):
            for line in card.get("plain_language", []):
                st.markdown(f"- {line}")
            st.caption(card.get("note", ""))
