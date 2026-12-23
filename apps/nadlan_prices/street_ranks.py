"""Expensive streets: median ₪/m² for each street, and its premium to the town and to its neighbourhood.

Only apartment sales at full ownership (the loader in sales_breakdown does that), with an address.
The maths is plain pandas and has no Streamlit in it, so the tests can run it directly. ``render``
at the bottom is the Streamlit tab.
"""

from __future__ import annotations

import re
from datetime import date

import colors
import deals as dealmod
import hoods_deals
import numpy as np
import pandas as pd
import present as pr
import sales_breakdown as sb
import streamlit as st
import street_map
from pro import primary_street

WINDOWS = (12, 24, 36)
DEFAULT_WINDOW = 24
MIN_SALES_RANGE = (5, 30)
DEFAULT_MIN_SALES = 8
DEFAULT_TOWN = "תל אביב -יפו"  # the Tax Authority's spelling, with the space before the dash
TOP_N = 50
TOP_MARKED = 10

STREET_COLUMNS = [
    "settlement",
    "street",
    "sales",
    "median_ppm",
    "q25_ppm",
    "q75_ppm",
    "median_amount",
    "town_median_ppm",
    "premium_town_pct",
    "neighbourhood",
    "hood_sales",
    "hood_median_ppm",
    "premium_hood_pct",
]

# -- names -------------------------------------------------------------------------------------

_APOSTROPHES = str.maketrans({"׳": "'", "’": "'", "‘": "'", "`": "'"})
# Street-type words as they appear in the Tax Authority's addresses, mapped to one spelling.
# "שד" is the common form in the data; "שדרות" and "שדרת" are full forms of the same word.
_TYPE_WORDS = {
    "שד'": "שד",
    "שדרות": "שד",
    "שדרת": "שד",
    "רח'": "רח",
    "רחוב": "רח",
    "ככר": "כיכר",
}


def normalize_street(name: object) -> str | None:
    """A street name with its type word and spacing made consistent, or None when there is none.

    Apostrophes become one kind, runs of spaces collapse, and the type word at the front is mapped
    to its short form (``שדרות בן גוריון`` and ``שד' בן גוריון`` both become ``שד בן גוריון``).
    The house number must already be gone (``pro.primary_street`` removes it).
    """
    if name is None or (isinstance(name, float) and np.isnan(name)):
        return None
    text = re.sub(r"\s+", " ", str(name).translate(_APOSTROPHES)).strip()
    if not text:
        return None
    first, _, rest = text.partition(" ")
    bare = first.rstrip(".")
    first = _TYPE_WORDS.get(bare, bare)
    rest = rest.strip()
    return f"{first} {rest}" if rest else first


def with_street(deals: pd.DataFrame) -> pd.DataFrame:
    """A copy of ``deals`` with a ``street`` column: the first address, house number removed, normalised."""
    out = deals.copy()
    out["street"] = [normalize_street(primary_street(a)) for a in out["addresses"]]
    return out


# -- maths -------------------------------------------------------------------------------------


def clamp_min_sales(value: int | float | None) -> int:
    lo, hi = MIN_SALES_RANGE
    return min(max(int(value or DEFAULT_MIN_SALES), lo), hi)


def premium_pct(value: float, reference: float) -> float:
    """How far ``value`` is above ``reference``, in per cent. NaN when either is missing or not positive."""
    if pd.isna(value) or pd.isna(reference) or reference <= 0:
        return float("nan")
    return (float(value) / float(reference) - 1.0) * 100.0


def window_start(newest: pd.Timestamp, months: int) -> pd.Timestamp:
    return pd.Timestamp(dealmod.since_months(newest.date(), months))


def _neighbourhoods(deals: pd.DataFrame, hood_fn) -> pd.Series:
    """Neighbourhood for each sale, placed one town at a time from its parcel's settlement code."""
    out = pd.Series([None] * len(deals), index=deals.index, dtype=object)
    for town, group in deals.groupby("settlement", sort=False):
        code = group["settlement_code"].dropna().astype(str)
        if code.empty:
            continue
        values = hood_fn(group, code.mode().iloc[0], town)
        out.loc[group.index] = values.to_numpy()
    return out


def street_table(
    deals: pd.DataFrame,
    months: int = DEFAULT_WINDOW,
    newest: pd.Timestamp | date | None = None,
    hood_fn=None,
) -> pd.DataFrame:
    """One row per (town, street) with at least one priced sale in the window.

    ``deals`` is the prepared sales frame (one row per sale, with ``ppm``, ``addresses``,
    ``settlement``, ``settlement_code``, ``gush``, ``helka``). The window ends on ``newest``
    (default: the newest sale in ``deals``). Premiums use the town's median over all its priced
    sales in the window, including sales without an address, so a few addressed sales cannot move
    the baseline. The neighbourhood is the one where most of the street's sales are placed.
    ``hood_fn`` defaults to ``hoods_deals.assign``; tests pass their own.
    """
    if months not in WINDOWS:
        raise ValueError(f"window must be one of {WINDOWS} months, not {months}")
    if deals is None or deals.empty:
        return pd.DataFrame(columns=STREET_COLUMNS)
    hood_fn = hood_fn or hoods_deals.assign
    end = pd.Timestamp(newest) if newest is not None else pd.Timestamp(deals["date"].max())
    d = deals[deals["date"] >= window_start(end, months)].copy()
    d["ppm"] = pd.to_numeric(d["ppm"], errors="coerce")
    d["settlement"] = d["settlement"].astype(str)
    d = d.dropna(subset=["ppm", "settlement"])
    if d.empty:
        return pd.DataFrame(columns=STREET_COLUMNS)
    d = with_street(d)
    d["amount"] = pd.to_numeric(d["amount"], errors="coerce")
    d["neighbourhood"] = _neighbourhoods(d, hood_fn)

    town_median = d.groupby("settlement")["ppm"].median()
    hood_median = (
        d.dropna(subset=["neighbourhood"]).groupby(["settlement", "neighbourhood"])["ppm"].median()
    )

    s = d.dropna(subset=["street"])
    if s.empty:
        return pd.DataFrame(columns=STREET_COLUMNS)
    keys = ["settlement", "street"]
    g = s.groupby(keys).agg(
        sales=("ppm", "size"),
        median_ppm=("ppm", "median"),
        median_amount=("amount", "median"),
    )
    g["q25_ppm"] = s.groupby(keys)["ppm"].quantile(0.25)
    g["q75_ppm"] = s.groupby(keys)["ppm"].quantile(0.75)

    placed = (
        s.dropna(subset=["neighbourhood"])
        .groupby(keys + ["neighbourhood"])
        .size()
        .rename("hood_sales")
        .reset_index()
        .sort_values(
            ["settlement", "street", "hood_sales", "neighbourhood"],
            ascending=[True, True, False, True],
        )
        .drop_duplicates(keys)
        .set_index(keys)
    )
    g = g.join(placed)
    g = g.reset_index()
    g["town_median_ppm"] = g["settlement"].map(town_median)
    g["premium_town_pct"] = [
        premium_pct(m, r) for m, r in zip(g["median_ppm"], g["town_median_ppm"], strict=True)
    ]
    hood_key = list(zip(g["settlement"], g["neighbourhood"], strict=True))
    g["hood_median_ppm"] = [
        float(hood_median.get(k, np.nan)) if isinstance(k[1], str) else np.nan for k in hood_key
    ]
    g["premium_hood_pct"] = [
        premium_pct(m, r) for m, r in zip(g["median_ppm"], g["hood_median_ppm"], strict=True)
    ]
    return g[STREET_COLUMNS].sort_values("median_ppm", ascending=False).reset_index(drop=True)


def meets_minimum(table: pd.DataFrame, min_sales: int) -> pd.DataFrame:
    """Only the streets with at least ``min_sales`` priced sales in the window (5 to 30, see clamp_min_sales)."""
    if table.empty:
        return table
    return table[table["sales"] >= clamp_min_sales(min_sales)].reset_index(drop=True)


def town_streets(table: pd.DataFrame, town: str, min_sales: int) -> pd.DataFrame:
    """Qualifying streets in one town, highest median ₪/m² first, with a rank."""
    t = meets_minimum(table, min_sales)
    t = (
        t[t["settlement"].eq(str(town))]
        .sort_values("median_ppm", ascending=False)
        .reset_index(drop=True)
    )
    t.insert(0, "rank", range(1, len(t) + 1))
    return t


def top_streets(table: pd.DataFrame, min_sales: int, n: int = TOP_N) -> pd.DataFrame:
    """The ``n`` highest median ₪/m² streets across the whole country that meet the minimum."""
    t = meets_minimum(table, min_sales)
    t = t.sort_values("median_ppm", ascending=False).head(int(n)).reset_index(drop=True)
    t.insert(0, "rank", range(1, len(t) + 1))
    return t


def window_sales(deals: pd.DataFrame, months: int) -> pd.DataFrame:
    """The window's priced sales that carry a street: the sales ``street_table`` counts, one row each."""
    if deals is None or deals.empty:
        return pd.DataFrame(columns=["settlement", "settlement_code", "street", "gush", "helka"])
    d = deals[deals["date"] >= window_start(pd.Timestamp(deals["date"].max()), months)].copy()
    d["ppm"] = pd.to_numeric(d["ppm"], errors="coerce")
    d["settlement"] = d["settlement"].astype(str)
    d = with_street(d.dropna(subset=["ppm"])).dropna(subset=["street"])
    return d[["settlement", "settlement_code", "street", "gush", "helka"]].reset_index(drop=True)


def recent_sales(
    deals: pd.DataFrame, town: str, street: str, months: int, limit: int = 40
) -> pd.DataFrame:
    """Priced sales on one street in the window, newest first."""
    if deals is None or deals.empty:
        return pd.DataFrame()
    end = pd.Timestamp(deals["date"].max())
    d = deals[deals["date"] >= window_start(end, months)].copy()
    d["settlement"] = d["settlement"].astype(str)
    d = d[d["settlement"].eq(str(town))]
    d = with_street(d)
    d = d[d["street"].eq(street)]
    d["ppm"] = pd.to_numeric(d["ppm"], errors="coerce")
    d = d.dropna(subset=["ppm"]).sort_values("date", ascending=False).head(int(limit))
    return d[["date", "addresses", "rooms", "area_sqm", "amount", "ppm"]].reset_index(drop=True)


def empty_message(table: pd.DataFrame, min_sales: int, town: str | None = None) -> str | None:
    """Why there is nothing to show, for the page; None when there is something."""
    if table.empty:
        return "No sales with a street address in this window yet."
    if town is not None and town_streets(table, town, min_sales).empty:
        return f"No street in {town} has {min_sales} or more sales with an address in this window. Lower the minimum."
    return None


# -- page --------------------------------------------------------------------------------------


_CAPTION = (
    "Apartments at full ownership. Only sales with a street address count, which is most sales but not all. "
    "Premium: the street's median ₪/m² against its town's median, and against the neighbourhood where most of "
    "its sales fall (neighbourhoods come from parcel outlines, so some streets have none). Small samples swing: "
    "one sale can move a street with 8 sales a lot."
)


def _style_premium(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    # A premium is a price level, not a change: dear streets are red and cheap ones green, as in the
    # caption. The diverging ramp runs the other way (red = falling), so it is given the negative.
    rgba = colors.scale(-frame[column], diverging=True)
    styles = pd.DataFrame("", index=frame.index, columns=frame.columns)
    styles[column] = [f"background-color: rgba({r},{g},{b},{a / 255:.2f})" for r, g, b, a in rgba]
    return styles


@st.cache_data(ttl=3600, show_spinner=False)
def _deals(stamp: str) -> pd.DataFrame:
    return sb.base_deals(stamp)


@st.cache_data(ttl=3600, show_spinner="Working out street prices…")
def _cached_table(stamp: str, months: int) -> pd.DataFrame:
    return street_table(_deals(stamp), months)


@st.cache_data(ttl=3600, show_spinner=False)
def _cached_sales(stamp: str, months: int) -> pd.DataFrame:
    return window_sales(_deals(stamp), months)


def _town_options(table: pd.DataFrame) -> list[str]:
    return sorted(table["settlement"].dropna().unique().tolist())


def _marked(street: str, rank: int) -> str:
    return f"★ {street}" if rank <= TOP_MARKED else street


def _range_text(q25: float, q75: float) -> str:
    if pd.isna(q25) or pd.isna(q75):
        return ""
    return f"{q25:,.0f} – {q75:,.0f}"


def _street_view(frame: pd.DataFrame, nationwide: bool) -> pd.DataFrame:
    """The columns a reader sees, in order, with the top streets marked with a star."""
    out = pd.DataFrame(
        {
            "#": frame["rank"],
            "Street": [_marked(s, r) for s, r in zip(frame["street"], frame["rank"], strict=True)],
        }
    )
    if nationwide:
        out.insert(1, "Town", frame["settlement"].to_numpy())
    out["Sales"] = frame["sales"].to_numpy()
    out["Median ₪/m²"] = frame["median_ppm"].to_numpy()
    out["vs town"] = frame["premium_town_pct"].to_numpy()
    if not nationwide:
        out["vs neighbourhood"] = frame["premium_hood_pct"].to_numpy()
        out["₪/m² 25th–75th"] = [
            _range_text(a, b) for a, b in zip(frame["q25_ppm"], frame["q75_ppm"], strict=True)
        ]
        out["Median sale ₪"] = frame["median_amount"].to_numpy()
        out["Neighbourhood"] = frame["neighbourhood"].fillna("").to_numpy()
    return out


_PREMIUM_COLUMNS = ["vs town", "vs neighbourhood"]
_NUMBER_FORMATS = {
    "Median ₪/m²": "%,.0f",
    "Median sale ₪": "%,.0f",
    "vs town": "%+.1f%%",
    "vs neighbourhood": "%+.1f%%",
}


def _show(frame: pd.DataFrame, nationwide: bool) -> None:
    view = _street_view(frame, nationwide)
    styler = view.style
    for col in _PREMIUM_COLUMNS:
        if col in view:
            styler = styler.apply(_style_premium, column=col, axis=None)
    st.dataframe(
        styler,
        hide_index=True,
        width="stretch",
        column_config={
            k: st.column_config.NumberColumn(format=f)
            for k, f in _NUMBER_FORMATS.items()
            if k in view
        },
    )


@st.fragment  # a map click or a changed control redraws this tab only, not the whole app
def render() -> None:
    stamp = sb._stamp()
    c1, c2 = st.columns([1, 1])
    months = c1.radio(
        "Window",
        list(WINDOWS),
        index=WINDOWS.index(DEFAULT_WINDOW),
        horizontal=True,
        format_func=lambda m: f"Last {m} months",
        key="streets_window",
    )
    min_sales = c2.slider(
        "Minimum sales per street",
        min_value=MIN_SALES_RANGE[0],
        max_value=MIN_SALES_RANGE[1],
        value=DEFAULT_MIN_SALES,
        key="streets_min",
    )
    table = _cached_table(stamp, months)
    if table.empty:
        st.info("No sales with a street address are loaded yet.")
        return
    towns = _town_options(table)
    # The default goes in the session state, not ``index``: a map click sets the town there too, and
    # Streamlit warns when a widget has both.
    if st.session_state.get("streets_town") not in towns:
        st.session_state["streets_town"] = DEFAULT_TOWN if DEFAULT_TOWN in towns else towns[0]
    town = st.selectbox(
        "Town",
        towns,
        key="streets_town",
    )
    st.caption(_CAPTION)

    ts = town_streets(table, town, min_sales)
    top = top_streets(table, min_sales, TOP_N)
    scope = st.radio(
        "Map",
        ["town", "nation"],
        horizontal=True,
        format_func=lambda s: "This town" if s == "town" else f"Top {TOP_N} nationwide",
        key="streets_map_scope",
    )
    mapped = ts if scope == "town" else top
    if not mapped.empty:
        key = f"streets_map_{town}" if scope == "town" else "streets_map_nation"
        street_map.render(mapped, _cached_sales(stamp, months), key)

    if ts.empty:
        st.info(empty_message(table, min_sales, town))
    else:
        m1, m2, m3 = st.columns(3)
        m1.metric("Town median ₪/m²", pr.full_money(ts["town_median_ppm"].iloc[0]))
        m2.metric("Streets shown", f"{len(ts):,}")
        m3.metric("Top street", pr.full_money(ts["median_ppm"].iloc[0]))
        _show(ts, nationwide=False)

        choice = st.selectbox(
            "Show recent sales on a street",
            ["(none)", *ts["street"].tolist()],
            key="streets_pick",
        )
        if choice != "(none)":
            sales_df = recent_sales(_deals(stamp), town, choice, months)
            if sales_df.empty:
                st.caption("No priced sales on this street in the window.")
            else:
                st.dataframe(
                    sales_df.rename(
                        columns={
                            "date": "Date",
                            "addresses": "Address",
                            "rooms": "Rooms",
                            "area_sqm": "m²",
                            "amount": "Price ₪",
                            "ppm": "₪/m²",
                        }
                    ),
                    hide_index=True,
                    width="stretch",
                    column_config={
                        "Date": st.column_config.DateColumn(format="D MMM YYYY"),
                        "Price ₪": st.column_config.NumberColumn(format="%,.0f"),
                        "₪/m²": st.column_config.NumberColumn(format="%,.0f"),
                    },
                )

    st.subheader(f"Top {TOP_N} streets nationwide by median ₪/m²")
    if top.empty:
        st.info(empty_message(table, min_sales))
        return
    _show(top, nationwide=True)
