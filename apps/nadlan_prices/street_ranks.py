"""Hot streets: median ₪/m² for each street, and its premium to the town and to its neighbourhood.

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
import ui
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
# Two groups of sales with one street name in one town are different streets when this many metres of
# nothing lie between them. A long road has sales along it, so it stays whole; on the real deals most
# cuts at 1000 m were still one road (Eilat's שד ששת הימים, Ashdod's ביאליק).
SAME_STREET_GAP_M = 2000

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

SALE_COLUMNS = [
    "date",
    "settlement",
    "settlement_code",
    "street",
    "neighbourhood",
    "gush",
    "helka",
    "addresses",
    "rooms",
    "area_sqm",
    "amount",
    "ppm",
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


def _places(deals: pd.DataFrame, hood_fn, spots_fn) -> pd.DataFrame:
    """``neighbourhood``, ``lon`` and ``lat`` for each sale, from its parcel, one town at a time."""
    out = pd.DataFrame({"neighbourhood": None, "lon": np.nan, "lat": np.nan}, index=deals.index)
    out["neighbourhood"] = out["neighbourhood"].astype(object)
    for town, group in deals.groupby("settlement", sort=False):
        code = group["settlement_code"].dropna().astype(str)
        if code.empty:
            continue
        code = code.mode().iloc[0]
        out.loc[group.index, "neighbourhood"] = hood_fn(group, code, town).to_numpy()
        spots = spots_fn(code)
        if spots:
            keys = zip(
                group["gush"].map(hoods_deals._number),
                group["helka"].map(hoods_deals._number),
                strict=True,
            )
            nowhere = (np.nan, np.nan)
            out.loc[group.index, ["lon", "lat"]] = [spots.get(k, nowhere) for k in keys]
    return out


def groups_apart(lon: np.ndarray, lat: np.ndarray, gap_m: float = SAME_STREET_GAP_M) -> np.ndarray:
    """A group number per point: points chained by steps of at most ``gap_m`` share one."""
    y = np.asarray(lat, dtype=float) * 111_320.0
    x = np.asarray(lon, dtype=float) * 111_320.0 * np.cos(np.radians(np.mean(lat)))
    group = np.full(len(x), -1)
    for start in range(len(x)):
        if group[start] >= 0:
            continue
        number = group.max() + 1
        group[start], todo = number, [start]
        while todo:
            i = todo.pop()
            near = (group < 0) & (np.hypot(x - x[i], y - y[i]) <= gap_m)
            group[near] = number
            todo.extend(np.flatnonzero(near))
    return group


def split_same_name(sales: pd.DataFrame, gap_m: float = SAME_STREET_GAP_M) -> pd.Series:
    """The ``street`` of each sale, with streets that only share a name told apart.

    The group with the most sales keeps the name, along with any sale that has no position. Every
    other group adds its neighbourhood: ``אדם (הר חומה)``, or a number when that is missing or taken.
    """
    out = sales["street"].copy()
    placed = sales.dropna(subset=["street", "lon", "lat"])
    # Nearly every street is far shorter than the gap: rule those out together, by their extent.
    by = placed.groupby(["settlement", "street"], sort=False)
    lat, lon = by["lat"], by["lon"]
    tall = (lat.transform("max") - lat.transform("min")) * 111_320.0
    wide = (
        (lon.transform("max") - lon.transform("min"))
        * 111_320.0
        * np.cos(np.radians(placed["lat"]))
    )
    spread_out = placed[np.hypot(tall, wide) > gap_m * 0.99]
    for (_, street), g in spread_out.groupby(["settlement", "street"], sort=False):
        points = g[["lon", "lat"]].drop_duplicates()
        if len(points) < 2:
            continue
        number = groups_apart(points["lon"].to_numpy(), points["lat"].to_numpy(), gap_m)
        if number.max() == 0:
            continue
        of_point = dict(zip(points.itertuples(index=False, name=None), number, strict=True))
        group = pd.Series(
            [of_point[xy] for xy in zip(g["lon"], g["lat"], strict=True)], index=g.index
        )
        used = set()
        # Most sales first; np.unique sorts by group number, so a tie always falls the same way.
        numbers, sizes = np.unique(group, return_counts=True)
        for k, n in enumerate(numbers[np.argsort(-sizes, kind="stable")]):
            if k == 0:
                continue
            rows = group.index[group.eq(n)]
            hood = g.loc[rows, "neighbourhood"].dropna().mode()
            label = f"{street} ({hood.iloc[0]})" if len(hood) else f"{street} ({k + 1})"
            if label in used:
                label = f"{label[:-1]}, {k + 1})"
            used.add(label)
            out.loc[rows] = label
    return out


def window_sales(
    deals: pd.DataFrame,
    months: int = DEFAULT_WINDOW,
    newest: pd.Timestamp | date | None = None,
    hood_fn=None,
    spots_fn=None,
) -> pd.DataFrame:
    """Every priced sale in the window with its street and neighbourhood, one row each.

    The table, the map and the list of recent sales all start here, so they agree on which sales
    belong to a street. ``street`` is None for a sale without an address.
    """
    if deals is None or deals.empty:
        return pd.DataFrame(columns=SALE_COLUMNS)
    end = pd.Timestamp(newest) if newest is not None else pd.Timestamp(deals["date"].max())
    d = deals[deals["date"] >= window_start(end, months)].copy()
    d["ppm"] = pd.to_numeric(d["ppm"], errors="coerce")
    d["amount"] = pd.to_numeric(d["amount"], errors="coerce")
    d = d.dropna(subset=["ppm", "settlement"]).reset_index(drop=True)
    if d.empty:
        return pd.DataFrame(columns=SALE_COLUMNS)
    d["settlement"] = d["settlement"].astype(str)
    d = with_street(d)
    d = d.join(_places(d, hood_fn or hoods_deals.assign, spots_fn or hoods_deals.parcel_centroids))
    d["street"] = split_same_name(d)
    return d.reindex(columns=SALE_COLUMNS)


def street_table(
    deals: pd.DataFrame,
    months: int = DEFAULT_WINDOW,
    newest: pd.Timestamp | date | None = None,
    hood_fn=None,
    spots_fn=None,
) -> pd.DataFrame:
    """One row per (town, street) with at least one priced sale in the window.

    ``deals`` is the prepared sales frame (one row per sale, with ``ppm``, ``addresses``,
    ``settlement``, ``settlement_code``, ``gush``, ``helka``). The window ends on ``newest``
    (default: the newest sale in ``deals``). Premiums use the town's median over all its priced
    sales in the window, including sales without an address, so a few addressed sales cannot move
    the baseline. The neighbourhood is the one where most of the street's sales are placed.
    Streets that only share a name are separate rows (``split_same_name``). ``hood_fn`` and
    ``spots_fn`` default to ``hoods_deals.assign`` and ``parcel_centroids``; tests pass their own.
    """
    if months not in WINDOWS:
        raise ValueError(f"window must be one of {WINDOWS} months, not {months}")
    return summarise(window_sales(deals, months, newest, hood_fn, spots_fn))


def summarise(d: pd.DataFrame) -> pd.DataFrame:
    """The street table from ``window_sales``."""
    if d.empty:
        return pd.DataFrame(columns=STREET_COLUMNS)

    town_median = d.groupby("settlement")["ppm"].median()
    hood_groups = d.dropna(subset=["neighbourhood"]).groupby(["settlement", "neighbourhood"])
    hood_median = hood_groups["ppm"].median()
    # True neighbourhood total: every sale in the hood in the window, the same
    # population hood_median rests on. Repeated on each street row whose main
    # neighbourhood it is -- never summed over streets.
    hood_total = hood_groups.size()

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
        .rename("street_hood_sales")
        .reset_index()
        .sort_values(
            ["settlement", "street", "street_hood_sales", "neighbourhood"],
            ascending=[True, True, False, True],
        )
        .drop_duplicates(keys)
        .set_index(keys)
    )
    g = g.join(placed.drop(columns="street_hood_sales"))
    g = g.reset_index()
    g["town_median_ppm"] = g["settlement"].map(town_median)
    g["premium_town_pct"] = [
        premium_pct(m, r) for m, r in zip(g["median_ppm"], g["town_median_ppm"], strict=True)
    ]
    hood_key = list(zip(g["settlement"], g["neighbourhood"], strict=True))
    g["hood_median_ppm"] = [
        float(hood_median.get(k, np.nan)) if isinstance(k[1], str) else np.nan for k in hood_key
    ]
    g["hood_sales"] = [
        float(hood_total.get(k, np.nan)) if isinstance(k[1], str) else np.nan for k in hood_key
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


def sales_on(sales: pd.DataFrame, town: str, street: str, limit: int = 40) -> pd.DataFrame:
    """One street's sales from ``window_sales``, newest first."""
    d = sales[sales["settlement"].eq(str(town)) & sales["street"].eq(street)]
    d = d.sort_values("date", ascending=False).head(int(limit))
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
    "one sale can move a street with 8 sales a lot. Where one name belongs to streets far apart, the smaller "
    "ones carry their neighbourhood in brackets."
)


def _ink_on(r: int, g: int, b: int) -> str:
    """Readable text colour on a solid ramp colour."""
    return "#10242f" if (0.299 * r + 0.587 * g + 0.114 * b) > 150 else "#ffffff"


def _style_premium(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    # Solid canonical fill: green cheaper than town, red dearer. No tint wash.
    rgba = colors.rank_scale(frame[column])
    styles = pd.DataFrame("", index=frame.index, columns=frame.columns)
    styles[column] = [
        f"background-color: rgb({r},{g},{b}); color: {_ink_on(r, g, b)}; font-weight: 600"
        for r, g, b, _a in rgba
    ]
    return styles


def sexy_neighbourhoods(table: pd.DataFrame, town: str, min_sales: int = 5) -> pd.DataFrame:
    """Ranked neighbourhoods of one town, hottest (dearest median \u20aa/m\u00b2) first.

    From the street table's existing hood figures (``neighbourhood``,
    ``hood_median_ppm``, ``hood_sales``): one row per neighbourhood.
    ``hood_sales`` is the neighbourhood's true total sales in the window,
    repeated on every street row whose main neighbourhood it is, so it is
    taken once (max), never summed over streets. The ``min_sales`` gate is
    on that true total. Columns: neighbourhood, hood_median_ppm, hood_sales.
    """
    cols = ["neighbourhood", "hood_median_ppm", "hood_sales"]
    if table.empty or not set(cols + ["settlement"]).issubset(table.columns):
        return pd.DataFrame(columns=cols)
    rows = table[table["settlement"].eq(str(town))].dropna(
        subset=["neighbourhood", "hood_median_ppm"]
    )
    if rows.empty:
        return pd.DataFrame(columns=cols)
    out = (
        rows.groupby("neighbourhood", as_index=False)
        .agg(hood_median_ppm=("hood_median_ppm", "first"), hood_sales=("hood_sales", "max"))
        .query("hood_sales >= @min_sales")
        .sort_values("hood_median_ppm", ascending=False)
        .reset_index(drop=True)
    )
    return out[cols]


def _sexy_hoods_html(hoods: pd.DataFrame, town: str) -> str:
    """Sexy Neighbourhoods list: rank, name, solid heat chip (colour + value)."""
    if hoods.empty:
        return ""
    rgba = colors.rank_scale(hoods["hood_median_ppm"])
    items = []
    for i, ((_, r), (red, green, blue, _a)) in enumerate(
        zip(hoods.iterrows(), rgba, strict=True), start=1
    ):
        name = pr.neighbourhood_name(str(r["neighbourhood"]), town)
        items.append(
            "<li style='display:flex;justify-content:space-between;gap:.8rem;"
            "padding:.42rem 0;border-bottom:1px solid #d9e0e2;margin:0'>"
            f"<span><b>#{i}</b> {ui.esc_bidi(name)}</span>"
            f"<span style='background:rgb({red},{green},{blue});color:{_ink_on(red, green, blue)};"
            "border-radius:999px;padding:.1rem .65rem;font-weight:700;white-space:nowrap'>"
            f"{pr.full_money(r['hood_median_ppm'])} per m\u00b2 \u00b7 {int(r['hood_sales']):,} sales</span></li>"
        )
    return (
        "<h3>Sexy Neighbourhoods</h3>"
        "<p style='margin:.2rem 0 .4rem'>Ranked neighbourhoods in this town, dearest first. "
        "Chip colour runs green (cheaper) to red (dearer/hotter); the number is the "
        "neighbourhood median.</p>"
        f"<ul style='list-style:none;margin:0;padding:0'>{''.join(items)}</ul>"
    )


@st.cache_data(ttl=3600, show_spinner=False)
def _deals(stamp: str) -> pd.DataFrame:
    return sb.base_deals(stamp)


@st.cache_data(ttl=3600, show_spinner="Working out street prices…")
def _cached_table(stamp: str, months: int) -> pd.DataFrame:
    return summarise(_cached_sales(stamp, months))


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
        out.insert(1, "Town", [pr.town(t) for t in frame["settlement"]])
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
    if "Median ₪/m²" in view:
        styler = styler.apply(
            lambda col: [
                f"background-color: rgb({r},{g},{b}); color: {_ink_on(r, g, b)}; font-weight: 600"
                for r, g, b, _a in colors.rank_scale(view["Median ₪/m²"])
            ],
            subset=["Median ₪/m²"],
        )
    st.caption(
        f"Showing {len(view):,} streets (phone list: first {min(25, len(view)):,}). "
        "Colour runs solid green (cheaper) to solid red (dearer) across the streets shown."
    )
    name = "nation" if nationwide else "town"
    ui.phone_rows(
        f"streets_{name}",
        [
            (
                str(r["Street"]),
                f"₪{r['Median ₪/m²']:,.0f} per m²",
                str(r["Town"]) if nationwide else f"{r['Sales']:,.0f} sales",
                f"{r['vs town']:+.0f}% vs town" if pd.notna(r["vs town"]) else "",
            )
            for _, r in view.head(25).iterrows()
        ],
        fills=colors.rank_scale(view.head(25)["Median ₪/m²"]),
    )
    st.container(key=f"desk_streets_{name}").dataframe(
        styler,
        hide_index=True,
        width="stretch",
        column_config={
            k: st.column_config.NumberColumn(format=f)
            for k, f in _NUMBER_FORMATS.items()
            if k in view
        },
    )


def _zoom_options(frame: pd.DataFrame) -> list[tuple[str, str] | None]:
    """Zoom-picker choices for the streets on the map: (town, street) pairs,
    None first for no zoom. In nation scope these are the top-50 streets, so
    the picker always zooms to a street the map actually shows."""
    return [None, *zip(frame["settlement"].astype(str), frame["street"].astype(str), strict=True)]


def _zoom_label(option: tuple[str, str] | None, nationwide: bool) -> str:
    if option is None:
        return "(none)"
    town, street = option
    return f"{street} \u00b7 {pr.town(town)}" if nationwide else street


@st.fragment  # a map click or a changed control redraws this tab only, not the whole app
def render() -> None:
    st.subheader("Hot streets \u2014 dearest per m\u00b2")
    st.caption(
        "The dearest streets and neighbourhoods, green (cheaper) to red "
        "(dearer/hotter), solid colours. Pick a street and the map zooms to it."
    )
    stamp = sb._stamp()
    c1, c2 = st.columns([1, 1])
    months = c1.radio(
        "Window",
        list(WINDOWS),
        index=WINDOWS.index(DEFAULT_WINDOW),
        horizontal=True,
        format_func=lambda m: f"Last {m} months",
        key="streets_window", persist_state="session",
    )
    min_sales = c2.slider(
        "Minimum sales per street",
        min_value=MIN_SALES_RANGE[0],
        max_value=MIN_SALES_RANGE[1],
        value=DEFAULT_MIN_SALES,
        key="streets_min", persist_state="session",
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
        format_func=pr.town,
        key="streets_town", persist_state="session",
    )
    st.caption(_CAPTION)

    ts = town_streets(table, town, min_sales)
    top = top_streets(table, min_sales, TOP_N)

    hoods = sexy_neighbourhoods(table, town)
    if not hoods.empty:
        st.markdown(_sexy_hoods_html(hoods, town), unsafe_allow_html=True)
        st.caption(
            "Neighbourhoods with at least 5 sales in the window; the median and "
            "the sales count are over all the neighbourhood's sales in the window."
        )

    scope = st.radio(
        "Map",
        ["town", "nation"],
        horizontal=True,
        format_func=lambda s: "This town" if s == "town" else f"Top {TOP_N} nationwide",
        key="streets_map_scope",
    )
    mapped = ts if scope == "town" else top

    # The zoom picker offers exactly the streets on the chosen map: this
    # town's streets in town scope, the top 50 (with their towns) in nation
    # scope, so a pick always zooms to a street that is drawn. Recent sales
    # below follow the pick too, in whichever town it sits.
    pick = None
    if not mapped.empty:
        options = _zoom_options(mapped)
        pick_key = "streets_pick" if scope == "town" else "streets_pick_nation"
        if st.session_state.get(pick_key) not in options:
            st.session_state[pick_key] = None
        pick = st.selectbox(
            "Zoom to a street (and show its recent sales)"
            + (f" \u2014 top {TOP_N} nationwide" if scope == "nation" else ""),
            options,
            format_func=lambda o: _zoom_label(o, scope == "nation"),
            key=pick_key, persist_state="session",
        )
    focus = pick
    if not mapped.empty:
        key = f"streets_map_{town}" if scope == "town" else "streets_map_nation"
        street_map.render(mapped, _cached_sales(stamp, months), key, focus=focus)

    if ts.empty:
        st.info(empty_message(table, min_sales, town))
    else:
        m1, m2, m3 = st.columns(3)
        m1.metric("Town median \u20aa/m\u00b2", pr.full_money(ts["town_median_ppm"].iloc[0]))
        m2.metric("Streets shown", f"{len(ts):,}")
        m3.metric("Top street", pr.full_money(ts["median_ppm"].iloc[0]))
        _show(ts, nationwide=False)

    if pick is not None:
        sales_df = sales_on(_cached_sales(stamp, months), pick[0], pick[1])
        if sales_df.empty:
            st.caption("No priced sales on this street in the window.")
        else:
            st.dataframe(
                sales_df.rename(
                    columns={
                        "date": "Date",
                        "addresses": "Address",
                        "rooms": "Rooms",
                        "area_sqm": "m\u00b2",
                        "amount": "Price \u20aa",
                        "ppm": "\u20aa/m\u00b2",
                    }
                ),
                hide_index=True,
                width="stretch",
                column_config={
                    "Date": st.column_config.DateColumn(format="D MMM YYYY"),
                    "Price \u20aa": st.column_config.NumberColumn(format="%,.0f"),
                    "\u20aa/m\u00b2": st.column_config.NumberColumn(format="%,.0f"),
                },
            )

    st.subheader(f"Top {TOP_N} streets nationwide by median \u20aa/m\u00b2")
    if top.empty:
        st.info(empty_message(table, min_sales))
        return
    _show(top, nationwide=True)
