"""Colour scales for the map. No Streamlit here.

One canonical ramp everywhere, solid fills only (alpha 255): green -> red.
Cheap / falling / below average is green; dear / rising / above is red.
Measures where more is better (yield, units, sales, counts) pass
``reverse=True`` so high is green and low is red. No data is solid grey.
Legends always carry direction words plus numbers, never colour alone.
"""

from __future__ import annotations

import pandas as pd

# Canonical green -> red: #0f7a45 -> #8cc63f -> #f2c14e -> #ef8a4c -> #d63b3b.
CANONICAL = [
    (15, 122, 69),
    (140, 198, 63),
    (242, 193, 78),
    (239, 138, 76),
    (214, 59, 59),
]
# Level maps (price, rent): low/cheap green -> high/dear red.
SEQUENTIAL = CANONICAL
# Change and "against the average": falling/below green -> rising/above red.
DIVERGING = CANONICAL
GREY = (138, 138, 138)  # #8a8a8a, solid: no data


def _blend(stops: list[tuple[int, int, int]], t: float) -> list[int]:
    t = min(max(t, 0.0), 1.0) * (len(stops) - 1)
    i = min(int(t), len(stops) - 2)
    f = t - i
    return [round(a + (b - a) * f) for a, b in zip(stops[i], stops[i + 1], strict=True)]


def domain(values: pd.Series, diverging: bool = False, reverse: bool = False):
    """The (lo, hi, stops) one map view colours by: 5th to 95th percentile of
    every value shown, so polygons, dots and legend agree on what a colour
    means. Compute it once per view from all shown values and pass it to every
    layer; scaling each layer's subset separately makes the same colour mean
    different values on one map. ``reverse`` flips the ramp (high = green)
    for yield/units/counts. None when there is nothing to colour."""
    clean = values.dropna()
    if clean.empty:
        return None
    stops = list(reversed(CANONICAL)) if reverse else CANONICAL
    if diverging:
        bound = max(abs(clean.quantile(0.05)), abs(clean.quantile(0.95)), 1e-9)
        return -bound, bound, stops
    return clean.quantile(0.05), clean.quantile(0.95), stops


def scale(
    values: pd.Series, diverging: bool = False, domain=None, reverse: bool = False
) -> list[list[int]]:
    """RGBA per value on ``domain`` (default: this series' own domain, only
    right for a single-layer map). Solid fills: alpha is always 255.
    Missing values are solid grey."""
    dom = domain if domain is not None else domain_of(values, diverging, reverse)
    if dom is None:
        return [[*GREY, 255] for _ in values]
    lo, hi, stops = dom
    span = (hi - lo) or 1.0
    return [[*GREY, 255] if pd.isna(v) else [*_blend(stops, (v - lo) / span), 255] for v in values]


def rank_scale(values: pd.Series, reverse: bool = False) -> list[list[int]]:
    """Solid ramp by rank within the shown rows: cheapest shown is solid
    green, dearest shown solid red. For lists/chips, where a value domain
    leaves every row in the pale middle stops (near-uniform mint/pink)."""
    clean = values.dropna()
    if clean.empty:
        return [[*GREY, 255] for _ in values]
    ranks = clean.rank(method="average")
    span = max(len(clean) - 1, 1)
    stops = list(reversed(CANONICAL)) if reverse else CANONICAL
    # Rank per position; duplicates share a rank.
    pos_rank = values.rank(method="average")
    if len(clean) == 1:
        return [[*GREY, 255] if pd.isna(v) else [*_blend(stops, 0.5), 255] for v in values]
    return [
        [*GREY, 255] if pd.isna(v) else [*_blend(stops, (float(r) - 1) / span), 255]
        for v, r in zip(values, pos_rank, strict=True)
    ]


# ``domain`` is also the parameter name above; keep the function reachable.
domain_of = domain


def legend_stops(
    values: pd.Series, diverging: bool = False, n: int = 5, domain=None, reverse: bool = False
) -> list[tuple[float, str]]:
    """(value, css colour) pairs for a legend bar, on the view's ``domain``."""
    dom = domain if domain is not None else domain_of(values, diverging, reverse)
    if dom is None:
        return []
    lo, hi, stops = dom
    out = []
    for k in range(n):
        t = k / (n - 1)
        r, g, b = _blend(stops, t)
        out.append((lo + (hi - lo) * t, f"rgb({r},{g},{b})"))
    return out
