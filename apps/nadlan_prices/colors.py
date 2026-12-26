"""Colour scales for the map. No Streamlit here."""

from __future__ import annotations

import pandas as pd

# Level maps (price, rent, yield): one ramp, pale sand (low) to deep navy (high). It stays in
# order for colour-blind readers and does not call cheap "good".
SEQUENTIAL = [
    (244, 213, 121),
    (140, 193, 137),
    (47, 156, 161),
    (31, 100, 154),
    (28, 39, 99),
]
# Change and "against the average" scales: blue = falling / below, rust = rising / above.
DIVERGING = [
    (31, 95, 168),
    (134, 178, 214),
    (222, 219, 208),
    (228, 152, 98),
    (168, 62, 24),
]
GREY = (196, 201, 204)


def _blend(stops: list[tuple[int, int, int]], t: float) -> list[int]:
    t = min(max(t, 0.0), 1.0) * (len(stops) - 1)
    i = min(int(t), len(stops) - 2)
    f = t - i
    return [round(a + (b - a) * f) for a, b in zip(stops[i], stops[i + 1], strict=True)]


def domain(values: pd.Series, diverging: bool = False):
    """The (lo, hi, stops) one map view colours by: 5th to 95th percentile of
    every value shown, so polygons, dots and legend agree on what a colour
    means. Compute it once per view from all shown values and pass it to every
    layer; scaling each layer's subset separately makes the same colour mean
    different values on one map. None when there is nothing to colour."""
    clean = values.dropna()
    if clean.empty:
        return None
    if diverging:
        bound = max(abs(clean.quantile(0.05)), abs(clean.quantile(0.95)), 1e-9)
        return -bound, bound, DIVERGING
    return clean.quantile(0.05), clean.quantile(0.95), SEQUENTIAL


def scale(values: pd.Series, diverging: bool = False, domain=None) -> list[list[int]]:
    """RGBA per value on ``domain`` (default: this series' own domain, only
    right for a single-layer map). Missing values are grey."""
    dom = domain if domain is not None else domain_of(values, diverging)
    if dom is None:
        return [[*GREY, 120] for _ in values]
    lo, hi, stops = dom
    span = (hi - lo) or 1.0
    return [[*GREY, 120] if pd.isna(v) else [*_blend(stops, (v - lo) / span), 215] for v in values]


# ``domain`` is also the parameter name above; keep the function reachable.
domain_of = domain


def legend_stops(values: pd.Series, diverging: bool = False, n: int = 5, domain=None) -> list[tuple[float, str]]:
    """(value, css colour) pairs for a legend bar, on the view's ``domain``."""
    dom = domain if domain is not None else domain_of(values, diverging)
    if dom is None:
        return []
    lo, hi, stops = dom
    out = []
    for k in range(n):
        t = k / (n - 1)
        r, g, b = _blend(stops, t)
        out.append((lo + (hi - lo) * t, f"rgb({r},{g},{b})"))
    return out
