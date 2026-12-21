"""Colour scales for the map. No Streamlit here."""

from __future__ import annotations

import pandas as pd

# Level maps (price, rent, yield): green (low) -> yellow -> red (high).
# Change maps run the other way (DIVERGING): red = prices falling, green = prices rising.
# Green starts dark enough to stay visible on the dark basemap.
GREEN_TO_RED = [
    (32, 150, 86),
    (104, 190, 78),
    (236, 208, 76),
    (238, 138, 54),
    (200, 45, 42),
]
SEQUENTIAL = GREEN_TO_RED
# Change and "against the average" scales: red = falling / cold, green = rising / hot.
DIVERGING = GREEN_TO_RED[::-1]
GREY = (90, 90, 90)


def _blend(stops: list[tuple[int, int, int]], t: float) -> list[int]:
    t = min(max(t, 0.0), 1.0) * (len(stops) - 1)
    i = min(int(t), len(stops) - 2)
    f = t - i
    return [round(a + (b - a) * f) for a, b in zip(stops[i], stops[i + 1], strict=True)]


def scale(values: pd.Series, diverging: bool = False) -> list[list[int]]:
    """RGBA per value. The ramp spans the 5th to 95th percentile so a few extremes
    do not wash out the rest; missing values are grey."""
    clean = values.dropna()
    if clean.empty:
        return [[*GREY, 120] for _ in values]
    if diverging:
        bound = max(abs(clean.quantile(0.05)), abs(clean.quantile(0.95)), 1e-9)
        lo, hi, stops = -bound, bound, DIVERGING
    else:
        lo, hi, stops = clean.quantile(0.05), clean.quantile(0.95), SEQUENTIAL
    span = (hi - lo) or 1.0
    return [[*GREY, 120] if pd.isna(v) else [*_blend(stops, (v - lo) / span), 215] for v in values]


def legend_stops(values: pd.Series, diverging: bool = False, n: int = 5) -> list[tuple[float, str]]:
    """(value, css colour) pairs for a legend bar, using the same limits as ``scale``."""
    clean = values.dropna()
    if clean.empty:
        return []
    if diverging:
        bound = max(abs(clean.quantile(0.05)), abs(clean.quantile(0.95)), 1e-9)
        lo, hi, stops = -bound, bound, DIVERGING
    else:
        lo, hi, stops = clean.quantile(0.05), clean.quantile(0.95), SEQUENTIAL
    out = []
    for k in range(n):
        t = k / (n - 1)
        r, g, b = _blend(stops, t)
        out.append((lo + (hi - lo) * t, f"rgb({r},{g},{b})"))
    return out
