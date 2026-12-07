"""Turn street names into coordinates with OpenStreetMap's Nominatim geocoder.

Nominatim's usage policy allows one request per second, so the geocoder is
rate-limited. Only distinct streets are looked up, not every deal.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pandas as pd

USER_AGENT = "funwithdata-tel-aviv-real-estate"
MIN_DELAY_S = 1.1
Coordinates = tuple[float, float]


def make_geocoder() -> Callable[[str], Any]:
    """A rate-limited ``geocode(query)`` function. Failed lookups return None."""
    from geopy.extra.rate_limiter import RateLimiter
    from geopy.geocoders import Nominatim

    locator = Nominatim(user_agent=USER_AGENT, timeout=10)
    return RateLimiter(locator.geocode, min_delay_seconds=MIN_DELAY_S, swallow_exceptions=True)


def locate_street(street: str, city: str, geocode: Callable[[str], Any]) -> Coordinates | None:
    """Coordinates of a street in a city, or None if it cannot be found."""
    location = geocode(f"{street}, {city}, Israel")
    if location is None:
        return None
    return float(location.latitude), float(location.longitude)


def attach_coordinates(
    deals: pd.DataFrame, coordinates: dict[str, Coordinates | None]
) -> pd.DataFrame:
    """Deals with ``lat`` and ``lon`` columns. Deals on unplaced streets are dropped."""
    placed = {street: xy for street, xy in coordinates.items() if xy is not None}
    frame = deals[deals["street"].isin(placed)].copy()
    frame["lat"] = frame["street"].map(lambda s: placed[s][0])
    frame["lon"] = frame["street"].map(lambda s: placed[s][1])
    return frame.reset_index(drop=True)
