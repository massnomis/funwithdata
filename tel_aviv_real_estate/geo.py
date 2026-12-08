"""Turn street names into coordinates with OpenStreetMap's Nominatim geocoder.

Nominatim's usage policy allows one request per second, so the geocoder is
rate-limited. Only distinct streets are looked up, not every deal.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import pandas as pd
import requests

USER_AGENT = "funwithdata-tel-aviv-real-estate"
MIN_DELAY_S = 1.1
Coordinates = tuple[float, float]


NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
ATTEMPTS = 6


class GeocoderUnavailable(RuntimeError):
    """Nominatim kept refusing or failing. Not the same as "street not found"."""


@dataclass(frozen=True)
class Place:
    latitude: float
    longitude: float


def make_geocoder(session: requests.Session | None = None) -> Callable[[str], Place | None]:
    """A rate-limited ``geocode(query)``: a Place, None if nothing matches.

    Busy or failing answers are retried with a growing pause. If the service stays
    unavailable, GeocoderUnavailable is raised, so a streets file is never filled
    with "not found" by mistake.
    """
    http = session or requests.Session()
    last_call = [0.0]

    def geocode(query: str) -> Place | None:
        for attempt in range(1, ATTEMPTS + 1):
            wait = MIN_DELAY_S - (time.monotonic() - last_call[0])
            if wait > 0:
                time.sleep(wait)
            last_call[0] = time.monotonic()
            try:
                response = http.get(
                    NOMINATIM_URL,
                    params={"q": query, "format": "json", "limit": 1, "countrycodes": "il"},
                    headers={"User-Agent": USER_AGENT},
                    timeout=20,
                )
            except requests.RequestException:
                response = None
            if response is not None and response.status_code == 200:
                hits = response.json()
                if not hits:
                    return None
                return Place(float(hits[0]["lat"]), float(hits[0]["lon"]))
            time.sleep(10 * attempt)
        raise GeocoderUnavailable(f"Nominatim did not answer for {query!r}")

    return geocode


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
