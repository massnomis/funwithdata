"""Which snapshot aircraft the page shows, and how many the headline numbers count.

The live radius controls the foreign snapshot aircraft drawn and listed: beyond it
they would swamp the map and the table. It must not control the headline numbers,
which are labelled worldwide / any distance. So Israeli airline flights are kept
at any distance (the same rule the JSON API uses in api.py), and the Worldwide
number counts the whole snapshot, not just the part inside the radius.
"""

from __future__ import annotations

import adsb


def select_snapshot(
    world: list[dict],
    live_hexes: set,
    lat: float,
    lon: float,
    radius_nm: int,
    max_radius_nm: int,
) -> tuple[list[dict], int]:
    """(snapshot aircraft to merge with the live feed, worldwide snapshot count).

    The count is every snapshot aircraft with a position that is not already in
    the live feed, wherever it is. The merged list is the snapshot aircraft
    inside the radius, plus Israeli airline flights at any distance; at the
    maximum radius everything is merged, as before.
    """
    positioned = [w for w in world if w.get("lat") is not None and w.get("lon") is not None]
    worldwide = sum(1 for w in positioned if w.get("hex") not in live_hexes)
    if radius_nm >= max_radius_nm:
        return positioned, worldwide
    kept = [
        w
        for w in positioned
        if adsb.distance_nm(w["lat"], w["lon"], lat, lon) <= radius_nm
        or adsb.is_israeli(str(w.get("flight") or "").strip())
    ]
    return kept, worldwide
