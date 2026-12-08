"""Place every Tel Aviv street in the deal data, once, into data/street_coordinates.csv.

    python scripts/geocode_streets.py

Uses OpenStreetMap's Nominatim, which allows one request per second, so this takes a
few minutes for ~300 streets. Re-running keeps the rows already found and only looks
up streets that are missing from the file. The app reads the file; it never geocodes.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import deals  # noqa: E402
from geo import locate_street, make_geocoder  # noqa: E402

OUT = ROOT / "data" / "street_coordinates.csv"
CITY_FOR_SEARCH = "Tel Aviv-Yafo"


def main() -> None:
    existing = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame(columns=["street", "lat", "lon"])
    streets = sorted(deals.parse_deals(deals.fetch_city_deals())["street"].unique())
    todo = [s for s in streets if s not in set(existing["street"])]
    print(f"{len(streets)} streets, {len(todo)} to look up", flush=True)

    geocode = make_geocoder()
    rows = []
    for i, street in enumerate(todo, start=1):
        xy = locate_street(street, CITY_FOR_SEARCH, geocode)
        rows.append({"street": street, "lat": xy[0] if xy else None, "lon": xy[1] if xy else None})
        if i % 25 == 0 or i == len(todo):
            print(f"  {i}/{len(todo)}", flush=True)

    table = pd.concat([existing, pd.DataFrame(rows)], ignore_index=True)
    table = table.drop_duplicates("street", keep="last").sort_values("street")
    table.to_csv(OUT, index=False)
    placed = table["lat"].notna().sum()
    print(f"wrote {OUT}: {placed} of {len(table)} streets placed")


if __name__ == "__main__":
    main()
