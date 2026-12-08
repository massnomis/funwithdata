"""Place every Tel Aviv street in the deal data, once, into data/street_coordinates.csv.

    python scripts/geocode_streets.py

Uses OpenStreetMap's Nominatim, which allows one request per second, so this takes a
few minutes for ~300 streets. Re-running keeps the rows already found and only looks
up streets that are missing from the file. The app reads the file; it never geocodes.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import deals  # noqa: E402
from geo import GeocoderUnavailable, locate_street, make_geocoder  # noqa: E402

OUT = ROOT / "data" / "street_coordinates.csv"
CITY_FOR_SEARCH = "Tel Aviv-Yafo"


CHECKPOINT_EVERY = 10
TITLES = re.compile(r"\s*(פרופ'|ד\"ר|שפ\"ר|הרב|פרופסור|דר')\s*")


def spellings(street: str) -> list[str]:
    """Other ways the dataset's street name may be written, for a second try.

    The dataset writes some names as "family given" and keeps honorifics such as
    פרופ' in them; OpenStreetMap does not.
    """
    plain = re.sub(r"\s+", " ", TITLES.sub(" ", street)).strip()
    words = plain.split()
    options = [street, plain]
    if len(words) == 2:
        options.append(f"{words[1]} {words[0]}")
    return list(dict.fromkeys(o for o in options if o))


def _save(rows: list[dict], existing: pd.DataFrame) -> None:
    table = pd.concat([existing, pd.DataFrame(rows)], ignore_index=True)
    table = table.drop_duplicates("street", keep="last").sort_values("street")
    table.to_csv(OUT, index=False)


def main() -> None:
    existing = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame(columns=["street", "lat", "lon"])
    streets = sorted(deals.parse_deals(deals.fetch_city_deals())["street"].unique())
    todo = [s for s in streets if s not in set(existing["street"])]
    print(f"{len(streets)} streets, {len(todo)} to look up", flush=True)

    geocode = make_geocoder()
    rows: list[dict] = []
    try:
        for i, street in enumerate(todo, start=1):
            xy = locate_street(street, CITY_FOR_SEARCH, geocode)
            rows.append(
                {"street": street, "lat": xy[0] if xy else None, "lon": xy[1] if xy else None}
            )
            if i % CHECKPOINT_EVERY == 0:
                _save(rows, existing)
                print(f"  {i}/{len(todo)} (saved)", flush=True)
    except GeocoderUnavailable as exc:
        _save(rows, existing)
        print(f"stopped: {exc}. Progress is saved; run again to continue.", flush=True)
        return
    _save(rows, existing)
    _second_try(geocode)
    table = pd.read_csv(OUT)
    print(f"wrote {OUT}: {table['lat'].notna().sum()} of {len(table)} streets placed")


def _second_try(geocode) -> None:
    """Retry streets that were not found, under their other spellings."""
    table = pd.read_csv(OUT)
    rows = []
    for street in table.loc[table["lat"].isna(), "street"]:
        for spelling in spellings(street)[1:]:
            xy = locate_street(spelling, CITY_FOR_SEARCH, geocode)
            if xy:
                rows.append({"street": street, "lat": xy[0], "lon": xy[1]})
                break
    if rows:
        _save(rows, table)
    print(f"second try placed {len(rows)} more streets", flush=True)


if __name__ == "__main__":
    main()
