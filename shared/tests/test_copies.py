"""Canonical shared files and the byte-identical copies each site ships.

Sites keep copies because their Docker build context / serving root is
their own folder and cannot see shared/. This is the one registry of
those copies: edit the canonical file, re-copy to every listed path,
and this test fails loudly if any copy drifts.

Deliberately NOT registered: ios/Nadlan/Data/*.json. That is a labelled
bundled snapshot refreshed by ios/Nadlan/tools/copy-data.sh, not a
byte-identical copy; it is expected to lag apps/nadlan2/data between
refreshes (rooms.json already differs).
"""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

# canonical path -> copy paths, all relative to the repo root
COPIES = {
    "shared/freshness.py": [
        f"apps/{site}/freshness.py"
        for site in ("buses", "flight_radar", "mapping_aliyah", "nadlan_prices", "supermarkets")
    ],
    "shared/site_polish.py": [
        f"apps/{site}/site_polish.py"
        for site in (
            "buses",
            "flight_radar",
            "mapping_aliyah",
            "nadlan_prices",
            "supermarkets",
            "other_open_data",
            "weather_streamlit",
        )
    ],
    "shared/map/polygons.js": ["apps/nadlan2/assets/polygons.js"],
    "shared/map/cool-mode.js": ["apps/bus_map_prototype/public/cool-mode.js"],
    # Valuation coefficients. iOS is listed too: it is model code, not snapshot data.
    "shared/valuation.json": [
        "apps/nadlan2/data/valuation.json",
        "apps/nadlan_prices/sources/valuation.json",
        "ios/Nadlan/Data/valuation.json",
    ],
}


@pytest.mark.parametrize("canonical", sorted(COPIES))
def test_site_copies_match_shared(canonical):
    expected = (ROOT / canonical).read_bytes()
    for copy in COPIES[canonical]:
        assert (ROOT / copy).read_bytes() == expected, f"{copy} drifted from {canonical}"
