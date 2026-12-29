"""One canonical freshness.py and site_polish.py (shared/). Every site keeps a byte-identical copy
because its Docker build context is its own folder and cannot see shared/. This guards the drift."""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SITES = ("buses", "flight_radar", "mapping_aliyah", "nadlan_prices", "supermarkets")


@pytest.mark.parametrize("name", ["freshness.py", "site_polish.py"])
def test_site_copies_match_shared(name):
    canonical = (ROOT / "shared" / name).read_bytes()
    sites = SITES + (("other_open_data",) if name == "site_polish.py" else ())
    for site in sites:
        copy = ROOT / "apps" / site / name
        assert copy.read_bytes() == canonical, f"{site}/{name} drifted from shared/{name}"
