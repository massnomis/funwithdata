import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import feeds  # noqa: E402

from sky import israel  # noqa: E402


def ac(**kw):
    base = {"hex": "abcdef", "lat": 32.0, "lon": 34.9, "alt_baro": 3000, "gs": 150, "track": 90}
    return {**base, **kw}


def norm(**kw):
    return feeds.normalize(ac(**kw), {})


def test_israeli_by_each_rule():
    assert norm(r="4X-EKP")["israeli_why"] == "4X- tail number"
    assert norm(hex="738123")["israeli_why"] == "Israeli ICAO address block"
    assert norm(flight="ISR512")["israeli"]
    assert norm(flight="ERO12")["operator"] == "Sun d'Or"
    assert norm(hex="738000")["israeli"] and norm(hex="73ffff")["israeli"]
    assert not norm(hex="737fff")["israeli"] and not norm(hex="740000")["israeli"]


def test_sdr_is_city_airline_not_israeli():
    p = norm(flight="SDR28ML", hex="4a1234")
    assert not p["israeli"] and p["group"] == "foreign"


def test_el_al_group_and_foreign():
    assert norm(flight="ELY1")["group"] == "el_al"
    assert norm(flight="BAW1")["group"] == "foreign"


def test_hover_fields_present():
    p = norm(flight="ELY1", squawk="7700", seen_pos=2.5, baro_rate=-700)
    assert p["squawk_notable"] and p["seen_s"] == 2.5 and p["baro"] == -700


def test_route_cache_background_and_negative_caching():
    calls = []

    def fake(cs):
        calls.append(cs)
        return True, ({"from": "TLV", "to": "JFK"} if cs == "ELY1" else None)

    cache = feeds.RouteCache(fetch=fake)
    cache.want(["ELY1", "N123AB", "ELY2"])  # N123AB is not an airline callsign
    for _ in range(100):
        if not cache._busy and cache.get("ELY2") is None and len(calls) == 2:
            break
        import time

        time.sleep(0.05)
    assert sorted(calls) == ["ELY1", "ELY2"]
    assert cache.get("ELY1")["to"] == "JFK"
    cache.want(["ELY1", "ELY2"])  # cached, including the miss: no new calls
    assert len(calls) == 2


def test_blank_transponder_callsign_is_not_shown():
    ac = {"hex": "4a0001", "flight": "@@@@@@@@", "lat": 32.0, "lon": 34.9, "alt_baro": "ground"}
    assert norm(**ac)["flight"] is None


def test_registry_owner_names_are_unescaped(tmp_path):
    path = tmp_path / "registry.json"
    path.write_text('{"aircraft": [{"hex": "738001", "owner": "Sun D&#039;Or"}]}')
    assert israel.load_registry(path)["738001"]["owner"] == "Sun D'Or"
