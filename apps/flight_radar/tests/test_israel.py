import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import israel  # noqa: E402


def test_israeli_reason_rules():
    assert israel.israeli_reason("abc123", "4X-ABC", "", False) == "4X- tail number"
    assert israel.israeli_reason("738abc", "", "", False) == "Israeli ICAO address block"
    assert israel.israeli_reason("abc123", "", "ELY", False) == "El Al flight code"
    assert israel.israeli_reason("abc123", "", "AYT", False) == "Ayit Aviation flight code"
    assert israel.israeli_reason("abc123", "", "ICL", False) == "Challenge Airlines flight code"
    assert (
        israel.israeli_reason("abc123", "", "GTI", False) is None
    )  # Atlas Air is cargo, not Israeli
    assert israel.israeli_reason("abc123", "", "", True) == "Israeli registry"


def test_altitude_band_and_phase():
    assert israel.altitude_band(0, True) == "Ground"
    assert israel.altitude_band(4000) == "Under 5k ft"
    assert israel.altitude_band(12000) == "5–15k ft"
    assert israel.altitude_band(30000) == "25–35k ft"
    assert israel.altitude_band(41000) == "35k ft+"
    assert israel.phase(20, 8000, -500, False) == "Inbound TLV"
    assert israel.phase(20, 8000, 500, False) == "Leaving TLV"
    assert israel.phase(100, 8000, -500, False) == "Enroute"
    assert israel.phase(5, 0, 0, True) == "On ground"
    assert israel.eta_minutes(20, 240) == 5
    assert israel.eta_minutes(20, 0) is None


def test_where_text():
    assert israel.where_text(0.2, 0) == "at Ben Gurion airport"
    assert israel.where_text(42, 315) == "42 nm (78 km) north-west of Ben Gurion"


def test_classify_owner():
    assert israel.classify_owner("El Al Israel Airlines") == "airline"
    assert israel.classify_owner("Ayit Aviation") == "airline"
    assert israel.classify_owner("Challenge Airlines") == "airline"
    assert israel.classify_owner("Atlas Air") == "cargo"
    assert israel.classify_owner("Private") == "private"
    assert israel.classify_owner("Ministry of Defence") == "government"
    assert israel.classify_owner("IAI Elta Electronics") == "company"
    assert israel.classify_owner("") == "unknown"


def test_fleets_groups_aliases_and_sorts():
    registry = {
        "a1": {"hex": "a1", "reg": "4X-AAA", "type": "L2J", "owner": "El Al"},
        "a2": {"hex": "a2", "reg": "4X-AAB", "type": "L2J", "owner": "El Al Israel Airlines"},
        "a3": {"hex": "a3", "reg": "4X-AAC", "type": "L2J", "owner": "El Al"},
        "b1": {"hex": "b1", "reg": "4X-BBB", "type": "L1P", "owner": "Private"},
        "c1": {"hex": "c1", "reg": "4X-CCC", "type": "H2T", "owner": None},
    }
    fleets = israel.fleets(registry)
    assert [f["count"] for f in fleets] == [3, 1, 1]
    el_al = fleets[0]
    assert el_al["label"] in ("El Al", "El Al Israel Airlines")
    assert el_al["kind"] == "airline"
    assert el_al["hexes"] == ["a1", "a2", "a3"]
    assert {"label": "Private", "kind": "private", "count": 1} in [
        {"label": f["label"], "kind": f["kind"], "count": f["count"]} for f in fleets
    ]
    unknown = [f for f in fleets if f["kind"] == "unknown"]
    assert unknown and unknown[0]["label"] == "Unknown owner"
