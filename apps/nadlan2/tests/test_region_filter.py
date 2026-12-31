"""Region filter: presets group CBS districts (North = North + Haifa,
incl. northern regional-council towns). Static + data checks, no network."""

import json
import re
from pathlib import Path

SITE = Path(__file__).resolve().parents[1]
APP = (SITE / "assets" / "app.js").read_text(encoding="utf-8")
TOWNS = json.loads((SITE / "data" / "towns.json").read_text(encoding="utf-8"))


def _regions():
    block = APP[APP.index("const REGIONS = {"):APP.index("};", APP.index("const REGIONS = {"))]
    return {k: re.findall(r'"([^"]+)"', v)
            for k, v in re.findall(r"(\w+): \[([^\]]+)\]", block)}


def test_regions_cover_every_district_once():
    regions = _regions()
    grouped = [d for ds in regions.values() for d in ds]
    in_data = {t["district"] for t in TOWNS if t["district"]}
    assert set(grouped) == in_data
    assert len(grouped) == len(set(grouped)), "district in two regions"


def test_north_includes_northern_regional_council_towns():
    north = _regions()["north"]
    assert north == ["הצפון", "חיפה"]
    towns = [t for t in TOWNS if t["district"] in north]
    assert len(towns) == 373 + 80
    # Golan / Jezreel / Galilee subdistricts (regional-council country) in,
    # Centre/South out.
    assert {"גולן", "יזרעאל", "צפת", "כנרת", "עכו"} <= {t["subdistrict"] for t in towns}
    assert not [t for t in towns if t["district_en"] in ("Centre", "South", "Tel Aviv")]


def test_explorer_and_rankings_wired():
    for needle in ('data-region="${k}"', "syncDistrictChips",
                   'params.get("region")', 'id="region"',
                   "REGIONS[region].includes(t.district)"):
        assert needle in APP, needle


def _subdistrict_en():
    block = APP[APP.index("const SUBDISTRICT_EN = {"):]
    block = block[:block.index("};")]
    return dict(re.findall(r'"([^"]+)": "([^"]+)"', block))


def test_subdistrict_hierarchy_in_data():
    # Region > district > subdistrict > town: every subdistrict sits in
    # exactly one district, and all but one town carry a subdistrict.
    by_sub = {}
    for t in TOWNS:
        if t["subdistrict"]:
            by_sub.setdefault(t["subdistrict"], set()).add(t["district"])
    assert len(by_sub) == 22
    assert all(len(ds) == 1 for ds in by_sub.values())
    assert sum(1 for t in TOWNS if t["subdistrict"]) == 981
    golan = [t for t in TOWNS if t["subdistrict"] == "גולן"]
    assert len(golan) == 30
    assert {t["district"] for t in golan} == {"הצפון"}


def test_every_subdistrict_has_english_name():
    in_data = {t["subdistrict"] for t in TOWNS if t["subdistrict"]}
    assert set(_subdistrict_en()) == in_data


def test_subdistrict_filter_wired_with_cascade():
    for needle in ('data-sub="${esc(sd)}"', "pruneSubdistricts",
                   "ex.subdistricts.has(t.subdistrict)",
                   'q.set("sd"', 'params.get("sd")',
                   'id="subdistrict"', 'params.get("subdistrict")',
                   "t.subdistrict === subdistrict",
                   '"exp.subdistricts": "Subdistricts"',
                   '"exp.subdistricts": "נפות"'):
        assert needle in APP, needle
