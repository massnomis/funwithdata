"""Neighbourhood source data quality: fixtures pin the checker, and the
real file must match the known-problems baseline exactly (ratchet)."""

import json
import sys
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))

from check_neighbourhoods import check_features  # noqa: E402


def feat(settlement, name, ring=None, fid="auto", **extra):
    ring = ring or [[0, 0], [1, 0], [1, 1], [0, 0]]
    props = {"settlement": settlement, "name": name, **extra}
    if fid == "auto":
        fid = f"{settlement or 'unknown-settlement'}|{name}|{abs(hash((settlement, name, str(ring)))) % 10**12:012d}"
    if fid:
        props["id"] = fid
    return {
        "type": "Feature",
        "properties": props,
        "geometry": {"type": "Polygon", "coordinates": [ring]},
    }


def test_clean_file_has_no_problems():
    assert check_features([feat("חיפה", "הדר"), feat("עכו", "הדר", [[2, 2], [3, 2], [3, 3], [2, 2]])]) == []


def test_duplicate_settlement_and_name_with_distinct_ids_is_fine():
    # distinct areas sharing a name are legitimate once ids tell them apart
    assert check_features(
        [feat("חיפה", "הדר מרכז"), feat("חיפה", "הדר מרכז", [[5, 5], [6, 5], [6, 6], [5, 5]])]
    ) == []


def test_duplicate_id_fails():
    problems = check_features(
        [feat("חיפה", "א", fid="x|א|1"), feat("עכו", "ב", [[5, 5], [6, 5], [6, 6], [5, 5]], fid="x|א|1")]
    )
    assert problems == ["duplicate id x2: 'x|א|1'"]


def test_missing_id_fails():
    problems = check_features([feat("חיפה", "א", fid=None)])
    assert len(problems) == 1 and "missing id" in problems[0]


def test_blank_settlement_or_name_fails():
    problems = check_features([feat("", "הר חמד"), feat("חיפה", " ", [[5, 5], [6, 5], [6, 6], [5, 5]])])
    assert len(problems) == 2
    assert "blank settlement" in problems[0] or "blank settlement" in problems[1]


def test_blank_settlement_flagged_unknown_is_fine():
    assert check_features([feat("", "הר חמד", settlement_unknown=True)]) == []


def test_identical_geometry_under_two_keys_fails():
    problems = check_features([feat("חיפה", "א"), feat("עכו", "ב")])
    assert len(problems) == 1 and "identical geometry" in problems[0]


def test_missing_geometry_fails():
    broken = feat("חיפה", "א")
    broken["geometry"] = None
    problems = check_features([broken])
    assert len(problems) == 1 and "non-polygon" in problems[0]


def test_real_file_matches_known_problems_baseline():
    features = json.loads((APP / "sources" / "neighbourhoods.geojson").read_text(encoding="utf-8"))["features"]
    known = json.loads((APP / "sources" / "neighbourhoods_known_problems.json").read_text(encoding="utf-8"))
    assert check_features(features) == sorted(known), (
        "neighbourhood problems changed: fix new ones, or remove fixed "
        "ones from neighbourhoods_known_problems.json"
    )
