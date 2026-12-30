"""End-2025 population and 2024-2025 growth as colour measures (CBS end-of-year)."""

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mapdata  # noqa: E402

CBS_INDICES = ROOT / "data" / "extra" / "cbs_indices.json"


def test_new_measures_map_to_expected_columns():
    assert mapdata.MEASURES["population2025"][1] == "pop_2025"
    assert mapdata.MEASURES["pop_growth_2025"][1] == "pop_growth_2024_2025_pcnt"


def test_new_measures_sit_in_people_group_exactly_once():
    people = mapdata.MEASURE_GROUPS["People"]
    for key in ("population2025", "pop_growth_2025"):
        assert people.count(key) == 1
        groups_with_key = [g for g, keys in mapdata.MEASURE_GROUPS.items() if key in keys]
        assert groups_with_key == ["People"]
    assert people[0] == "population2025"
    assert people.index("pop_growth_2025") == people.index("pop_growth_2024") + 1


def test_new_measures_are_direction_neutral():
    for key in ("population2025", "pop_growth_2025"):
        assert key not in mapdata.HIGHER_GREEN
        assert key not in mapdata.LOWER_GREEN
        assert mapdata.measure_direction(key) == "neutral"


def test_rankings_respect_2000_resident_floor_for_population2025():
    df = pd.DataFrame(
        {
            "name": ["Big A", "Big B", "Tiny", "Edge", "Mid"],
            "population": [50000, 30000, 300, 1999, 2000],
            "pop_2025": [60000, 31000, 900, 2500, 2100],
        }
    )
    top, bottom, eligible = mapdata.rankings(df, "population2025", n=10)
    assert eligible == 3
    assert set(top["name"]) == {"Big A", "Big B", "Mid"}
    assert "Tiny" not in set(top["name"]) | set(bottom["name"])
    assert "Edge" not in set(top["name"]) | set(bottom["name"])
    assert list(top["name"])[0] == "Big A"


def test_shipped_cbs_indices_population_coverage():
    data = json.loads(CBS_INDICES.read_text(encoding="utf-8"))
    towns = data["towns"]
    n2024 = sum(1 for t in towns.values() if isinstance(t.get("pop_2024"), (int, float)))
    n2025 = sum(1 for t in towns.values() if isinstance(t.get("pop_2025"), (int, float)))
    assert n2025 >= n2024 > 1200
