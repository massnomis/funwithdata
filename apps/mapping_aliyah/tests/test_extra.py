"""Extra theme data: loader, measure groups, rankings, grouped card, catalogue."""

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mapdata  # noqa: E402


def test_every_measure_in_exactly_one_group():
    grouped = [k for keys in mapdata.MEASURE_GROUPS.values() for k in keys]
    assert sorted(grouped) == sorted(mapdata.MEASURES)
    assert len(grouped) == len(set(grouped))


def test_load_extra_merges_and_skips_bad_files(tmp_path):
    (tmp_path / "a.json").write_text(
        json.dumps(
            {
                "meta": {"sources": []},
                "towns": {"4000": {"pop_density": 100}},
                "points": {"rail_stations": [{"name": "X", "lat": 32.0, "lon": 35.0}]},
                "national": {"pop_density": 50},
            }
        )
    )
    (tmp_path / "bad.json").write_text("{not json")
    extra = mapdata.load_extra(tmp_path)
    assert extra["towns"]["4000"]["pop_density"] == 100
    assert extra["points"]["rail_stations"][0]["name"] == "X"
    assert extra["national"]["pop_density"] == 50


def test_attach_extra_leaves_osm_places_blank():
    collection = {
        "features": [
            {"properties": {"key": "cbs-4000", "name": "Haifa"}},
            {"properties": {"key": "osm-node-1", "name": "Rafat"}},
        ]
    }
    mapdata._attach_extra(
        collection, {"towns": {"4000": {"pop_density": 123, "unlisted": 9}}}
    )
    assert collection["features"][0]["properties"]["pop_density"] == 123
    assert "unlisted" not in collection["features"][0]["properties"]
    assert "pop_density" not in collection["features"][1]["properties"]


def test_rankings_population_floor():
    df = pd.DataFrame(
        {
            "name": ["Tiny", "Big", "Mid"],
            "population": [50, 100000, 5000],
            "age_median": [99, 40, 30],
        }
    )
    top, bottom, eligible = mapdata.rankings(df, "age_median")
    assert eligible == 2
    assert top.iloc[0]["name"] == "Big"  # Tiny excluded by the floor
    assert bottom.iloc[0]["name"] == "Mid"


def test_grouped_card_and_catalogue_shapes():
    rows = mapdata.grouped_card_rows(
        {"pop_2023": 8000, "religion_majority_he": "יהודים"}, {"pop_2023": 9000000}
    )
    flat = [r for group in rows.values() for r in group]
    assert any("8,000" in r[1] for r in flat)
    catalogue = mapdata.load_catalogue()
    assert catalogue and all("status" in r and "licence" in r for r in catalogue)


def test_built_extra_covers_map():
    extra = mapdata.load_extra()
    assert len(extra["towns"]) >= 1400
    assert extra["towns"]["4100"]["pop_2023"] > 7000  # Katzrin


def test_held_licence_values_not_in_shipped_files():
    """Education/Dira/air-quality/BOI-FX values are licence-held: they must
    not be in the public repo files, only in the catalogue as held."""
    extra_dir = ROOT / "data" / "extra"
    held = ("fx_ils_per_unit", "education_2026", "dira_behanacha",
            "higher_ed_soi_2016", "nearest_air_quality_station",
            "air_quality_stations")
    for name in ("economy.json", "place_services.json", "infra_env.json"):
        data = json.loads((extra_dir / name).read_text(encoding="utf-8"))
        # Meta may name held sources; values must not be in towns/points/national.
        blob = json.dumps(
            {k: data.get(k) for k in ("towns", "points", "national")},
            ensure_ascii=False,
        )
        for key in held:
            assert key not in blob, (name, key)


def test_derive_extra_voting_and_economy():
    town = {
        "knesset": {
            "2013": {"turnout_pcnt": 50.0, "eligible": 100,
                     "top": [{"letters": "א", "share_pcnt": 40.0}]},
            "2022": {"turnout_pcnt": 55.0, "eligible": 120,
                     "top": [{"letters": "א", "share_pcnt": 45.0}]},
        },
        "municipal_2025": {"spend_per_resident_ils": 9000},
        "arnona": {"avg_residential_ils_m2_year": {"2025": 44.84}},
        "bus_stops": 0,
    }
    parties = {"2022": {"א": {"party_en": "Example Party"}}}
    out = mapdata._derive_extra(town, parties)
    assert out["turnout_change_2013_2022_pp"] == 5.0
    assert out["largest_party_2022_text"] == "Example Party"
    assert out["spend_per_resident_2025_ils"] == 9000
    assert out["arnona_avg_2025_ils_m2"] == 44.84
    assert "bus_stops" not in out  # 0 in MOT feed = no data, not "no buses"


def test_frame_and_card_without_extra_data():
    collection = {"features": [{"properties": {
        "key": "osm-1", "founded": None, "population": 10, "socio_cluster": None,
    }}]}
    df = mapdata.frame(collection)
    assert mapdata._blank(df.iloc[0]["turnout_2022_pcnt"])
    assert mapdata.grouped_card_rows(df.iloc[0].to_dict()) == {}
    assert mapdata.format_measure(df.iloc[0]["turnout_2022_pcnt"], "pcnt") == "—"


def test_subset_strips_properties_for_browser():
    collection = {"features": [{"properties": {
        "key": "cbs-4000", "name": "Haifa", "era": "x", "colour": [1, 2, 3],
        "age_median": 37, "religion_majority_he": "יהודים",
    }, "geometry": {"type": "Point", "coordinates": [35, 32]}}]}
    out = mapdata.subset(collection, pd.Series([True]), "age_median", (20, 40))
    props = out["features"][0]["properties"]
    assert set(props) == {"name", "key", "fill"}


def test_wave2_knesset_years_deep_merge(tmp_path):
    (tmp_path / "voting.json").write_text(json.dumps(
        {"towns": {"4100": {"knesset": {"2022": {"turnout_pcnt": 70.0}}}}}))
    (tmp_path / "voting_early.json").write_text(json.dumps(
        {"towns": {"4100": {"knesset": {"2003": {"turnout_pcnt": 60.0}}}}}))
    extra = mapdata.load_extra(tmp_path)
    years = extra["towns"]["4100"]["knesset"]
    assert years["2022"]["turnout_pcnt"] == 70.0
    assert years["2003"]["turnout_pcnt"] == 60.0


def test_wave2_derive_flat_fields():
    town = {
        "knesset": {"2003": {"turnout_pcnt": 60.0,
                             "top": [{"letters": "מחל", "share_pcnt": 33.7}]}},
        "education": {"institutions_total": 36,
                      "serving_level": {"kindergarten": 20, "high": 8},
                      "special_education_institutions": 8,
                      "institutions_per_1000_residents": 4.49},
        "dira_behanacha": {"lotteries_total": 1, "housing_units_total": 702},
        "air_quality": {"nearest_station_distance_km": 28.5,
                        "stations_within_10km": 0,
                        "nearest_station_name_he": "תחנה"},
        "plans_total": 55,
        "status_groups": {"approved": 31, "in_process": 11},
        "housing_units_delta_total": 2940,
        "latest_update": "2026-12-24",
    }
    parties = {"2003": {"מחל": {"party_en": "Likud"}}}
    out = mapdata._derive_extra(town, parties)
    assert out["turnout_2003_pcnt"] == 60.0
    assert out["largest_party_2003_text"] == "Likud"
    assert out["education_institutions_total"] == 36
    assert out["education_kindergartens"] == 20
    assert out["dira_units_total"] == 702
    assert out["nearest_air_station_km"] == 28.5
    assert out["plans_approved"] == 31
    assert out["plan_housing_units_delta"] == 2940


def test_wave2_shipped_data_spot_checks():
    extra = mapdata.load_extra()
    katzrin = extra["towns"]["4100"]
    assert katzrin["socio2023_cluster"] == 4
    assert katzrin["periph2020_cluster"] == 1
    assert katzrin["pop_2024"] == 8012
    assert katzrin["pop_2023_final"] == 7956
    assert katzrin["knesset"]["2003"]["turnout_pcnt"] == 60.0
    assert katzrin["knesset"]["2022"]["turnout_pcnt"] is not None
    assert len(extra["points"]["lightrail_stations"]) == 314
    assert len(extra["points"]["air_quality_stations"]) == 148
    # Held data stays absent: no FX values, no air index readings.
    blob = json.dumps(extra["towns"]["4100"])
    assert "fx" not in blob.lower()
