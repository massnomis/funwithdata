"""Data-integrity and presentation guardrails for the held Mapping Aliyah data.

Three promises the page makes, pinned as tests so a data refresh or a new
measure cannot quietly break them:

- Published counts (README coverage line, catalogue coverage wording, the
  page description) agree with the held data files they describe. Expected
  values are derived from the data at test time, never hardcoded, so a
  refresh only fails here if the wording was not updated with it.
- Founding years are sane: integers or honestly missing (never zero-filled),
  each dated place naming its year source.
- Sensitive aggregates (religion / origin / aliyah / safety, incl. foreign
  residents and new-olim flow) stay card/compare only: never a colour-by
  measure, never ranked. The named-military-areas layer stays off by
  default and its records carry coarse public names and positions only.
"""

import gzip
import json
import re
import sys
from datetime import date
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mapdata  # noqa: E402

pytestmark = pytest.mark.skipif(
    not mapdata.DATA.exists(), reason="data not built"
)


def _features():
    with gzip.open(mapdata.DATA, "rt", encoding="utf-8") as fh:
        return json.load(fh)["features"]


def _num(text):
    return int(text.replace(",", ""))


# ---------------------------------------------------------------- counts

def test_readme_coverage_counts_match_held_localities():
    feats = _features()
    props = [f["properties"] for f in feats]
    dated = [p for p in props if p.get("founded") is not None]
    outlines = [p for p in props
                if not str(p.get("outline", "")).startswith("Approximate")]
    circles = [p for p in props
               if str(p.get("outline", "")).startswith("Approximate")]
    assert len(outlines) + len(circles) == len(props)

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    m = re.search(
        r"Coverage in the current build: ([\d,]+) places; ([\d,]+) with a "
        r"founding year \(([\d,]+) from CBS, ([\d,]+) from\s+Wikidata\)\. "
        r"([\d,]+) have a real OSM outline; ([\d,]+) are circles",
        readme,
    )
    assert m, "README coverage line not found in its expected shape"
    total, n_dated, n_cbs, n_wikidata, n_outlines, n_circles = (
        _num(g) for g in m.groups()
    )
    assert total == len(props)
    assert n_dated == len(dated)
    assert n_cbs == sum(1 for p in dated if p.get("year_source") == "CBS")
    assert n_wikidata == sum(
        1 for p in dated if p.get("year_source") == "Wikidata")
    assert n_outlines == len(outlines)
    assert n_circles == len(circles)


def test_page_description_count_matches_held_localities():
    preview = (ROOT / "preview.py").read_text(encoding="utf-8")
    m = re.search(r"When each of ([\d,]+) localities was founded", preview)
    assert m, "page description locality count not found"
    assert _num(m.group(1)) == len(_features())


def test_catalogue_counts_match_held_data():
    feats = _features()
    props = [f["properties"] for f in feats]
    points = mapdata.load_extra().get("points") or {}
    rows = {r["name"]: r for r in mapdata.load_catalogue(extra={})}

    osm = rows["OpenStreetMap outlines, Palestinian places, point layers"]
    m = re.fullmatch(r"([\d,]+) outlines of ([\d,]+) places", osm["coverage"])
    assert m, osm["coverage"]
    circles = sum(1 for p in props
                  if str(p.get("outline", "")).startswith("Approximate"))
    assert _num(m.group(1)) == len(props) - circles
    assert _num(m.group(2)) == len(props)
    m = re.match(r"([\d,]+) places are population-sized circles", osm["notes"])
    assert m and _num(m.group(1)) == circles, osm["notes"]

    wikidata = rows["Wikidata inception / founded by"]
    m = re.fullmatch(r"([\d,]+) founding years, ([\d,]+) founders",
                     wikidata["coverage"])
    assert m, wikidata["coverage"]
    assert _num(m.group(1)) == sum(
        1 for p in props if p.get("year_source") == "Wikidata")
    assert _num(m.group(2)) == sum(1 for p in props if p.get("founded_by"))

    # Point-layer catalogue rows whose counts are the held point lists.
    checks = [
        ("Rail stations, airports, ports, parks/reserves/beaches, "
         "motorway junctions",
         r"([\d,]+) rail, ([\d,]+) airports, ([\d,]+) ports, "
         r"([\d,]+) parks/beaches",
         ("rail_stations", "airports", "ports", "parks")),
        ("Named military camps/bases (optional layer, off by default)",
         r"([\d,]+) coarse named camps/bases of [\d,]+ named features",
         ("military_named",)),
        ("Air-quality monitoring stations (list only; index values held)",
         r"([\d,]+) fixed stations; nearest-station distance for all "
         r"([\d,]+) places",
         ("air_quality_stations", None)),
        ("Light-rail stations",
         r"([\d,]+) stations: .* for all ([\d,]+) places",
         ("lightrail_stations", None)),
        ("Hospitals, pharmacies, clinics, universities mapped in "
         "OpenStreetMap",
         r"([\d,]+) hospitals, ([\d,]+) universities/colleges points"
         r"; counts in town outlines",
         ("hospitals", "universities")),
    ]
    for name, pattern, layers in checks:
        coverage = rows[name]["coverage"]
        m = re.fullmatch(pattern, coverage)
        assert m, (name, coverage)
        for group, layer in zip(m.groups(), layers):
            expected = len(props) if layer is None else len(points[layer])
            assert _num(group) == expected, (name, layer, coverage)


def test_catalogue_statuses_are_from_the_known_set():
    rows = mapdata.load_catalogue(extra={})
    assert rows
    assert {r["status"] for r in rows} <= {
        "live", "catalogue-only", "blocked"}
    # A live row must say what it covers; held rows must not claim coverage
    # figures the map does not show.
    for row in rows:
        assert row["name"] and row["source"] and row["licence"], row
        if row["status"] == "live":
            assert row["coverage"] not in ("", "—"), row["name"]


# ---------------------------------------------------------- founding years

def test_founding_years_are_sane_and_missing_stays_missing():
    props = [f["properties"] for f in _features()]
    this_year = date.today().year
    for p in props:
        year = p.get("founded")
        if year is None:
            # Missing is missing: no source claimed, era says so plainly.
            assert not p.get("year_source"), p["name"]
            assert p.get("era") == "Year not recorded", p["name"]
            continue
        assert isinstance(year, int) and not isinstance(year, bool), (
            p["name"], year)
        # Ancient places are real (Jericho is millennia BCE); a year of 0
        # or a future year is a data error, never a founding.
        assert -10_000 <= year <= this_year, (p["name"], year)
        assert year != 0, p["name"]
        assert p.get("year_source") in ("CBS", "Wikidata"), (
            p["name"], p.get("year_source"))
        assert p.get("era") != "Year not recorded", p["name"]


def test_frame_keeps_missing_years_as_na_not_zero():
    df = mapdata.frame(mapdata.load())
    props = [f["properties"] for f in _features()]
    undated = sum(1 for p in props if p.get("founded") is None)
    assert int(df["founded"].isna().sum()) == undated
    assert not (df["founded"].dropna() == 0).any()


# ------------------------------------------------- sensitive aggregates

# The card/compare-only fields, by family. New fields matching these
# families are caught by the pattern test below even before anyone adds
# them to this list.
SENSITIVE_FIELDS = frozenset({
    # religion / population composition
    "religion_majority_he", "religiosity_mode_he",
    "pop_2023_israelis", "pop_2023_jews_and_others", "pop_2023_arabs",
    "pop_2023_foreigners", "foreigners_pcnt",
    # origin / aliyah (Census 2022)
    "jews_born_israel_pcnt", "jews_born_abroad_pcnt",
    "aliya_2002_plus_pcnt", "aliya_2010_plus_pcnt",
    "origin_israel_pcnt", "origin_asia_pcnt", "origin_africa_pcnt",
    "origin_europe_pcnt", "origin_america_pcnt",
    # safety aggregates
    "road_accidents_5y_count", "road_dead_5y_count",
    "road_severely_injured_5y_count", "road_injured_5y_count",
    "road_pedestrians_injured_5y_count",
    "crime_files_2025_count", "crime_files_per_1000",
} | {f for f in mapdata.EXTRA_FIELDS if f.startswith("olim_")})

_SENSITIVE_PATTERN = re.compile(
    r"^(olim_|origin_|aliya_|crime_|road_)"
    r"|religion|religiosity|foreigners"
)


def test_sensitive_fields_are_never_colour_or_ranking_measures():
    measure_cols = {col for _, col, _ in mapdata.MEASURES.values() if col}
    assert not (SENSITIVE_FIELDS & measure_cols)
    # Future fields in a sensitive family must not slip into the picker.
    for col in measure_cols:
        assert not _SENSITIVE_PATTERN.search(col), col
    # The picker options are exactly MEASURE_GROUPS over MEASURES; the
    # valence sets must not smuggle a non-measure in either.
    grouped = {k for keys in mapdata.MEASURE_GROUPS.values() for k in keys}
    assert grouped <= set(mapdata.MEASURES)
    assert mapdata.HIGHER_GREEN <= set(mapdata.MEASURES)
    assert mapdata.LOWER_GREEN <= set(mapdata.MEASURES)
    # Rankings resolve through MEASURES, so a sensitive field name asked
    # for directly ranks nothing instead of ranking the aggregate.
    df = mapdata.frame(mapdata.load())
    for field in sorted(SENSITIVE_FIELDS):
        top, bottom, eligible = mapdata.rankings(df, field)
        assert eligible == 0 and top.empty and bottom.empty, field


def test_sensitive_fields_stay_available_on_card_and_compare():
    card_cols = {col for rows in mapdata.CARD_GROUPS.values()
                 for _, col, _ in rows}
    # Compare iterates CARD_GROUPS, so card presence is compare presence.
    assert SENSITIVE_FIELDS <= card_cols


# ------------------------------------------------------------ military

def test_military_layer_records_are_coarse_names_only():
    points = mapdata.load_extra().get("points") or {}
    rows = points.get("military_named") or []
    assert rows, "military_named point layer missing from held data"
    banned = ("unit", "strength", "weapon", "operational", "personnel",
              "soldier", "commander", "capabilit")
    for row in rows:
        assert set(row) <= {"name", "name_he", "lat", "lon"}, row
        assert isinstance(row["name"], str) and row["name"].strip(), row
        assert 29.0 <= row["lat"] <= 34.0, row
        assert 34.0 <= row["lon"] <= 36.5, row
        for key in row:
            assert not any(b in key.lower() for b in banned), row


def test_military_layer_is_off_by_default():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    military = [t for t in at.toggle
                if t.label.startswith("Named military areas")]
    assert len(military) == 1, [t.label for t in at.toggle]
    assert military[0].value is False
    # Every optional point layer starts off; the map opens on localities.
    layer_toggles = [t for t in at.toggle if "(" in t.label
                     and t.label.rsplit("(", 1)[-1].rstrip(")").replace(
                         ",", "").isdigit()]
    assert layer_toggles
    assert all(t.value is False for t in layer_toggles)
