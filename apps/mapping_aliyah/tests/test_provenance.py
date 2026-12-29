import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mapdata  # noqa: E402


def test_attribution_line_links_sources_with_runtime_date():
    line = mapdata.attribution_line("3 February 2026")
    assert "[CBS via data.gov.il](https://data.gov.il)" in line
    assert "[Wikidata](https://www.wikidata.org)" in line
    assert "CC0" in line
    assert "https://www.openstreetmap.org/copyright" in line
    assert "ODbL" in line
    # Retrieval date is the caller's runtime build date, not hardcoded.
    assert "retrieved at build on 3 February 2026" in line
    assert "vintage not recorded" in line


def test_tooltip_marks_founder_source_and_approximate_location():
    lines = mapdata.tooltip_lines(
        {
            "founded_text": "1929",
            "year_source": "CBS",
            "founded_by": "Some Founder",
            "outline": "Approximate circle (no OSM outline)",
        }
    )
    assert lines["tt_5"] == "Year source: CBS"
    assert lines["tt_6"] == "Founded by: Some Founder (Wikidata)"
    assert "approximate location, not a boundary" in lines["tt_22"]
    assert "OpenStreetMap" in lines["tt_22"]


def test_tooltip_no_founder_no_source_mark_and_outline_spelled_out():
    lines = mapdata.tooltip_lines(
        {"founded_text": "1900", "year_source": "Wikidata",
         "outline": "OSM place outline"}
    )
    assert lines["tt_6"] == ""
    assert lines["tt_22"] == "Outline: OpenStreetMap place outline"


def test_catalogue_vintage_wording_is_honest(tmp_path):
    path = tmp_path / "catalogue.json"
    path.write_text(
        json.dumps(
            {
                "datasets": [
                    {"name": "A", "vintage": "Build date in README"},
                    {"name": "B", "vintage": "\u2014"},
                    {"name": "C", "vintage": "2023"},
                    {"name": "D"},
                ]
            }
        ),
        encoding="utf-8",
    )
    rows = {r["name"]: r for r in mapdata.load_catalogue(path, extra={})}
    assert rows["A"]["vintage"].startswith("retrieved at build")
    assert "README" not in rows["A"]["vintage"]
    assert rows["B"]["vintage"] == "vintage not recorded"
    assert rows["C"]["vintage"] == "2023"
    assert rows["D"]["vintage"] == "vintage not recorded"


@pytest.mark.skipif(not mapdata.DATA.exists(), reason="data not built")
def test_page_shows_attribution_links():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    captions = [c.value for c in at.caption]
    assert any("https://data.gov.il" in c for c in captions), captions[:5]
    assert any("openstreetmap.org/copyright" in c for c in captions)
    markdown = "\n".join(m.value for m in at.markdown)
    assert "[Wikidata](https://www.wikidata.org)" in markdown
    assert "approximate location" in markdown
