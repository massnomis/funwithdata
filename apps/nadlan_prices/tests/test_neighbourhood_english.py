"""English neighbourhood names: the OpenStreetMap lookup, and how the app shows it."""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import present as pr
from urban import normalize

NAMES = Path(__file__).resolve().parent.parent / "sources" / "neighbourhood_names_en.json"
HEBREW = re.compile(r"[\u0590-\u05ff]")


def test_lookup_file_is_well_formed():
    names = json.loads(NAMES.read_text(encoding="utf-8"))
    assert len(names) > 500
    for key, en in names.items():
        town, _, hood = key.partition("|")
        assert town and hood and town == normalize(town) and hood == normalize(hood), key
        assert en and not HEBREW.search(en), (key, en)  # English only, never Hebrew
        assert en == en.strip(), key


def test_known_neighbourhood_is_english_then_hebrew():
    assert pr.english_neighbourhood("צהלה", "תל אביב -יפו") == "Zahala"
    assert pr.neighbourhood_name("צהלה", "תל אביב -יפו") == f"Zahala · {pr.iso('צהלה')}"
    assert pr.neighbourhood_titles("צהלה", "תל אביב -יפו") == (
        f"Zahala · {pr.iso('צהלה')}",
        pr.town("תל אביב -יפו"),
    )


def test_town_spelling_is_part_of_the_key():
    # the same neighbourhood name in another town has no entry unless OSM placed it there
    assert pr.english_neighbourhood("צהלה", "חיפה") == ""
    assert pr.neighbourhood_name("צהלה", "חיפה") == pr.iso("צהלה")


def test_no_english_means_hebrew_only():
    assert pr.neighbourhood_name("שכונה שאין לה שם", "תל אביב -יפו") == pr.iso("שכונה שאין לה שם")
    assert pr.neighbourhood_name("", "תל אביב -יפו") == ""
    assert pr.english_neighbourhood(None, None) == ""


def test_neighbourhood_line_keeps_the_town_bilingual():
    line = pr.neighbourhood("צהלה", "תל אביב -יפו")
    assert line.startswith(pr.LRM + "Zahala · ") and line.endswith(pr.town("תל אביב -יפו"))
