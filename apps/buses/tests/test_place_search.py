"""Location typeahead matching: English/Hebrew, typos, final letters, towns.

The planner's From/To boxes are Streamlit selectboxes (client-side fuzzy
filtering over the options we ship) with free text accepted for any stop.
These tests pin the server side of that: the option list, and the fuzzy
search that resolves typed text the option list did not contain.
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trip_planner import Place, place_options, search_places  # noqa: E402

ROWS = [
    # code, name_en, city_en, name (he), city (he), lat, lon
    ("1001", "Dizengoff Center", "Tel Aviv-Yafo", "דיזנגוף סנטר", "תל אביב יפו", 32.075, 34.775),
    ("1002", "Dizengoff Center", "Tel Aviv-Yafo", "דיזנגוף סנטר", "תל אביב יפו", 32.076, 34.776),
    ("1003", "Arlozorov Terminal", "Tel Aviv-Yafo", "מסוף ארלוזורוב", "תל אביב יפו", 32.083, 34.798),
    ("2001", "Jerusalem Central Bus Station", "Jerusalem", "תחנה מרכזית ירושלים", "ירושלים", 31.789, 35.203),
    ("2002", "Mahane Yehuda Market", "Jerusalem", "שוק מחנה יהודה", "ירושלים", 31.785, 35.212),
    ("3001", "Be'er Sheva Central Station", "Be'er Sheva", "תחנה מרכזית באר שבע", "באר שבע", 31.243, 34.798),
    ("4001", "Herzl Street", "Haifa", "רחוב הרצל", "חיפה", 32.815, 34.990),
    ("5001", "Station Road", "Petah Tikva", "דרך התחנה", "פתח תקווה", 32.090, 34.870),
]


def stops() -> pd.DataFrame:
    return pd.DataFrame(
        ROWS, columns=["code", "name_en", "city_en", "name", "city", "lat", "lon"]
    )


def labels(found):
    return [p.label for p in found]


def test_partial_and_word_order():
    assert labels(search_places(stops(), "dizeng"))[0].startswith("Dizengoff Center")
    assert labels(search_places(stops(), "center dizengoff"))[0].startswith("Dizengoff")
    assert labels(search_places(stops(), "dizeng cen"))[0].startswith("Dizengoff")


def test_english_typos():
    assert labels(search_places(stops(), "dizengof"))[0].startswith("Dizengoff")  # dropped f
    assert labels(search_places(stops(), "jeruslem"))[0].startswith("Jerusalem")
    assert labels(search_places(stops(), "arlozorv"))[0].startswith("Arlozorov")


def test_hebrew_partial_typo_and_final_letters():
    # Partial Hebrew, and the same word typed with a non-final letter where
    # the name has a final one (and the other way round) must still match.
    assert "Jerusalem" in labels(search_places(stops(), "ירושל"))[0]
    assert "Jerusalem" in labels(search_places(stops(), "ירושלימ"))[0]  # מ for ם
    assert "Dizengoff" in labels(search_places(stops(), "דיזנגופ"))[0]  # פ for ף
    assert "Dizengoff" in labels(search_places(stops(), "דיזנגוף סנטר"))[0]
    assert "Haifa" in labels(search_places(stops(), "חיפה"))[0]


def test_punctuation_and_transliteration_variants():
    assert labels(search_places(stops(), "beer sheva"))[0].startswith("Be'er Sheva")
    assert labels(search_places(stops(), "be'er-sheva"))[0].startswith("Be'er Sheva")
    assert labels(search_places(stops(), "yerushalayim"))[0].startswith("Jerusalem")
    assert labels(search_places(stops(), "petach tikva"))[0].startswith("Petah Tikva")
    assert labels(search_places(stops(), "tel aviv jaffa"))[0].startswith("Tel Aviv-Yafo")


def test_town_first_and_bilingual_labels():
    found = search_places(stops(), "jerusalem")
    assert found[0].label == "Jerusalem (town centre)"
    assert found[0].label_he == "ירושלים"
    stop = search_places(stops(), "dizengoff")[0]
    assert stop.label_he == "דיזנגוף סנטר"


def test_mixed_english_and_hebrew_words():
    assert labels(search_places(stops(), "center תל"))[0].startswith("Dizengoff")


def test_no_match_is_honest_and_short_queries_stay_empty():
    assert search_places(stops(), "zzzzqq") == []
    assert search_places(stops(), "x") == []
    assert search_places(stops(), "") == []


def test_stop_code_still_exact():
    assert labels(search_places(stops(), "2001"))[0].startswith("Stop 2001")


def test_place_options_recent_nearby_then_towns_biggest_first():
    recent = [Place("Mahane Yehuda Market, Jerusalem", 31.785, 35.212, "שוק מחנה יהודה")]
    here = (32.0755, 34.7755)  # next to Dizengoff Center
    options = place_options(stops(), recent=recent, here=here)
    got = labels(options)
    assert got[0].startswith("Mahane Yehuda")  # recent first
    assert any(g.startswith("Dizengoff Center") for g in got[1:4])  # nearby next
    towns = [g for g in got if g.endswith("(town centre)")]
    assert towns[0] == "Tel Aviv-Yafo (town centre)"  # most stops first
    assert "Jerusalem (town centre)" in towns
    assert len(got) == len(set(got))  # no duplicates
    # Every option carries its Hebrew name so typing Hebrew filters the list.
    assert all(p.label_he for p in options)


def test_place_options_without_location_or_recent():
    options = place_options(stops())
    assert options and all(p.label.endswith("(town centre)") or "Station" in p.label
                           or "Terminal" in p.label for p in options)


def test_every_stop_option_carries_its_code_and_towns_do_not():
    options = place_options(stops())
    by_label = {p.label: p for p in options}
    # The landmark stops carry their stop code, so the visitor knows which
    # stop the suggestion means.
    assert by_label["Jerusalem Central Bus Station, Jerusalem"].code == "2001"
    assert by_label["Arlozorov Terminal, Tel Aviv-Yafo"].code == "1003"
    # A town is not a stop, so it has no code to show.
    assert by_label["Tel Aviv-Yafo (town centre)"].code == ""
    assert all(not p.code for p in options if p.label.endswith("(town centre)"))


def test_code_search_result_keeps_the_code_without_repeating_it():
    from modes import route_planner

    found = search_places(stops(), "2001")[0]
    assert found.label.startswith("Stop 2001: ")
    assert found.code == "2001"
    # Already in the label, so the shown suggestion does not say it twice.
    assert route_planner._option_label(found).count("Stop 2001") == 1


def test_nearby_grouped_bays_show_no_single_bay_code():
    # Dizengoff Center is two bays (1001/1002) under one name: the grouped
    # suggestion must not carry one bay's code as if it identified both.
    here = (32.0755, 34.7755)
    near = [p for p in place_options(stops(), here=here)
            if p.label.startswith("Dizengoff Center")]
    assert near and near[0].code == ""


def test_suggestion_text_shows_the_stop_code_beside_english_and_hebrew():
    from modes import route_planner

    stop = next(p for p in place_options(stops()) if p.code == "2001")
    text = route_planner._option_label(stop)
    assert stop.label in text
    assert "תחנה מרכזית ירושלים" in text  # Hebrew beside English
    assert f"Stop {stop.code}" in text
    town = next(p for p in place_options(stops()) if not p.code)
    assert "Stop" not in route_planner._option_label(town)
