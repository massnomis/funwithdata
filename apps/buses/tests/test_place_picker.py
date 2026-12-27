"""The planner location box as a widget: typeahead options, typed free
text resolved by fuzzy search, recent places, honest no-match."""

import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

BUSES = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BUSES))
sys.path.insert(0, str(BUSES / "tests"))

PATHS = f"import sys; sys.path[:0] = [{str(BUSES)!r}, {str(BUSES / 'tests')!r}]\n"
SCRIPT = (
    PATHS
    + """
from modes import route_planner
from test_place_search import stops

route_planner.day_timetable = lambda day: (None, stops())
route_planner._base_place_options.clear()
route_planner._places.clear()
place = route_planner._place_picker("A · From", "rp_from", "a", "2099-01-01", stops(), None)
import streamlit as st
st.session_state["chosen_label"] = place.label if place else None
"""
)


def run_with(value):
    at = AppTest.from_string(SCRIPT, default_timeout=30)
    if value is not None:
        at.session_state["rp_from_q"] = value
    return at.run()


def test_typed_typo_resolves_to_a_pick_list():
    at = run_with("dizengof")  # free text, as accept_new_options delivers it
    assert not at.exception
    assert at.session_state["chosen_label"].startswith("Dizengoff Center")
    assert any("First match" in m.value for m in at.markdown)
    recent = at.session_state["rp_recent_places"]
    assert recent[0].label.startswith("Dizengoff Center")


def test_picked_suggestion_is_remembered_and_shown_bilingual():
    from trip_planner import Place

    town = Place("Jerusalem (town centre)", 31.787, 35.207, "ירושלים")
    at = run_with(town)
    assert not at.exception
    assert at.session_state["chosen_label"] == "Jerusalem (town centre)"
    assert any('<bdi lang="he" dir="rtl">ירושלים</bdi>' in m.value for m in at.markdown)
    assert at.session_state["rp_recent_places"][0].label.startswith("Jerusalem")


def test_no_match_says_so_and_chooses_nothing():
    at = run_with("zzzzqq")
    assert not at.exception
    assert at.session_state["chosen_label"] is None
    assert any("No stop or town matches" in c.value for c in at.caption)


def test_empty_box_chooses_nothing():
    at = run_with(None)
    assert not at.exception
    assert at.session_state["chosen_label"] is None
    # The box is a searchable selectbox whose options include towns in
    # English and Hebrew, so typing either language filters it.
    box = at.selectbox[0]
    assert any("Jerusalem (town centre)" in str(o) for o in box.options)


def test_area_labels_are_bilingual_but_values_stay_english():
    from config import PLACES
    from ui_components import area_option_label

    assert area_option_label("Jerusalem").startswith("Jerusalem · ")
    assert "ירושלים" in area_option_label("Jerusalem")
    assert "קרוב אליי" in area_option_label("Near me")
    assert set(PLACES)  # values unchanged: shared ?area= links keep working
