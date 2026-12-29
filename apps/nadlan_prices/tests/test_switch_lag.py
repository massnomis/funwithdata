"""Two-phase section switch: placeholder exactly once, never a rerun loop."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

import ui  # noqa: E402


def test_first_load_renders_directly():
    state = {}
    assert ui.switch_phase(state, "map") == "render"
    assert state[ui.RENDERED_PAGE] == "map"


def test_query_param_entry_renders_directly():
    # Deep link straight into a section: nothing stale to clear.
    state = {}
    assert ui.switch_phase(state, "streets") == "render"


def test_switch_goes_through_placeholder_exactly_once():
    state = {}
    assert ui.switch_phase(state, "map") == "render"
    assert ui.switch_phase(state, "streets") == "placeholder"
    assert ui.switch_phase(state, "streets") == "render-after-switch"
    assert state[ui.PENDING_PAGE] is None
    assert state[ui.RENDERED_PAGE] == "streets"


def test_same_page_reruns_never_placeholder():
    state = {}
    ui.switch_phase(state, "map")
    for _ in range(5):  # filter/widget changes rerun the same page
        assert ui.switch_phase(state, "map") == "render"


def test_no_rerun_loop_across_many_switches():
    state = {}
    phases = [ui.switch_phase(state, page) for page in ("map", "place", "place", "map", "map")]
    assert phases == ["render", "placeholder", "render-after-switch", "placeholder", "render-after-switch"]


def test_view_switch_inside_section_also_placeholders():
    state = {}
    ui.switch_phase(state, "map")
    assert ui.switch_phase(state, "rankings") == "placeholder"
    assert ui.switch_phase(state, "rankings") == "render-after-switch"


def test_placeholder_names_the_section():
    assert ui.view_label("streets") == "Sales & streets · Hot streets"
    assert ui.view_label("place") == "Town"
    assert ui.view_label("rankings") == "Map · Rankings"
    assert ".section-loading" in ui.CSS
