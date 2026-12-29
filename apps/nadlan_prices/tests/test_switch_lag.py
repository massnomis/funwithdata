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


def test_placeholder_container_is_not_collapsed_by_style_rule():
    # Regression (live PR #270): the hide-stale <style> shared the
    # placeholder's markdown, and the rule collapsing style-holding
    # containers to zero height clipped the loading banner itself --
    # in the DOM, never visibly rendered. Both guards must stay.
    assert ":has(style):not(:has(.section-loading))" in ui.CSS
    source = (HERE / "ui.py").read_text()
    placeholder = source.split("def loading_placeholder")[1].split("\n\n\n")[0]
    assert 'slot.markdown(\n        f"<p class=\'section-loading\'' in placeholder
    assert "style +" not in placeholder


def test_placeholder_is_a_visible_banner():
    # Real height, contrast and a spinner -- not muted aria-only text.
    assert ".section-loading{display:flex" in ui.CSS
    assert "min-height:52px" in ui.CSS
    assert "section-spin" in ui.CSS


def test_both_phases_hide_stale():
    assert ui.PHASE1_HIDE_STALE is True
    app = (HERE / "app.py").read_text()
    assert "ui.loading_placeholder(page, hide_stale=ui.PHASE1_HIDE_STALE)" in app
    assert "ui.loading_placeholder(page, hide_stale=True)" in app


def test_click_feedback_banner_and_dim_installed():
    js = ui.SWITCH_FEEDBACK_JS
    assert "nadlan-switch-banner" in js
    assert '.st-key-nav button' in js
    assert 'st-key-view_' in js
    assert 'aria-checked' in js  # already-selected section: no banner
    assert "data-nadlan-dimmed" in js
    # Cleanup: hand over to the server placeholder, clear when the run
    # finishes, hard cap so it can never stick.
    assert ".section-loading" in js
    assert "8000" in js
    app = (HERE / "app.py").read_text()
    assert "ui.switch_feedback()" in app
