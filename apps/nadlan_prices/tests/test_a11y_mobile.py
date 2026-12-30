"""Accessibility / phone checks: Hebrew marking, focus, tap targets, empty states."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import ui

APP = Path(__file__).resolve().parent.parent


def test_hebrew_runs_are_marked_lang_and_dir():
    out = ui.esc_bidi("Haifa · חיפה")
    assert out == "Haifa · <span lang='he' dir='rtl'>חיפה</span>"
    out = ui.esc_bidi("Tel Aviv - Yafo · תל אביב -יפו")
    assert "<span lang='he' dir='rtl'>תל אביב -יפו</span>" in out
    assert ui.esc_bidi("Haifa") == "Haifa"
    assert ui.esc_bidi("<b>חיפה</b>") == "&lt;b&gt;<span lang='he' dir='rtl'>חיפה</span>&lt;/b&gt;"


def test_focus_visible_and_tap_targets_in_css():
    assert ":focus-visible" in ui.CSS and "outline:3px" in ui.CSS
    for selector in (".stButton button", ".stDownloadButton button", "stExpander",
                     "stSelectbox", "stTextInput", "stCheckbox", "stTabs"):
        assert selector in ui.CSS
    assert ui.CSS.count("min-height:44px") >= 5


def test_phone_overflow_guards():
    # Long chips / legend labels / place names wrap instead of forcing sideways scroll.
    assert ".chip{border" in ui.CSS and "white-space:nowrap" not in ui.CSS.split(".chip{")[1].split("}")[0]
    assert ".legend-labels{flex-wrap:wrap" in ui.CSS
    assert ".place-name{overflow-wrap:anywhere}" in ui.CSS


def test_empty_states_give_a_next_step_and_no_internal_commands():
    for name in ("app.py", "hoods.py", "longrun.py"):
        text = (APP / name).read_text()
        assert "python -m pipeline" not in text
    hoods = (APP / "hoods.py").read_text()
    assert "Clear the town selection" in hoods
    app = (APP / "app.py").read_text()
    assert "Widen the period or rooms" in app
    assert "Lower the minimum sales" in app


def test_legend_swatches_are_decorative_words_carry_meaning():
    app = (APP / "app.py").read_text()
    assert "aria-hidden='true'" in app and "grey = no data" in app
    longrun = (APP / "longrun.py").read_text()
    assert longrun.count('aria-hidden="true"') >= 2 and "grey = no data" in longrun


def test_hot_streets_and_sexy_neighbourhoods_names_kept():
    assert ui.SECTIONS["sales"][1]["streets"] == "Hot streets"
    assert "Sexy Neighbourhoods" in (APP / "street_ranks.py").read_text()


def test_rank_scale_is_solid_full_range():
    import pandas as pd

    import colors

    fills = colors.rank_scale(pd.Series([10.0, 11.0, 12.0, 100.0]))
    assert fills[0] == [15, 122, 69, 255]  # cheapest shown: solid green
    assert fills[-1] == [214, 59, 59, 255]  # dearest shown: solid red
    assert all(f[3] == 255 for f in fills)
    assert colors.rank_scale(pd.Series([float("nan")])) == [[138, 138, 138, 255]]


def test_hebrew_lines_right_align_on_wrap():
    assert ".he-under{font-size:.9rem" in ui.CSS
    assert "direction:rtl;text-align:right" in ui.CSS


def test_showing_counts_and_deal_window_labels():
    app = (APP / "app.py").read_text()
    assert "Showing {len(table):,} places (phone list: first" in app
    assert "all apartment sizes" in app
    assert "since_months(_date.fromisoformat(newest_deal), 12)" in app
    streets = (APP / "street_ranks.py").read_text()
    assert "Showing {len(view):,} streets (phone list: first" in streets
    assert "rank_scale" in streets


def test_map_legend_padding_and_gentler_stale_fade():
    assert ".map-legend{padding-right:3rem" in ui.CSS
    assert '[data-stale="true"]{opacity:.6' in ui.CSS


def test_heat_chips_are_single_line_pills():
    # Sexy/Hot chips: fixed height, ellipsis, never push past the right edge.
    assert ".heat-chip{flex:0 1 auto;min-width:0;max-width:62%;height:28px" in ui.CSS
    assert "white-space:nowrap;overflow:hidden;text-overflow:ellipsis" in ui.CSS
    assert ".heat-name{flex:1 1 auto;min-width:0" in ui.CSS
    assert ".row-chip{display:inline-block;max-width:100%;height:28px" in ui.CSS
    ranks = (APP / "street_ranks.py").read_text()
    assert "class='heat-chip'" in ranks and "class='heat-list'" in ranks
    assert "class='row-chip'" in (APP / "ui.py").read_text()


def test_town_search_first_screen_and_source_detail_collapsed():
    app = (APP / "app.py").read_text()
    assert app.index('"Search a town"') < app.index("About these figures")
    assert 'st.expander("About these figures' in app
    assert "<bdi>{HEADLINE}</bdi>" in app
    # Headline/date/source stay visible above the expander.
    assert app.index("Data as of {NEWEST}") < app.index("About these figures")


def test_rent_beside_yield_or_absent_stated():
    app = (APP / "app.py").read_text()
    assert "rent {pr.money(row['other_price'], True)} a month" in app
    assert "monthly rent not published for this place" in app
