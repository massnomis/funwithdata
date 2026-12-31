"""Phone table + tap targets: Era visible at 390px, controls ~44px.

Source-level pins (the rendered checks live in the audit evidence): the
"All places shown" table puts Era second with fixed narrow widths for the
first columns so Name + Era + Founded fit a 390px phone with no column
clipped, and the page CSS gives the collapsed Filters toggle (labelled in
words), help icons, inputs, buttons and expander headers ~44px targets.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP = (ROOT / "app.py").read_text()


def test_era_is_second_column_with_phone_widths():
    table_block = APP.split('"All places shown"')[1].split("st.dataframe(")[0]
    order = [table_block.index(f'"{c}"') for c in ("name", "era", "founded_text")]
    assert order == sorted(order), "Era must sit second, right after Name"
    for column, width in (("Name", 96), ("Era", 168), ("Founded", 72)):
        assert f'"{column}": st.column_config.TextColumn(width={width})' in APP
    # 96 + 168 + 72 = 336px of columns, inside a 390px phone viewport.
    assert 96 + 168 + 72 < 390


def test_tap_targets_and_filters_word_label():
    assert '[data-testid="stExpandSidebarButton"]::after' in APP
    assert 'content:"Filters"' in APP
    assert APP.count("min-height:44px") >= 5
    assert '[data-testid="stTooltipIcon"]' in APP


def test_inner_controls_are_real_tap_targets():
    # Measured live at 390px (2026-12-31 sweep, 1 pass / 39 fail): the
    # help wrapper was 44px but its button 16px, select Open 32x38,
    # multiselect Open 32x22, combobox inputs 38/28px, slider inputs
    # 16px tall, switch inputs 13px, tag remove buttons 15x7.
    assert '[data-testid="stTooltipIcon"] button' in APP
    assert '[data-testid="stSelectbox"] button[aria-label="Open"]' in APP
    assert '[data-testid="stMultiSelect"] button[aria-label="Clear all"]' in APP
    assert '[data-testid="stSelectbox"] input' in APP
    assert '[data-testid="stMultiSelect"] input' in APP
    assert '[data-testid="stSlider"] input[type="range"]' in APP
    assert '[data-testid="stCheckbox"] input[type="checkbox"]' in APP
    assert "stMultiSelectTagsContainer" in APP
    assert "min-width:28px; min-height:28px" in APP


def test_closed_sidebar_controls_are_not_reachable():
    # Streamlit translates a collapsed sidebar off-canvas but leaves its
    # controls focusable/enumerable at negative x; phone sweeps timed
    # out clicking Open/Clear all in a sidebar nobody had opened.
    assert '[data-testid="stSidebar"][data-collapsed="true"]' in APP
    assert "display:none !important" in APP
