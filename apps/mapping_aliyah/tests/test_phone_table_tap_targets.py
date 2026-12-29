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
    for column, width in (("Name", 128), ("Era", 104), ("Founded", 84)):
        assert f'"{column}": st.column_config.TextColumn(width={width})' in APP
    # 128 + 104 + 84 = 316px of columns, inside a 390px phone viewport.
    assert 128 + 104 + 84 < 390


def test_tap_targets_and_filters_word_label():
    assert '[data-testid="stSidebarCollapsedControl"]::after' in APP
    assert 'content:"Filters"' in APP
    assert APP.count("min-height:44px") >= 5
    assert '[data-testid="stTooltipIcon"]' in APP
