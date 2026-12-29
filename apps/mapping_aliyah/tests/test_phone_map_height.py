"""Phone map height: the Streamlit frame must shrink with the chart.

Measured live at 390px (2026-12-29): the deck chart rendered 320px
tall inside a 620px stFullScreenFrame, leaving a ~300px dead black
gap under the map before the outline caption. The phone CSS must
size the frame as well as the chart.
"""
import pathlib
import re

APP = pathlib.Path(__file__).resolve().parents[1] / "app.py"


def _phone_css() -> str:
    src = APP.read_text(encoding="utf-8")
    match = re.search(r"@media \(max-width: 640px\) \{(.*?)\n\}", src, re.S)
    assert match, "phone media query not found in app.py"
    return match.group(1)


def test_phone_chart_height_rule_present():
    assert '[data-testid="stDeckGlJsonChart"]' in _phone_css()


def test_phone_frame_shrinks_with_chart():
    css = _phone_css()
    assert '[data-testid="stFullScreenFrame"]:has(> [data-testid="stDeckGlJsonChart"])' in css
    assert '[data-testid="stElementContainer"]:has(> [data-testid="stFullScreenFrame"]' in css
    frame_rule = css.split("stFullScreenFrame", 1)[1]
    assert "height: 70vw !important" in frame_rule
    assert "min-height: 320px" in frame_rule
    assert "max-height: 520px" in frame_rule
    assert "flex: 0 0 auto !important" in frame_rule
