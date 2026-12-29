"""First-screen order: map sooner on a phone, honesty kept.

Source-level checks (app.py is a Streamlit script, not importable here):
the share/save widget must render after the live view, and the coverage
line under the trust strip must not repeat what the trust strip already
states while keeping its unique missing-aircraft fact.
"""

from pathlib import Path

APP = (Path(__file__).resolve().parents[1] / "app.py").read_text(encoding="utf-8")


def test_share_widget_renders_below_live_view():
    live_call = APP.index("    refreshing(\n")
    share = APP.index("Share or save this view")
    assert share > live_call


def test_url_state_sync_still_before_live_view():
    sync = APP.index("st.query_params[_key] = _value")
    live_call = APP.index("    refreshing(\n")
    assert sync < live_call


def test_coverage_line_not_duplicated_but_missing_fact_kept():
    assert "The worldwide layer is the whole OpenSky snapshot, every 15 minutes. Missing" not in APP
    assert "Missing: aircraft with no ADS-B" in APP
    assert "trust.trust_strip_html(" in APP
