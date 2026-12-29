"""Static first-screen shell + on-demand vehicle table (front end / perf)."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pandas as pd
import site_polish

APP = Path(__file__).resolve().parents[1] / "app.py"
LIVE = Path(__file__).resolve().parents[1] / "modes" / "live_traffic.py"


def _shell_text() -> str:
    tree = ast.parse(APP.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "SHELL_TEXT" for t in node.targets
        ):
            return ast.literal_eval(node.value)
    raise AssertionError("SHELL_TEXT not defined in app.py")


def test_shell_names_offer_source_freshness_and_main_version():
    text = _shell_text()
    for needle in (
        "Israel's transit, live",
        "look up a line's route, stops and timetable",
        "plan a trip",
        "Live positions run a minute or two behind",
        "updates automatically",
        "Open Bus Stride API by Hasadna",
        "Ministry of Transport GTFS",
        "Bus Map",
        "bus2.ziondata.link",
    ):
        assert needle in text, needle
    # A static shell cannot know today's figures or date; none may rot here.
    assert not re.search(r"\b20\d\d\b", text)


def test_app_passes_shell_and_page_carries_retry_and_noscript():
    source = APP.read_text(encoding="utf-8")
    assert "shell=SHELL_TEXT" in source
    preview = site_polish.Preview(
        title="Zion Transport \u00b7 Israel's transit, live",
        description="Where Israel's transit is right now.",
        url="https://bus.ziondata.link",
        shell=_shell_text(),
    )
    page = site_polish.inject(
        "<!doctype html><html><head><title>Streamlit</title></head>"
        '<body><div id="root"></div></body></html>',
        preview,
    )
    assert "ziondata-shell" in page
    assert "Open Bus Stride API by Hasadna" in page
    assert "try again" in page
    assert "<noscript>" in page


def test_vehicle_table_is_gated_behind_default_off_toggle():
    source = LIVE.read_text(encoding="utf-8")
    gate = source.index('st.toggle(\n            "Load the table"')
    assert 'key="live_table_show"' in source
    # The table is built and sent only after the gate, inside its else.
    assert gate < source.index("table = buses.sort_values")
    assert source.index("table = buses.sort_values") < source.index(
        "st.dataframe(\n                table,"
    )


def test_table_payload_the_gate_skips_is_material_at_339_rows():
    # Synthetic stand-in for the captured 339-vehicle table, same columns:
    # quantifies what each refresh cycle no longer sends by default.
    rows = [
        {
            "line_name": str(i % 60),
            "vehicle": 100000 + i,
            "speed": i % 70,
            "operator_text": "Operator",
            "service": "Bus",
            "to_text": "Destination / \u05d9\u05e2\u05d3",
            "age": "1 min ago",
        }
        for i in range(339)
    ]
    payload = pd.DataFrame(rows).to_json(orient="records").encode("utf-8")
    assert len(payload) > 30_000


def test_shell_banner_wording_matches_in_app_banner():
    # The pre-load shell and the in-app banner must say the same thing.
    text = _shell_text()
    assert "Bus Map is the main everyday version." in text
    assert (
        "This deeper explorer stays for lines, transfers, corridors and delays."
        in text
    )
    assert "bus2.ziondata.link" in text
    assert "newer main version" not in text
    assert "stays available for now" not in text
