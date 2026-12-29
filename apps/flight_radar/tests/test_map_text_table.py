"""Live map text alternative: same listed flights, reachable without the canvas.

app.py is a Streamlit script (not importable here), so the pure helper
is extracted by AST and run for real, plus source checks on the wiring.
"""

import ast
from pathlib import Path

import pandas as pd

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"
APP = APP_PATH.read_text(encoding="utf-8")


def _helper():
    tree = ast.parse(APP)
    node = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "map_text_rows"
    )
    namespace = {"pd": pd}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(APP_PATH), "exec"), namespace)
    return namespace["map_text_rows"]


def _listed():
    return pd.DataFrame(
        [
            {"flight": "DLH123", "Airline": "Lufthansa", "Route": "FRA → TLV",
             "alt_text": "35,000 ft", "gs_text": "450 kt", "Last seen": "12 s ago",
             "Source": "adsb.lol", "is_il": False},
            {"flight": "ELY001", "Airline": "El Al", "Route": "TLV → JFK",
             "alt_text": "on ground", "gs_text": "0 kt", "Last seen": "snapshot 08:40",
             "Source": "OpenSky Network snapshot", "is_il": True},
        ]
    )


def test_rows_carry_callsign_route_altitude_speed_age_source():
    rows = _helper()(_listed())
    assert list(rows.columns) == [
        "Flight", "Airline", "Route", "Altitude", "Speed", "Position age", "Source",
    ]
    # Israeli flights first, whatever the map order was.
    assert list(rows["Flight"]) == ["ELY001", "DLH123"]
    assert rows.iloc[0]["Route"] == "TLV → JFK"
    assert rows.iloc[0]["Position age"] == "snapshot 08:40"
    assert rows.iloc[1]["Altitude"] == "35,000 ft"


def test_empty_listing_is_empty_table_not_a_crash():
    rows = _helper()(pd.DataFrame())
    assert rows.empty
    assert "Flight" in rows.columns and "Position age" in rows.columns


def test_map_tab_wires_the_text_alternative_with_pause_hint():
    assert "Flights on this map as text (no map needed)" in APP
    assert "map_text_rows(listed)" in APP
    assert "Pause updates above to stop this list refreshing" in APP
