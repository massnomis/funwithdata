"""Route backdrop alpha: Israeli solid, non-Israeli fainter, labelled.

Source-level check (app.py is a Streamlit script, not importable here):
the one meaning-carrying translucency on the civil map must stay, and
the legend must keep saying so.
"""

from pathlib import Path

APP = (Path(__file__).resolve().parents[1] / "app.py").read_text(encoding="utf-8")


def test_non_israeli_routes_are_fainter_backdrop_than_israeli():
    assert "[*GOLD_RGB, 255] if r.is_il else [150, 160, 190, 45]" in APP


def test_legend_labels_the_backdrop():
    assert "Israeli routes (solid)" in APP
    assert "Non-Israeli routes (fainter backdrop)" in APP
