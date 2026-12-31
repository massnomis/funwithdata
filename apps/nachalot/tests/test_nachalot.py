import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = json.loads((ROOT / "data.json").read_text(encoding="utf-8"))
HTML = (ROOT / "index.html").read_text(encoding="utf-8")


def test_data_shape():
    assert DATA["meta"]["as_of"]
    assert len(DATA["business_types"]) >= 15
    assert len(DATA["comps"]) >= 20
    assert len(DATA["moshavim"]) >= 10
    for comp in DATA["comps"]:
        assert comp["price_ils"] > 0
        assert comp["price_kind"] in ("ask", "close")


def test_no_personal_content():
    blob = json.dumps(DATA, ensure_ascii=False) + HTML
    for banned in ("Samuel", "Leah", "שמואל", "לאה סייף", "facebook.com/groups"):
        assert banned not in blob
    assert not re.search(r"\b05\d[-\s]?\d{3}[-\s]?\d{4}\b", blob)


def test_calculator_sliders_present():
    for key in ("price", "fam", "gift", "loan", "mort", "rate", "income", "rent"):
        assert f"'{key}'" in HTML
    assert "Green" in HTML and "Amber" in HTML and "Red" in HTML


def test_server_files_exist():
    for name in ("server.py", "index.html", "data.json", "robots.txt", "sitemap.xml"):
        assert (ROOT / name).exists()
