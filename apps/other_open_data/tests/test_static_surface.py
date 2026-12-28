"""other_open_data: trust strip, about-this-data and the static agent/no-JS surface."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def test_static_serving_enabled_for_static_files():
    cfg = _read(".streamlit/config.toml")
    assert "enableStaticServing = true" in cfg
    assert (ROOT / "static" / "llms.txt").is_file()
    assert (ROOT / "static" / "nojs.html").is_file()


def test_app_has_trust_strip_and_about_this_data():
    app = _read("app.py")
    for field in ("**Source:**", "**Data as of:**", "**Coverage:**", "**Caveat:**"):
        assert field in app
    assert "def trust_strip()" in app
    assert app.count("trust_strip()") >= 2  # defined and rendered in the shell
    for field in ("**Source:**", "**Vintage:**", "**Unit:**", "**Licences:**",
                  "**Caveats:**", "**Citation:**", "**What this can't tell you:**"):
        assert field in app
    assert "/app/static/llms.txt" in app
    assert "/app/static/nojs.html" in app


def test_llms_txt_is_honest_and_attributed():
    text = _read("static/llms.txt")
    assert text.startswith("# Other")
    for needle in ("Reuse and attribution", "Polite use", "no licence field",
                   "not authoritative", "other.ziondata.link"):
        assert needle in text
    assert "Free for all" not in text


def test_nojs_page_has_headline_example_and_no_script():
    html = _read("static/nojs.html")
    assert "<h1>" in html and "Example:" in html
    assert "Caveat:" in html
    assert "<script" not in html.lower()
