"""The preview must be installed at server start, not on first session."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
sys.path.insert(0, str(ROOT))

import preview  # noqa: E402
import site_polish  # noqa: E402


def test_preview_carries_shell_and_title():
    assert preview.PREVIEW.title == "Mapping Aliyah"
    assert preview.PREVIEW.shell == preview.SHELL_TEXT
    assert "ziondata-shell" in site_polish.inject(
        '<html><head><title>Streamlit</title></head>'
        '<body><div id="root"></div></body></html>',
        preview.PREVIEW,
    )


def test_serve_installs_preview_before_streamlit_starts():
    source = (ROOT / "serve.py").read_text(encoding="utf-8")
    assert source.index("install_preview(preview.PREVIEW)") < source.index("stcli.main()")


def test_unit_starts_through_serve_py():
    unit = (REPO / "ops" / "systemd" / "ziondata-mapping-aliyah.service").read_text(
        encoding="utf-8"
    )
    assert "apps/mapping_aliyah/serve.py" in unit
    assert "--server.port 8740" in unit


def test_app_applies_the_shared_preview():
    source = (ROOT / "app.py").read_text(encoding="utf-8")
    assert "site_polish.apply(preview.PREVIEW)" in source
