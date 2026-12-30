"""Tax Authority valuation: the node maths tests, plus page wiring and labels."""

import shutil
import subprocess
from pathlib import Path

import pytest

SITE = Path(__file__).resolve().parents[1]
APP = (SITE / "assets" / "app.js").read_text(encoding="utf-8")
INDEX = (SITE / "index.html").read_text(encoding="utf-8")


def test_core_maths_in_node():
    node = shutil.which("node")
    if not node:
        pytest.skip("node not available")
    out = subprocess.run(
        [node, "--test", str(SITE / "tests" / "valuation_core.test.js")],
        capture_output=True, text=True, timeout=60,
    )
    assert out.returncode == 0, out.stdout + out.stderr


def test_page_is_wired_and_labelled():
    assert "assets/valuation-core.js?v=" in INDEX
    assert 'path: "data/valuation.json"' in APP  # lazy, estimate route only
    assert 'gatedRoute(seq, ["valuation"]' in APP
    assert "not an appraisal" in APP and "לא שמאות" in APP
    assert "Tax Authority via nadlan.gov.il" in APP
