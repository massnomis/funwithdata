"""other_open_data: CSV downloads only where the licence is clear; shareable ?tab= URL state."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP = (ROOT / "app.py").read_text(encoding="utf-8")


def test_every_download_passes_a_licence_and_unclear_ones_get_a_label():
    assert "def licence_clear(licence)" in APP
    assert "def download_csv(df, name, licence)" in APP
    # no two-argument legacy calls left behind
    calls = [m.group(1) for m in re.finditer(r"download_csv\(([^()]*)\)", APP)
             if "def " not in m.group(0)]
    bad = [c for c in calls if c.count(",") < 2]
    assert not bad, bad
    assert "No CSV download" in APP and "licence not clear" in APP
    # per-dataset / to-be-confirmed licences are not in the clear list
    block = APP.split("CLEAR_LICENCE_FRAGMENTS = (", 1)[1].split(")", 1)[0]
    for unclear in ("per-dataset", "confirm", "no named", "unofficial", "NGO-run"):
        assert unclear not in block
    # clear sources keep their download
    for clear in ("CC BY 4.0 data", "official statistics; credit CBS", "official; credit BOI"):
        assert clear in block


def test_csv_only_download_button_is_gated_by_licence_clear():
    body = APP.split("def download_csv(df, name, licence):", 1)[1].split("\ndef ", 1)[0]
    gated = body.index("licence_clear(licence)")
    button = body.index("st.download_button")
    assert gated < button


def test_view_state_is_in_the_url():
    assert 'qp = st.query_params' in APP
    assert 'qp.get("tab")' in APP
    assert 'qp["tab"] = tab_id' in APP
    assert "index=labels.index(start)" in APP
