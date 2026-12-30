"""Static town-profile export for the ziondata MCP (no network)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import export_town_profiles as export  # noqa: E402


def test_export_shape_and_guardrails():
    payload = export.build()
    towns = payload["towns"]
    assert payload["meta"]["count"] == len(towns) > 1000
    assert payload["meta"]["sources"]
    tlv = [t for t in towns if t.get("cbs_code") == 5000]
    assert len(tlv) == 1
    assert tlv[0]["founded"] == 1909
    assert tlv[0]["population"] > 0
    assert "census_2022" in tlv[0]
    text = json.dumps(payload, ensure_ascii=False)
    for banned in ('"religion"', '"movement"', '"colour"', '"geometry"',
                   '"coordinates"'):
        assert banned not in text, banned
