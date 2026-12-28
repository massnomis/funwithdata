import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mapdata  # noqa: E402


def test_shortlist_keys_reads_a_shared_link_and_drops_unknowns():
    valid = {"a", "b", "c", "d"}
    assert mapdata.shortlist_keys(None, valid) == []
    assert mapdata.shortlist_keys("", valid) == []
    assert mapdata.shortlist_keys("b,a", valid) == ["b", "a"]
    assert mapdata.shortlist_keys("a,zzz,a", valid) == ["a"]
    assert mapdata.shortlist_keys("a;b", valid) == ["a", "b"]
    assert mapdata.shortlist_keys("a,b,c,d", valid) == ["a", "b", "c"]  # never more than 3


def test_shortlist_param_roundtrips_and_is_capped():
    assert mapdata.shortlist_param(["x", "y", ""]) == "x,y"
    assert mapdata.shortlist_param(["a", "b", "c", "d"]) == "a,b,c"
    assert mapdata.shortlist_param([]) == ""
    assert mapdata.shortlist_param(["a", "a"]) == "a"
    assert mapdata.shortlist_keys(mapdata.shortlist_param(["a", "b"]), {"a", "b"}) == ["a", "b"]


@pytest.mark.skipif(not mapdata.DATA.exists(), reason="data not built")
def test_compare_table_is_plain_side_by_side_with_dashes_not_zeroes():
    df = mapdata.frame(mapdata.load())
    index = {str(r["key"]): r for _, r in df.iterrows()}
    assert mapdata.compare_table(index, []) == []
    assert mapdata.compare_table(index, ["no-such-key"]) == []
    first = str(df["key"].iloc[0])
    rows = mapdata.compare_table(index, [first])
    assert rows and all(len(r) == 2 for r in rows)
    # CBS's own published ranks sit as plain figures on the card; this compare
    # adds no score and no best/worst label of its own.
    assert not any("score" in r[0].lower() or "best" in r[0].lower() for r in rows)
    assert not any(r[0].startswith("Compare") for r in rows)
    # A place with some figures published and some not: the gap is a dash, never 0.
    partly = None
    for k in df["key"].astype(str).head(300):
        pair = mapdata.compare_table(index, [first, str(k)])
        if any(c == "\u2014" for r in pair for c in r[1:]):
            partly = pair
            break
    assert partly, "expected a partly published place to show a dash"
    assert all(len(r) == 3 for r in partly)
    assert all(cell for r in partly for cell in r)


@pytest.mark.skipif(not mapdata.DATA.exists(), reason="data not built")
def test_compare_tray_shortlist_url_and_print_view():
    from streamlit.testing.v1 import AppTest

    df = mapdata.frame(mapdata.load())
    keys = [str(k) for k in df["key"].head(2)]
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    tray = next(m for m in at.multiselect if m.label.startswith("Compare tray"))
    assert tray.max_selections == mapdata.COMPARE_MAX
    tray.select(keys[0]).run()
    tray = next(m for m in at.multiselect if m.label.startswith("Compare tray"))
    tray.select(keys[1]).run()
    assert not at.exception
    headers = [list(t.value.columns) for t in at.dataframe]
    assert any(len(h) == 3 and h[0] == "Measure" for h in headers), headers
    captions = " ".join(c.value for c in at.caption)
    assert "Source:" in captions and "Caveat:" in captions
    at.toggle[0].set_value(True).run()
    assert not at.exception
    assert any("print view" in m.value for m in at.markdown)
