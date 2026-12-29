import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mapdata  # noqa: E402


def _captions(at):
    return " ".join(c.value for c in at.caption)


@pytest.mark.skipif(not mapdata.DATA.exists(), reason="data not built")
def test_showing_count_covers_whole_map_by_default():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    total = len(mapdata.frame(mapdata.load()))
    assert f"Showing {total:,} of {total:,} places" in _captions(at)


@pytest.mark.skipif(not mapdata.DATA.exists(), reason="data not built")
def test_showing_count_narrows_with_year_slider_and_search():
    from streamlit.testing.v1 import AppTest

    total = len(mapdata.frame(mapdata.load()))
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    slider = next(s for s in at.slider if s.label == "Founded between")
    slider.set_value((1950, 1960)).run()
    assert not at.exception
    m = re.search(r"Showing ([\d,]+) of ([\d,]+) places", _captions(at))
    assert m, _captions(at)
    shown_n = int(m.group(1).replace(",", ""))
    assert int(m.group(2).replace(",", "")) == total
    assert 0 < shown_n < total

    search = next(t for t in at.text_input if t.label == "Find a place")
    search.set_value("zzzzqq-no-such-place").run()
    assert not at.exception
    infos = " ".join(i.value for i in at.info)
    assert f"Showing 0 of {total:,} places." in infos
    assert "No place matches" in infos
