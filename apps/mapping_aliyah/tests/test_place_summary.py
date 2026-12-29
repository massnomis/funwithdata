import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mapdata  # noqa: E402

SUMMARY = re.compile(
    r"^\*\*.+\*\* \u2014 Founded: .* \u00b7 .*Population: .*"
    r" \u00b7 Socioeconomic cluster: "
)


def _summaries(at):
    return [m.value for m in at.markdown if SUMMARY.search(m.value)]


@pytest.mark.skipif(not mapdata.DATA.exists(), reason="data not built")
def test_one_search_match_shows_key_facts_before_place_details():
    from streamlit.testing.v1 import AppTest

    df = mapdata.frame(mapdata.load())
    match = df[mapdata.matches_name(df, "Rehovot")]
    if len(match) != 1:
        pytest.skip("Rehovot is no longer a single search match")
    row = match.iloc[0]
    if not row["founded_by"] or mapdata._blank(row["population"]):
        pytest.skip("Rehovot founder/population no longer recorded")

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    search = next(t for t in at.text_input if t.label == "Find a place")
    search.set_value("Rehovot").run()
    assert not at.exception

    summaries = _summaries(at)
    assert len(summaries) == 1, summaries
    summary = summaries[0]
    assert summary.startswith("**Rehovot**")
    assert f"Founded: {row['founded_text']}" in summary
    assert f"Founded by: {row['founded_by']}" in summary
    assert f"Population: {int(row['population']):,}" in summary
    if not mapdata._blank(row["socio_cluster"]):
        assert f"Socioeconomic cluster: {int(row['socio_cluster'])} of 10" in summary

    # The summary sits above the map; the full place-details card below
    # the map is a later markdown element with the same bold name.
    values = [m.value for m in at.markdown]
    detail = [i for i, v in enumerate(values) if v.startswith("**Rehovot** \u2014 ")
              and "Founded:" not in v]
    assert detail, values
    assert values.index(summary) < detail[0]


@pytest.mark.skipif(not mapdata.DATA.exists(), reason="data not built")
def test_no_summary_without_a_single_search_match():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    assert _summaries(at) == []

    search = next(t for t in at.text_input if t.label == "Find a place")
    search.set_value("Qiryat").run()  # many places match
    assert not at.exception
    assert _summaries(at) == []

    search.set_value("zzzzqq-no-such-place").run()
    assert not at.exception
    assert _summaries(at) == []
