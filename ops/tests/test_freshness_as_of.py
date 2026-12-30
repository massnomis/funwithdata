"""Operations freshness contract: as-of wording, no invented threshold."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ops import status_text as st  # noqa: E402


def test_as_of_unknown_without_age_or_threshold():
    assert st.freshness_as_of(None, 3600) == "Freshness unknown"
    assert st.freshness_as_of(10, None) == "Freshness unknown"
    assert st.freshness_as_of(-5, 3600) == "Freshness unknown"


def test_as_of_fresh_and_stale_only_with_confirmed_threshold():
    assert st.freshness_as_of(60, 3600).startswith("Fresh")
    assert st.freshness_as_of(7200, 3600).startswith("Stale")


def test_as_of_hebrew():
    assert st.freshness_as_of(None, None, lang="he") != st.freshness_as_of(None, None)
    assert "3600" not in st.freshness_as_of(60, 3600, lang="he")
