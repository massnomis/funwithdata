from __future__ import annotations

import pytest
from app.bridge import data  # noqa: F401  (puts the stub on the path)
from app.logic.meat_search import PagedSearch


def _upstream(total, broken=()):
    """A search endpoint over `total` rows; `broken(limit, offset)` pages time out."""
    from osm_client import OSMError

    asked = []

    def search(term, *, limit, offset):
        asked.append((limit, offset))
        if any(rule(limit, offset) for rule in broken):
            raise OSMError("HTTP 504")
        items = list(range(offset, min(offset + limit, total)))
        return {"items": items, "has_more": offset + limit < total}

    return search, asked


def _paged(search, **kw):
    return PagedSearch(search, lambda term: [f"original {term}"], lambda: ("beef",), **kw)


def test_no_page_is_asked_for_past_the_end():
    search, asked = _upstream(40)
    paged = _paged(search)
    assert paged("beef") == list(range(40))
    assert asked == [(100, 0)] and paged.lost("beef") == 0


def test_a_large_page_that_times_out_is_read_in_small_ones():
    search, _ = _upstream(400, broken=[lambda limit, offset: limit == 100 and offset == 100])
    paged = _paged(search)
    assert paged("beef") == list(range(300))
    assert paged.lost("beef") == 0


def test_rows_that_cannot_be_read_are_counted_and_asked_for_again_later():
    now = [0.0]
    search, asked = _upstream(
        400, broken=[lambda limit, offset: offset >= 260 or (limit == 100 and offset == 200)]
    )
    paged = _paged(search, clock=lambda: now[0])
    assert paged("beef") == list(range(260))
    assert paged.lost("beef") == 40
    seen = len(asked)
    paged("beef")
    assert len(asked) == seen
    now[0] = 301
    paged("beef")
    assert len(asked) > seen


def test_a_first_page_that_fails_is_an_error():
    from osm_client import OSMError

    search, _ = _upstream(400, broken=[lambda limit, offset: offset == 0])
    with pytest.raises(OSMError):
        _paged(search)("beef")


def test_other_searches_go_to_the_data_layer():
    search, asked = _upstream(40)
    assert _paged(search)("milk") == ["original milk"] and asked == []
