"""B6 property adapter: paging honesty, stale/partial rejection, shadow diff."""

import logging
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from shared import property as prop

NOW = datetime(2026, 12, 28, 9, 40, tzinfo=UTC)
CRAWL = datetime(2026, 12, 8, 9, 59, tzinfo=UTC)


@pytest.fixture(autouse=True)
def _reset():
    prop._reset_state()
    yield
    prop._reset_state()


def _row(place_id=472, kind="settlement", name="אבו גוש", price=None):
    return {
        "kind": kind,
        "id": place_id,
        "name": name,
        "settlement_id": place_id if kind == "settlement" else 5000,
        "settlement_name": name if kind == "settlement" else "תל אביב -יפו",
        "lat": 31.8,
        "lon": 35.1,
        "price": price,
        "price_as_of": None,
        "change_pct": None,
        "yield": None,
        "price_increase": None,
        "country_price": 2130500.0,
        "vs_country": None,
        "label": name,
    }


def _payload(rows, status="fresh", matched=None, truncated=False, source_time=CRAWL):
    return {
        "data": rows,
        "meta": {
            "status": status,
            "source": "nadlan.gov.il summary aggregates (via nadlan app crawl)",
            "source_time": source_time.isoformat(),
            "fetched_at": NOW.isoformat(),
            "published_at": NOW.isoformat(),
            "reason": None if status == "fresh" else "capped",
            "coverage": {
                "returned": len(rows),
                "matched": len(rows) if matched is None else matched,
                "priced": sum(1 for r in rows if r.get("price") is not None),
                "truncated": truncated,
            },
        },
    }


class FakeClient:
    def __init__(self, payload=None, exc=None):
        self.payload = payload
        self.exc = exc
        self.calls = []

    def get(self, path, params=None, **kwargs):
        self.calls.append((path, params, kwargs))
        if self.exc is not None:
            raise self.exc
        payload = self.payload(path, params) if callable(self.payload) else self.payload
        return SimpleNamespace(
            payload=payload,
            meta=payload.get("meta", {}),
            data=payload.get("data"),
            from_cache=False,
        )


def test_source_mode_defaults_to_file_and_rejects_unknown():
    assert prop.source_mode({}) == "file"
    assert prop.source_mode({"ZIONDATA_PROPERTY_SOURCE": "shadow"}) == "shadow"
    assert prop.source_mode({"ZIONDATA_PROPERTY_SOURCE": " CORE "}) == "core"
    assert prop.source_mode({"ZIONDATA_PROPERTY_SOURCE": "banana"}) == "file"


def test_summaries_page_validates():
    client = FakeClient(_payload([_row(), _row(5000, name="תל אביב -יפו", price=3531200.0)]))
    page = prop.fetch_summaries(client=client, now=NOW)
    assert page.matched == 2 and page.priced == 1
    assert page.source_time == CRAWL
    path, params, _ = client.calls[0]
    assert path == "/v1/property/summaries" and params["kind"] == "settlement"


@pytest.mark.parametrize("status", ["stale", "failed", "partial"])
def test_bad_meta_is_rejected(status):
    client = FakeClient(_payload([_row()], status=status, truncated=status == "partial"))
    with pytest.raises(prop.PropertyValidationError) as err:
        prop.fetch_summaries(client=client, now=NOW)
    assert err.value.status == status


def test_regressed_and_ancient_source_time_is_rejected():
    with pytest.raises(prop.PropertyValidationError, match="regresses"):
        prop.fetch_summaries(
            client=FakeClient(_payload([_row()])), now=NOW, not_before="2026-12-20"
        )
    prop._reset_state()
    old = NOW - timedelta(days=200)
    with pytest.raises(prop.PropertyValidationError, match="days old"):
        prop.fetch_summaries(client=FakeClient(_payload([_row()], source_time=old)), now=NOW)


def test_fetch_all_pages_through_partial_pages():
    all_rows = [_row(i, price=1000000.0 if i % 2 else None) for i in range(1, 1201)]

    def page(path, params):
        offset, limit = params["offset"], params["limit"]
        chunk = all_rows[offset : offset + limit]
        partial = offset + len(chunk) < len(all_rows)
        payload = _payload(
            chunk,
            status="partial" if partial else "fresh",
            matched=len(all_rows),
            truncated=partial,
        )
        payload["meta"]["coverage"]["priced"] = 600
        return payload

    client = FakeClient(page)
    result = prop.fetch_all_summaries(client=client, now=NOW)
    assert len(result.rows) == 1200 and result.priced == 600
    assert len(client.calls) == 3
    # TTL cache: no second fetch
    again = prop.fetch_all_summaries(client=FakeClient(exc=AssertionError("cached")), now=NOW)
    assert len(again.rows) == 1200


def test_fetch_all_rejects_incomplete_set():
    def page(path, params):
        chunk = [_row(1)] if params["offset"] == 0 else []
        return _payload(chunk, status="partial", matched=357, truncated=True)

    with pytest.raises(prop.PropertyValidationError, match="incomplete"):
        prop.fetch_all_summaries(client=FakeClient(page), now=NOW)


def test_search_places_shape_and_settlement_first():
    def page(path, params):
        if params["kind"] == "settlement":
            return _payload([_row(5000, name="תל אביב -יפו")])
        return _payload([_row(99, kind="neighborhood", name="לב העיר")])

    results = prop.search_places("תל", 20, client=FakeClient(page), now=NOW)
    assert [r["kind"] for r in results] == ["settlement", "neighborhood"]
    assert results[0] == {
        "kind": "settlement",
        "id": 5000,
        "name": "תל אביב -יפו",
        "town_code": 5000,
        "town": "תל אביב -יפו",
        "lat": 31.8,
        "lon": 35.1,
    }
    assert results[1]["town_code"] == 5000


def test_search_empty_partial_falls_back_by_raising():
    # Core marks an empty search partial/matched=0; rejecting it lets the
    # SQLite fallback return the same empty answer visitors see today.
    def page(path, params):
        return _payload([], status="partial", matched=0, truncated=False)

    with pytest.raises(prop.PropertyValidationError):
        prop.search_places("zzz", 20, client=FakeClient(page), now=NOW)


def test_series_validates_rows():
    payload = _payload([])
    payload["data"] = [
        {
            "year": 2026,
            "month": 1,
            "date": "2026-01-01",
            "price": 3000000.0,
            "country_price": 2100000.0,
        }
    ]
    series = prop.fetch_series("settlement", 472, client=FakeClient(payload), now=NOW)
    assert series.rows[0]["price"] == 3000000.0
    payload["data"] = [
        {"year": 2026, "month": 13, "date": "x", "price": None, "country_price": None}
    ]
    prop._reset_state()
    with pytest.raises(prop.PropertyValidationError, match="bad month"):
        prop.fetch_series("settlement", 472, client=FakeClient(payload), now=NOW)


def test_shadow_compare_summaries_reports_the_gap(caplog):
    towns = [{"code": 472, "ppm": 23907}, {"code": 9999, "ppm": 10000}]
    client = FakeClient(_payload([_row(), _row(5000, price=3531200.0)]))
    with caplog.at_level(logging.INFO, logger="shared.property"):
        diff = prop.shadow_compare_summaries(
            towns, {"deals_through": "2026-09-17"}, client=client, now=NOW, environ={}
        )
    assert diff["file_towns"] == 2 and diff["core_settlements"] == 2
    assert diff["code_overlap"] == 1 and diff["file_only"] == 1 and diff["core_only"] == 1
    assert diff["core_priced"] == 1
    assert any("property shadow:" in r.message for r in caplog.records)


def test_shadow_never_raises(caplog):
    client = FakeClient(exc=ConnectionError("down"))
    with caplog.at_level(logging.INFO, logger="shared.property"):
        assert prop.shadow_compare_summaries([], {}, client=client, now=NOW, environ={}) is None
        prop.shadow_compare_search("secret query", [], client=client, now=NOW, environ={})
    assert not any("secret query" in r.message for r in caplog.records)
