import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import deals  # noqa: E402


def record(**overrides):
    base = {
        "_id": 1,
        "dealdatetime": "2021-03-04T00:00:00",
        "dealamount": "2,950,000",
        "street": "דיזנגוף ",
        "dealnaturedescription": "דירה בבית קומות",
        "dealnature": "47.00",
        "floorno": "חמישית",
        "buildingyear": "1930",
    }
    base.update(overrides)
    return base


class FakeSession:
    """Serves the datastore's pages, with the same paging and status rules."""

    def __init__(self, records, *, status=200, success=True):
        self.records = records
        self.status = status
        self.success = success
        self.calls = []

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls.append(params)
        offset, limit = params["offset"], params["limit"]
        body = {
            "success": self.success,
            "result": {
                "total": len(self.records),
                "records": self.records[offset : offset + limit],
            },
        }
        return SimpleNamespace(status_code=self.status, json=lambda: body)


def test_fetch_pages_through_every_record_with_a_stable_sort():
    rows = [record(_id=i) for i in range(12)]
    session = FakeSession(rows)
    got = deals.fetch_city_deals(session=session, page_size=5)
    assert len(got) == 12
    assert all(call["sort"] == "_id asc" for call in session.calls)
    assert all(call["resource_id"] == deals.RESOURCE_ID for call in session.calls)


def test_fetch_filters_on_the_exact_city_spelling():
    session = FakeSession([record()])
    deals.fetch_city_deals(session=session)
    assert '"city_name": "תל אביב -יפו"' in session.calls[0]["filters"]


def test_fetch_reports_http_errors_and_failed_queries():
    with pytest.raises(deals.DealsError, match="HTTP 503"):
        deals.fetch_city_deals(session=FakeSession([], status=503))
    with pytest.raises(deals.DealsError, match="error"):
        deals.fetch_city_deals(session=FakeSession([], success=False))


def test_fetch_reports_network_errors():
    class Broken:
        def get(self, *a, **k):
            raise requests.ConnectionError("no route")

    with pytest.raises(deals.DealsError, match="Could not reach"):
        deals.fetch_city_deals(session=Broken())


def test_parse_tidies_money_area_kind_and_street():
    [row] = deals.parse_deals([record()]).to_dict("records")
    assert row["price"] == 2_950_000
    assert row["street"] == "דיזנגוף"
    assert row["kind"] == "Apartment in a block"
    assert row["area_m2"] == 47.0
    assert row["floor"] == "חמישית"
    assert row["building_year"] == 1930


def test_parse_drops_rows_without_a_price_street_or_date():
    rows = [
        record(),
        record(dealamount=""),
        record(dealamount="0"),
        record(street="  "),
        record(dealdatetime=None),
    ]
    assert len(deals.parse_deals(rows)) == 1


def test_parse_marks_missing_kind_and_keeps_unknown_kinds():
    frame = deals.parse_deals(
        [record(dealnaturedescription=None), record(dealnaturedescription="מגרש")]
    )
    assert set(frame["kind"]) == {"Not stated", "מגרש"}


def test_parse_sorts_newest_first_and_handles_no_records():
    frame = deals.parse_deals([record(dealdatetime="2019-01-01T00:00:00"), record()])
    assert frame["date"].is_monotonic_decreasing
    assert deals.parse_deals([]).empty
    assert list(deals.parse_deals([]).columns) == deals.COLUMNS


def test_missing_numbers_are_not_zero():
    [row] = deals.parse_deals([record(dealnature="", buildingyear="")]).to_dict("records")
    assert pd.isna(row["area_m2"])
    assert pd.isna(row["building_year"])
