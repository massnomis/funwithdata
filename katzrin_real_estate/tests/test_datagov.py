import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import datagov  # noqa: E402


class FakeResponse:
    def __init__(self, status=200, body=None, json_error=False):
        self.status_code = status
        self._body = body
        self._json_error = json_error

    def json(self):
        if self._json_error:
            raise ValueError("not json")
        return self._body


class FakeSession:
    """Serves pages of records, like the CKAN datastore does."""

    def __init__(self, all_records, status=200):
        self.all_records = all_records
        self.status = status
        self.calls = []

    def get(self, url, params=None, timeout=None):
        self.calls.append(dict(params))
        if self.status != 200:
            return FakeResponse(status=self.status)
        offset, limit = params["offset"], params["limit"]
        page = self.all_records[offset : offset + limit]
        return FakeResponse(
            body={
                "success": True,
                "result": {"records": page, "total": len(self.all_records)},
            }
        )


def test_pages_until_every_record_is_read():
    records = [{"_id": i, "_full_text": "x", "town": "קצרין"} for i in range(1_234)]
    session = FakeSession(records)
    frame = datagov.fetch_records("rid", "קצרין", session=session)
    assert len(frame) == 1_234
    assert "_full_text" not in frame.columns
    assert [c["offset"] for c in session.calls] == [0, 500, 1000]


def test_max_records_caps_the_result():
    records = [{"_id": i} for i in range(1_000)]
    frame = datagov.fetch_records("rid", "q", max_records=120, session=FakeSession(records))
    assert len(frame) == 120


def test_http_error_is_reported_with_the_status():
    with pytest.raises(datagov.DataGovError, match="HTTP 404"):
        datagov.fetch_records("bad", "q", session=FakeSession([], status=404))


def test_missing_resource_id_is_rejected_before_any_request():
    session = FakeSession([])
    with pytest.raises(datagov.DataGovError):
        datagov.fetch_records("  ", "q", session=session)
    assert session.calls == []


def test_refused_query_shows_the_api_message():
    class Refused(FakeSession):
        def get(self, url, params=None, timeout=None):
            return FakeResponse(body={"success": False, "error": {"message": "no such field"}})

    with pytest.raises(datagov.DataGovError, match="no such field"):
        datagov.fetch_records("rid", "q", session=Refused([]))
