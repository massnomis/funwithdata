import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nadlan import NadlanError, fetch_deals, parse_deals  # noqa: E402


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
    """Returns the queued responses in order and records each request."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    def post(self, url, **kwargs):
        self.calls.append(kwargs)
        return self.responses.pop(0)


def test_fetch_returns_the_deal_list():
    deals = [{"STREET": "דיזנגוף", "DEALAMOUNT": "1,500,000"}]
    session = FakeSession(FakeResponse(body={"AllResults": deals}))
    assert fetch_deals("65210050", session=session) == deals
    sent = session.calls[0]["json"]
    assert sent["ObjectID"] == "65210050" and sent["CurrentLavel"] == 3
    assert session.calls[0]["allow_redirects"] is False


def test_a_redirect_is_reported_and_not_retried():
    session = FakeSession(FakeResponse(status=302))
    with pytest.raises(NadlanError, match="302") as info:
        fetch_deals("1", session=session, pause_s=0)
    assert info.value.transient is False
    assert len(session.calls) == 1


def test_server_errors_are_retried_then_succeed():
    session = FakeSession(
        FakeResponse(status=503),
        FakeResponse(status=500),
        FakeResponse(body={"AllResults": []}),
    )
    assert fetch_deals("1", session=session, pause_s=0) == []
    assert len(session.calls) == 3


def test_non_json_and_missing_list_are_errors():
    with pytest.raises(NadlanError, match="JSON"):
        fetch_deals("1", session=FakeSession(FakeResponse(json_error=True)), pause_s=0)
    with pytest.raises(NadlanError, match="no deal list"):
        fetch_deals("1", session=FakeSession(FakeResponse(body={"x": 1})), pause_s=0)


def test_blank_id_is_refused_without_a_request():
    session = FakeSession()
    with pytest.raises(NadlanError, match="No neighbourhood ID"):
        fetch_deals("  ", session=session)
    assert session.calls == []


def test_parse_cleans_prices_and_drops_unusable_rows():
    records = [
        {"STREET": " דיזנגוף ", "DEALAMOUNT": "1,250,000", "DEALDATETIME": "2024-03-01T00:00:00"},
        {"STREET": "", "DEALAMOUNT": "900,000", "DEALDATETIME": "2024-02-01T00:00:00"},
        {"STREET": "בן יהודה", "DEALAMOUNT": "n/a", "DEALDATETIME": "2024-01-01T00:00:00"},
        {"STREET": "ארלוזרוב", "DEALAMOUNT": "2,000,000", "DEALDATETIME": "2023-05-01T00:00:00"},
    ]
    deals = parse_deals(records)
    assert list(deals["street"]) == ["דיזנגוף", "ארלוזרוב"]
    assert list(deals["price"]) == [1_250_000, 2_000_000]
    assert str(deals["price"].dtype) == "int64"


def test_parse_copes_with_missing_columns_and_no_records():
    assert parse_deals([]).empty
    assert list(parse_deals([]).columns) == ["street", "price", "date"]
    assert parse_deals([{"STREET": "x"}]).empty
