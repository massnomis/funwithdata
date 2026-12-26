"""Paged list reads: rows that are not JSON objects are dropped, not passed on."""

from api_client import StrideClient


def test_non_object_rows_are_dropped(monkeypatch):
    client = StrideClient()
    pages = [[{"id": 1}, "junk", None, {"id": 2}]]
    monkeypatch.setattr(client, "get", lambda endpoint, params, **kw: pages.pop(0) if pages else [])
    assert client.list_all("gtfs_routes/list", page_size=4) == [{"id": 1}, {"id": 2}]


def test_pages_until_a_short_page(monkeypatch):
    client = StrideClient()
    pages = [[{"n": i} for i in range(3)], [{"n": 3}]]
    monkeypatch.setattr(client, "get", lambda endpoint, params, **kw: pages.pop(0) if pages else [])
    assert [r["n"] for r in client.list_all("x/list", page_size=3)] == [0, 1, 2, 3]
