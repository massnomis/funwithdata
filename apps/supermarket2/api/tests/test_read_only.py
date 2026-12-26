"""This app must never call the Open Israeli Supermarkets API: the Streamlit app owns the token and cache.

Search answers and cross-chain prices are read from the Streamlit app's cache folder instead."""

from __future__ import annotations

import pytest
from app.bridge import data, osm_client


def test_upstream_client_is_the_read_only_one():
    assert osm_client.OSMClient.__name__ == "ReadOnlyClient"


def test_creating_the_client_reads_no_token(monkeypatch):
    monkeypatch.delenv("OSM_API_TOKEN", raising=False)
    assert osm_client.OSMClient() is not None


def test_other_calls_are_refused_without_network(monkeypatch):
    import requests

    def no_network(*args, **kwargs):
        raise AssertionError("network used")

    monkeypatch.setattr(requests, "Session", no_network)
    monkeypatch.setattr(requests, "get", no_network)
    client = osm_client.OSMClient(token="anything")
    with pytest.raises(osm_client.OSMError, match="Read-only"):
        client.promotions("123")


def test_search_pages_come_from_the_saved_answer(monkeypatch):
    saved = [{"productBarcode": 10_000_000 + i} for i in range(250)]
    monkeypatch.setattr(data, "_disk_read_at", lambda name, max_age=None: (saved, 123.0))
    client = osm_client.OSMClient()
    last = client.search("milk", limit=100, offset=200)
    assert len(last["items"]) == 50
    assert last["has_more"] is False
    first = client.search("milk", limit=100, offset=0)
    assert len(first["items"]) == 100
    assert first["has_more"] is True


def test_search_not_collected_yet_is_not_found(monkeypatch):
    monkeypatch.setattr(data, "_disk_read_at", lambda name, max_age=None: (None, None))
    with pytest.raises(osm_client.OSMNotFound, match="Not collected yet"):
        osm_client.OSMClient().search("milk")


def test_cross_chain_comes_from_the_saved_file(monkeypatch):
    seen = []

    def disk(name, max_age=None):
        seen.append(name)
        return {"chainComparison": []}, 456.0

    monkeypatch.setattr(data, "_disk_read_at", disk)
    assert osm_client.OSMClient().cross_chain(7290004131074) == {"chainComparison": []}
    assert seen == ["xchain_7290004131074.json"]


def test_cross_chain_not_collected_yet_is_not_found(monkeypatch):
    monkeypatch.setattr(data, "_disk_read_at", lambda name, max_age=None: (None, None))
    with pytest.raises(osm_client.OSMNotFound, match="Not collected yet"):
        osm_client.OSMClient().cross_chain(7290004131074)


def test_reading_the_cache_marks_the_data_layer_read_only_and_notes_the_fetch_time(monkeypatch):
    """A read must never be written back: that would reset the file's fetch time, hide the
    age here, and make the Streamlit app skip its next refresh."""
    noted = []
    monkeypatch.setattr(data, "READ_ONLY_CACHE", False, raising=False)
    monkeypatch.setattr(
        data, "_disk_read_at", lambda name, max_age=None: ({"chainComparison": []}, 789.0)
    )
    monkeypatch.setattr(data, "note_disk_echo", lambda name, at: noted.append((name, at)))
    osm_client.OSMClient().cross_chain(7290004131074)
    assert data.READ_ONLY_CACHE is True
    assert noted == [("xchain_7290004131074.json", 789.0)]
