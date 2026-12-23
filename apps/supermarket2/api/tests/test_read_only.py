"""This app must never call the Open Israeli Supermarkets API: the Streamlit app owns the token and cache."""

from __future__ import annotations

import pytest
from app.bridge import osm_client


def test_upstream_client_is_replaced_by_a_refusing_one():
    assert osm_client.OSMClient.__name__ == "ReadOnlyClient"


def test_creating_the_client_refuses_without_reading_a_token(monkeypatch):
    monkeypatch.delenv("OSM_API_TOKEN", raising=False)
    with pytest.raises(osm_client.OSMError, match="Read-only"):
        osm_client.OSMClient()


def test_refusal_makes_no_network_call(monkeypatch):
    import requests

    def no_network(*args, **kwargs):
        raise AssertionError("network used")

    monkeypatch.setattr(requests, "Session", no_network)
    monkeypatch.setattr(requests, "get", no_network)
    with pytest.raises(osm_client.OSMError):
        osm_client.OSMClient(token="anything")
