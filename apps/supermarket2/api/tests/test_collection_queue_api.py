"""Cache miss answers 202 collecting (and enqueues), never a dead-end 404.
A proven not-found is the only 404."""

import osm_client
from app import bridge


def _miss(*args, **kwargs):
    raise osm_client.OSMNotFound("Not collected yet: nobody has collected prices yet")


def test_product_miss_enqueues_and_answers_collecting(client, fake, monkeypatch):
    put, data = fake
    put(data, "product_prices", _miss)
    queued = []
    monkeypatch.setattr(
        bridge, "enqueue_collection",
        lambda kind, value: queued.append((kind, value)) or {"state": "collecting", "retry_after": 5},
    )
    r = client.get("/api/products/7290000072753")
    assert r.status_code == 202
    assert r.json()["state"] == "collecting"
    assert queued == [("barcode", "7290000072753")]


def test_product_proven_not_found_is_404(client, fake, monkeypatch):
    put, data = fake
    put(data, "product_prices", _miss)
    monkeypatch.setattr(
        bridge, "enqueue_collection", lambda kind, value: {"state": "not_found"}
    )
    r = client.get("/api/products/7290000072753")
    assert r.status_code == 404
    assert "Collected and checked" in r.json()["detail"]


def test_search_miss_enqueues_term(client, fake, monkeypatch):
    put, data = fake
    put(data, "search_products", _miss)
    queued = []
    monkeypatch.setattr(
        bridge, "enqueue_collection",
        lambda kind, value: queued.append((kind, value)) or {"state": "collecting", "retry_after": 5},
    )
    r = client.get("/api/search", params={"q": "quinoa flakes"})
    assert r.status_code == 202
    assert r.json()["state"] == "collecting"
    assert queued == [("term", "quinoa flakes")]


def test_health_reports_queue(client, monkeypatch):
    monkeypatch.setattr(bridge, "collection_stats", lambda: {"depth": 2, "queued": 2})
    r = client.get("/api/health")
    assert r.json()["collection_queue"]["depth"] == 2
