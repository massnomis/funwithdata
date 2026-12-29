"""Contract for /api/health data-age fields (serve.health_payload).

``ok`` is liveness and stays true when data is stale or meta.json is
unreadable — stale data alerts via ops/data_freshness.py, it never
restarts the site. Freshness rides in deals_through/age_days/stale,
with the same 120-day limit as the hub's interpret_data and
tools/check_freshness.py. Dates are pinned to a fixed today.
"""

import importlib.util
import json
import threading
import urllib.request
from datetime import date
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

SITE = Path(__file__).resolve().parents[1]
TODAY = date(2026, 12, 29)


def _load_serve():
    spec = importlib.util.spec_from_file_location("nadlan2_serve_health", SITE / "serve.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


serve = _load_serve()


def _meta(tmp_path, doc):
    path = tmp_path / "meta.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def test_fresh_meta_reports_age_not_stale(tmp_path):
    payload = serve.health_payload(TODAY, _meta(tmp_path, {"deals_through": "2026-09-17"}))
    assert payload == {
        "ok": True,
        "deals_through": "2026-09-17",
        "age_days": 103,
        "stale": False,
        "max_age_days": 120,
    }


def test_stale_boundary_120_ok_121_stale(tmp_path):
    at_limit = serve.health_payload(TODAY, _meta(tmp_path, {"deals_through": "2026-08-31"}))
    assert at_limit["age_days"] == 120 and at_limit["stale"] is False
    past = serve.health_payload(TODAY, _meta(tmp_path, {"deals_through": "2026-08-30"}))
    assert past["age_days"] == 121 and past["stale"] is True
    assert past["ok"] is True  # liveness, not freshness


@pytest.mark.parametrize(
    "doc",
    [{}, {"deals_through": None}, {"deals_through": "17/09/2026"}, {"deals_through": 20260917}],
)
def test_unreadable_meta_is_stale_never_fresh(tmp_path, doc):
    payload = serve.health_payload(TODAY, _meta(tmp_path, doc))
    assert payload["ok"] is True
    assert payload["deals_through"] is None and payload["age_days"] is None
    assert payload["stale"] is True


def test_missing_and_malformed_meta_fail_soft(tmp_path):
    assert serve.health_payload(TODAY, tmp_path / "missing.json")["stale"] is True
    bad = tmp_path / "meta.json"
    bad.write_text("{not json", encoding="utf-8")
    payload = serve.health_payload(TODAY, bad)
    assert payload["ok"] is True and payload["stale"] is True


def test_future_deals_through_is_stale(tmp_path):
    payload = serve.health_payload(TODAY, _meta(tmp_path, {"deals_through": "2027-01-01"}))
    assert payload["age_days"] < 0 and payload["stale"] is True and payload["ok"] is True


def test_health_endpoint_serves_payload(tmp_path, monkeypatch):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "meta.json").write_text(
        json.dumps({"deals_through": "2026-09-17"}), encoding="utf-8"
    )
    monkeypatch.setattr(serve, "ROOT", tmp_path)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), serve.Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        with urllib.request.urlopen(
            f"http://127.0.0.1:{httpd.server_address[1]}/api/health", timeout=5
        ) as resp:
            assert resp.status == 200
            assert resp.headers["Cache-Control"] == "no-store"
            body = json.loads(resp.read())
    finally:
        httpd.shutdown()
    assert body["ok"] is True  # backward compatible with {"ok": true}
    assert body["deals_through"] == "2026-09-17"
    assert set(body) == {"ok", "deals_through", "age_days", "stale", "max_age_days"}


def test_bundled_meta_health_shape():
    payload = serve.health_payload(date(2026, 12, 29))
    meta = json.loads((SITE / "data" / "meta.json").read_text(encoding="utf-8"))
    assert payload["deals_through"] == meta["deals_through"]
    assert payload["stale"] is (payload["age_days"] > 120)
