import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import data_freshness as df  # noqa: E402

NOW = datetime(2026, 12, 26, 18, 0, tzinfo=UTC)
SITE = {"id": "buses", "data_url": "https://bus.ziondata.link/app/static/freshness.json"}


def doc(age_s, stale_after_s=600):
    return {"at": (NOW - timedelta(seconds=age_s)).isoformat(), "note": "newest ping",
            "stale_after_s": stale_after_s}


def test_local_url_uses_local_port_and_keeps_path():
    assert df.local_url(SITE) == "http://127.0.0.1:8720/app/static/freshness.json"
    unknown = {"id": "new", "data_url": "https://new.example/f.json"}
    assert df.local_url(unknown) == "https://new.example/f.json"


def test_document_on_another_site_host_uses_that_sites_port():
    # The legacy buses card publishes bus2's core feed status.
    site = {"id": "buses", "data_url": "https://bus2.ziondata.link/api/status"}
    assert df.local_url(site) == "http://127.0.0.1:8795/api/status"

def test_fresh_is_ok_and_old_is_stale_with_age():
    interpret = df._interpret_data()
    fresh = df.classify(SITE, doc(120), NOW, interpret)
    assert fresh["status"] == "ok" and "2 min" in fresh["detail"]
    stale = df.classify(SITE, doc(7200), NOW, interpret)
    assert stale["status"] == "stale" and stale["age_s"] == 7200
    assert "2.0 h" in stale["detail"]


def test_missing_document_or_timestamp_is_unknown_not_fresh():
    interpret = df._interpret_data()
    assert df.classify(SITE, None, NOW, interpret)["status"] == "unknown"
    no_ts = df.classify(SITE, {"at": None, "note": "none", "stale_after_s": 600}, NOW, interpret)
    assert no_ts["status"] == "unknown"


def test_degraded_pipeline_alerts_even_when_newest_file_is_fresh():
    interpret = df._interpret_data()
    pipeline = {"newest_file": NOW.isoformat(), "status": "degraded",
                "counts": {"Fresh": 3}, "total_chains": 9}
    site = {"id": "supermarket2", "data_url": "https://supermarket2.ziondata.link/api/pipeline"}
    assert df.classify(site, pipeline, NOW, interpret)["status"] == "degraded"


def _result(status):
    return {"site": "buses", "status": status, "url": "u", "detail": "d",
            "age_s": 7200, "data_at": None}


def test_alerts_on_transition_repeat_and_recovery_only():
    state, alerts = df.decide({}, [_result("stale")], now=1000.0)
    assert [a["event"] for a in alerts] == ["stale"]
    state, alerts = df.decide(state, [_result("stale")], now=2000.0)  # still stale, no repeat yet
    assert alerts == []
    state, alerts = df.decide(state, [_result("stale")], now=1000.0 + 7 * 3600)
    assert [a["event"] for a in alerts] == ["stale"]  # repeat after 6 h
    state, alerts = df.decide(state, [_result("ok")], now=1000.0 + 8 * 3600)
    assert [a["event"] for a in alerts] == ["recovery"]
    state, alerts = df.decide(state, [_result("unknown")], now=1000.0 + 9 * 3600)
    assert alerts == []  # brief unknown is logged, not yet alerted


def test_send_alert_writes_log_and_json_payload_to_hook(tmp_path, monkeypatch):
    hook = tmp_path / "hook.sh"
    seen = tmp_path / "seen.json"
    hook.write_text(f'#!/bin/bash\ncat > {seen}\n echo "$ALERT_PAYLOAD" > {seen}.env\n')
    hook.chmod(0o755)
    monkeypatch.setattr(df, "ALERT_LOG", tmp_path / "alerts.log")
    monkeypatch.setattr(df, "ALERT_HOOK", hook)
    df.send_alert({**_result("stale"), "event": "stale", "severity": "warning"}, now=1000.0)
    payload = json.loads(seen.read_text())
    assert payload["event"] == "stale" and payload["site"] == "buses"
    assert payload["age_s"] == 7200 and payload["severity"] == "warning"
    assert json.loads(Path(str(seen) + ".env").read_text()) == payload
    assert "ALERT stale unit=buses" in (tmp_path / "alerts.log").read_text()


def test_every_hub_site_with_data_url_has_a_local_port():
    sites = json.loads(df.SITES_JSON.read_text())["sites"]
    missing = [s["id"] for s in sites if s.get("data_url") and s["id"] not in df.LOCAL_PORTS]
    assert missing == []


def test_hotstreets_shares_nadlan2_local_document():
    # Hot Streets is the nadlan2 /#/streets view and publishes the same
    # meta.json, so both freshness checks must hit the same local document.
    sites = {s["id"]: s for s in json.loads(df.SITES_JSON.read_text())["sites"]}
    assert sites["hotstreets"]["data_url"] == sites["nadlan2"]["data_url"]
    assert df.local_url(sites["hotstreets"]) == df.local_url(sites["nadlan2"]) \
        == "http://127.0.0.1:8785/data/meta.json"


def test_persistent_unknown_pages_once_then_recovers():
    t0 = 1000.0
    state, alerts = df.decide({}, [_result("unknown")], now=t0)
    assert alerts == []
    state, alerts = df.decide(state, [_result("unknown")], now=t0 + 29 * 60)
    assert alerts == []
    state, alerts = df.decide(state, [_result("unknown")], now=t0 + 31 * 60)
    assert [a["event"] for a in alerts] == ["unknown"]
    state, alerts = df.decide(state, [_result("unknown")], now=t0 + 40 * 60)
    assert alerts == []  # deduped until the 6 h repeat
    state, alerts = df.decide(state, [_result("ok")], now=t0 + 31 * 60 + 3600)
    assert [a["event"] for a in alerts] == ["recovery"]


def test_flapping_stale_ok_stale_pages_once():
    t0 = 1000.0
    state, alerts = df.decide({}, [_result("stale")], now=t0)
    assert [a["event"] for a in alerts] == ["stale"]
    state, alerts = df.decide(state, [_result("ok")], now=t0 + 600)
    assert alerts == []  # recovery inside cooldown is held
    state, alerts = df.decide(state, [_result("stale")], now=t0 + 1200)
    assert alerts == []  # flip back inside cooldown does not re-page
    state, alerts = df.decide(state, [_result("ok")], now=t0 + 1800)
    assert alerts == []
    state, alerts = df.decide(state, [_result("ok")], now=t0 + 3700)
    assert [a["event"] for a in alerts] == ["recovery"]


def test_nadlan2_deals_through_stale_alerts_through_existing_runner():
    # Fresh retrieval, unmoving archive: classify must say stale so the
    # existing decide/send_alert path (alerts.log + hook, 6 h repeat,
    # recovery) fires. No new timer or alert destination.
    interpret = df._interpret_data()
    site = {"id": "nadlan2", "data_url": "https://nadlan2.ziondata.link/data/meta.json"}
    meta = {"archive_retrieved": "2026-12-26T09:00:00+00:00",
            "deals_through": "2026-08-01"}
    got = df.classify(site, meta, NOW, interpret)
    assert got["status"] == "stale"
    assert "days old" in got["detail"]
    state, alerts = df.decide({}, [got], now=1000.0)
    assert [a["event"] for a in alerts] == ["stale"]
    fresh = df.classify(site, {**meta, "deals_through": "2026-11-01"}, NOW, interpret)
    assert fresh["status"] == "ok"
