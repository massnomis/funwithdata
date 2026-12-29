import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import health_check as hc  # noqa: E402


class _Handler(BaseHTTPRequestHandler):
    routes: dict[str, tuple[int, bytes]] = {}

    def do_GET(self):  # noqa: N802
        code, body = self.routes.get(self.path, (404, b"not found"))
        self.send_response(code)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def server():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()


def test_every_site_has_a_local_and_a_public_check():
    checks = hc.default_checks()
    with_port = sum(1 for _, port, _, _ in hc.SITES if port is not None)
    public = sum(1 for _, _, _, host in hc.SITES if host is not None)
    assert len(checks) == with_port + public
    # Mapping Aliyah's title marker is checked locally: bare Streamlit after
    # a restart (no session yet) must fail even though health answers "ok".
    assert any(
        c.url == "http://127.0.0.1:8740/" and c.expect == b"<title>Mapping Aliyah</title>" for c in checks
    )
    assert not any(c.url == "https://None/" for c in checks)
    assert any(c.url == "http://127.0.0.1:8795/healthz" and c.expect == b'"ok": true' for c in checks)
    assert any(c.url == "https://bus2.ziondata.link/healthz" for c in checks)
    assert any(c.url == "http://127.0.0.1:8800/api/health" for c in checks)
    assert any(c.url == "http://127.0.0.1:8785/" and c.expect == b"Nadlan" for c in checks)
    assert all(port is not None for _, port, _, _ in hc.SITES)
    assert {c.kind for c in checks} == {"local", "public"}
    assert any(c.url == "https://bus.ziondata.link/_stcore/health" for c in checks)
    assert any(c.url == "http://127.0.0.1:8810/_stcore/health" and c.expect == b"ok" for c in checks)
    assert any(c.url == "https://other.ziondata.link/_stcore/health" for c in checks)
    assert any(c.url == "http://127.0.0.1:8790/api/health" for c in checks)
    assert any(
        c.url == "http://127.0.0.1:8765/api/health" and c.expect == b'"ok"' for c in checks
    )
    assert any(
        c.url == "https://flights.ziondata.link/api/health" and c.expect == b'"ok"'
        for c in checks
    )


def test_probe_pass_and_fail_reasons(server):
    _Handler.routes = {
        "/_stcore/health": (200, b"ok"),
        "/api/health": (200, b'{"ok": true}'),
        "/wrong": (200, b"<html>some other app</html>"),
        "/broken": (502, b"bad gateway"),
    }
    assert hc.probe(hc.Check("a", "local", f"{server}/_stcore/health", b"ok")) is None
    assert hc.probe(hc.Check("a", "local", f"{server}/api/health", b'"ok": true')) is None
    assert "not as expected" in hc.probe(hc.Check("a", "local", f"{server}/wrong", b"ok"))
    assert hc.probe(hc.Check("a", "local", f"{server}/broken")) == "HTTP 502"
    assert hc.probe(hc.Check("a", "local", f"{server}/missing")) == "HTTP 404"


def test_probe_refused_port():
    # Port 9 (discard) is closed on test machines.
    reason = hc.probe(hc.Check("a", "local", "http://127.0.0.1:9/", b""), timeout=2)
    assert reason and ("refused" in reason or "unreachable" in reason)


def test_run_checks_retries_failures(server, monkeypatch):
    calls = []

    def fake_probe(check, timeout):
        calls.append(check.url)
        return "down" if calls.count(check.url) == 1 and check.site == "b" else None

    monkeypatch.setattr(hc, "probe", fake_probe)
    checks = [hc.Check("a", "local", "u1"), hc.Check("b", "local", "u2")]
    results = hc.run_checks(checks, retry_pause=0.01)
    assert results == {"u1": None, "u2": None}
    assert calls == ["u1", "u2", "u2"]


def test_decide_alerts_on_change_only_and_repeats():
    t0 = 1_000_000.0
    fail = {"Buses": ["public: HTTP 502"]}

    state, lines = hc.decide({"down": {}}, fail, t0, repeat_hours=6)
    assert lines == ["Buses is down: public: HTTP 502"]

    state, lines = hc.decide(state, fail, t0 + 3600, repeat_hours=6)
    assert lines == []

    state, lines = hc.decide(state, fail, t0 + 6 * 3600, repeat_hours=6)
    assert lines == ["Buses is still down after 6 h: public: HTTP 502"]

    state, lines = hc.decide(state, {}, t0 + 7 * 3600, repeat_hours=6)
    assert lines == ["Buses is back up (was down about 7.0 h)"]
    assert state["down"] == {}

    state, lines = hc.decide(state, {}, t0 + 8 * 3600, repeat_hours=6)
    assert lines == []


def test_state_round_trip(tmp_path):
    path = tmp_path / "sub" / "state.json"
    assert hc.load_state(path) == {"down": {}}
    hc.save_state({"down": {"Buses": {"since": 1, "alerted": 1}}}, path)
    assert hc.load_state(path)["down"]["Buses"]["since"] == 1


def test_send_alert_uses_optional_routes(monkeypatch):
    sent = []
    monkeypatch.setattr(hc, "notify_mac", lambda title, text: sent.append(("mac", text)))
    monkeypatch.setattr(hc, "notify_imessage", lambda to, text: sent.append(("im", to)))
    monkeypatch.setattr(hc, "notify_cmd", lambda cmd, text: sent.append(("cmd", cmd)))
    monkeypatch.delenv("HEALTH_IMESSAGE_TO", raising=False)
    monkeypatch.delenv("HEALTH_ALERT_CMD", raising=False)
    hc.send_alert(["x"])
    assert [s[0] for s in sent] == ["mac"]

    sent.clear()
    monkeypatch.setenv("HEALTH_IMESSAGE_TO", "+15550000000")
    monkeypatch.setenv("HEALTH_ALERT_CMD", "cat")
    hc.send_alert(["x"])
    assert [s[0] for s in sent] == ["mac", "im", "cmd"]
