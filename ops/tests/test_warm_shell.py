"""Tests for ops/warm_shell.py. No live site is touched: a stub TCP server on
loopback plays Streamlit — blank index.html until a websocket rerun message
arrives, shelled index.html after — which is the exact behaviour the warmer
exists for. Run: python3 -m pytest ops/tests/test_warm_shell.py
"""

from __future__ import annotations

import base64
import hashlib
import socket
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import warm_shell  # noqa: E402

BLANK = b"<!doctype html><html><head><title>Streamlit</title></head>" \
        b'<body><div id="root"></div></body></html>'
SHELLED = b"<!doctype html><html><head><!-- ziondata link preview -->" \
          b"<title>Sky Radar</title></head><body><div id=\"root\">" \
          b'<main id="ziondata-shell">Every Israeli airline flight</main>' \
          b"</div></body></html>"


def test_markers_present_reports_missing():
    assert warm_shell.markers_present(SHELLED, ["ziondata-shell"]) == []
    assert warm_shell.markers_present(BLANK, ["ziondata-shell"]) == ["ziondata-shell"]
    assert warm_shell.markers_present(
        SHELLED, ["ziondata-shell", "ziondata link preview", "nope"]) == ["nope"]


def test_rerun_message_is_empty_rerun_script_field():
    # BackMsg field 11 (rerun_script), wire type 2, length 0.
    assert warm_shell.RERUN_MESSAGE == b"\x5a\x00"


def test_ws_frame_is_masked_binary_and_round_trips():
    frame = warm_shell.ws_frame(b"\x5a\x00", mask_key=b"\x01\x02\x03\x04")
    assert frame[0] == 0x82  # FIN + binary
    assert frame[1] == 0x80 | 2  # masked, length 2
    mask, payload = frame[2:6], frame[6:]
    assert bytes(b ^ mask[i % 4] for i, b in enumerate(payload)) == b"\x5a\x00"


def test_handshake_ok_checks_status_and_accept():
    key = base64.b64encode(b"0123456789abcdef").decode()
    accept = base64.b64encode(
        hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode()).digest()
    ).decode()
    good = f"HTTP/1.1 101 Switching Protocols\r\nSec-WebSocket-Accept: {accept}\r\n\r\n"
    assert warm_shell.handshake_ok(good.encode(), key)
    assert not warm_shell.handshake_ok(good.replace(accept, "wrong").encode(), key)
    assert not warm_shell.handshake_ok(b"HTTP/1.1 200 OK\r\n\r\n", key)


def test_main_refuses_non_loopback():
    assert warm_shell.main(["--port", "8770", "--host", "flights.ziondata.link",
                            "--marker", "ziondata-shell"]) == 2


class StubStreamlit:
    """Blank page until a websocket frame carrying the rerun message arrives."""

    def __init__(self, *, shelled_from_start=False, accept_rerun=True):
        self.warmed = shelled_from_start
        self.accept_rerun = accept_rerun
        self.rerun_payloads = []
        self.sock = socket.socket()
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(16)
        self.port = self.sock.getsockname()[1]
        self.thread = threading.Thread(target=self._serve, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.sock.close()

    def _serve(self):
        while True:
            try:
                conn, _ = self.sock.accept()
            except OSError:
                return
            threading.Thread(target=self._handle, args=(conn,), daemon=True).start()

    def _handle(self, conn):
        with conn:
            conn.settimeout(5)
            request = b""
            while b"\r\n\r\n" not in request:
                chunk = conn.recv(4096)
                if not chunk:
                    return
                request += chunk
            path = request.split(b" ")[1].decode().split("?")[0]
            if path == "/_stcore/health":
                self._reply(conn, b"ok")
            elif path == "/":
                self._reply(conn, SHELLED if self.warmed else BLANK)
            elif path == "/_stcore/stream":
                self._websocket(conn, request)

    @staticmethod
    def _reply(conn, body):
        conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/html\r\n"
                     b"Content-Length: " + str(len(body)).encode() +
                     b"\r\nConnection: close\r\n\r\n" + body)

    def _websocket(self, conn, request):
        key = next(line.split(":", 1)[1].strip()
                   for line in request.decode().split("\r\n")
                   if line.lower().startswith("sec-websocket-key:"))
        conn.sendall(
            b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\n"
            b"Connection: Upgrade\r\nSec-WebSocket-Accept: " +
            warm_shell.expected_accept(key).encode() + b"\r\n\r\n")
        frame = conn.recv(4096)
        if len(frame) >= 6:
            length = frame[1] & 0x7F
            mask, payload = frame[2:6], frame[6:6 + length]
            self.rerun_payloads.append(
                bytes(b ^ mask[i % 4] for i, b in enumerate(payload)))
            if self.accept_rerun:
                self.warmed = True


def run_warm(stub, **kwargs):
    return warm_shell.warm(
        "127.0.0.1", stub.port, ["ziondata-shell"],
        health_attempts=5, verify_attempts=5, delay=0.01, timeout=2,
        log=lambda *a: None, **kwargs)


def test_warm_starts_session_and_verifies_shell():
    with StubStreamlit() as stub:
        assert run_warm(stub) is True
        assert stub.rerun_payloads == [warm_shell.RERUN_MESSAGE]


def test_warm_noop_when_already_shelled():
    with StubStreamlit(shelled_from_start=True) as stub:
        assert run_warm(stub) is True
        assert stub.rerun_payloads == []  # no session spent


def test_check_only_never_warms():
    with StubStreamlit() as stub:
        assert run_warm(stub, check_only=True) is False
        assert stub.rerun_payloads == []


def test_warm_fails_loudly_when_shell_never_appears():
    with StubStreamlit(accept_rerun=False) as stub:
        assert run_warm(stub) is False


def test_diagnose_distinguishes_failure_modes():
    assert "injection failed" in warm_shell.diagnose(False, False, False)
    assert "extractor" in warm_shell.diagnose(True, True, True)
    assert "edge cache" in warm_shell.diagnose(True, False, True)
    assert "different/stale process" in warm_shell.diagnose(True, False, False)
    assert "not checked" in warm_shell.diagnose(True, None, None)


def test_public_proof_raw_fetch_plain_and_busted():
    # The stub doubles as the public origin: after warming, both the plain
    # and cache-busted raw fetches must carry the marker.
    with StubStreamlit() as stub:
        ok = warm_shell.warm(
            "127.0.0.1", stub.port, ["ziondata-shell"],
            health_attempts=5, verify_attempts=5, delay=0.01, timeout=2,
            public_url=f"http://127.0.0.1:{stub.port}/",
            public_attempts=3, public_delay=0.01, log=lambda *a: None)
        assert ok is True


def test_public_proof_fails_when_public_stays_blank():
    # Local warms fine, but the "public" address is a second stub that never
    # warms (stale edge / wrong process): overall verdict must be failure.
    with StubStreamlit() as local, StubStreamlit() as public:
        ok = warm_shell.warm(
            "127.0.0.1", local.port, ["ziondata-shell"],
            health_attempts=5, verify_attempts=5, delay=0.01, timeout=2,
            public_url=f"http://127.0.0.1:{public.port}/",
            public_attempts=2, public_delay=0.01, log=lambda *a: None)
        assert ok is False
