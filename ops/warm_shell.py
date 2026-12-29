"""Warm a Streamlit site's first-screen shell after a restart, then prove it is served.

Why this exists. shared/site_polish.py puts each app's title, link-preview tags and
static first-screen shell into the index.html Streamlit serves — but only from inside a
running app session: `apply()` is called by the page script, and it monkey-patches
Starlette's FileResponse in that process. A plain GET / never runs the script, and
neither does opening the websocket on its own (both verified against Streamlit 1.69,
2026-12-29). So after every restart the first visitor — and every crawler, link
preview and text fetch — got Streamlit's blank page titled "Streamlit" until a human
opened the app and started a session.

What this does. It acts as the first visitor, on loopback only: waits for
/_stcore/health, checks whether the served page already carries the markers, and if
not, opens the app's websocket (/_stcore/stream) and sends the one message the real
frontend sends first — a rerun request — so the script runs once and `apply()`
installs the preview/shell. It then re-fetches / until the markers are in the served
HTML, and only then exits 0. One warm session costs about one visitor's page load
(the script runs in full), once per restart.

The rerun message is two bytes: a protobuf BackMsg with an empty rerun_script field
(field 11, length 0). It is hand-encoded so this script needs nothing but the
standard library — no Streamlit import, no websocket library. If a future Streamlit
changes that protocol, warming stops working and the marker check says so loudly
(exit 1) instead of silently serving blank pages; re-derive the bytes from
streamlit.proto.BackMsg_pb2 then.

Standard library only, Python 3.11 or newer. Loopback hosts only: warming means
running the app script, and that must never be triggerable against a public address
from here.

Usage:
    python3 ops/warm_shell.py --port 8770 --marker ziondata-shell
    python3 ops/warm_shell.py --port 8720 --marker "ziondata link preview"
    python3 ops/warm_shell.py --port 8770 --marker ziondata-shell --check-only
    python3 ops/warm_shell.py --port 8770 --marker ziondata-shell \
        --public-url https://flights.ziondata.link/

With --public-url the proof standard rises from "the origin serves the shell"
(loopback raw fetch) to "a visitor's raw fetch gets the shell": the public URL
is fetched raw, plain and with a cache-busting query, and the three results
distinguish the failure modes a text extractor alone cannot (2026-12-29: a real
browser session rendered fine, yet a text fetch still extracted nothing):
  local missing after warming      -> injection failed in the app process
                                      (look for "Link previews off" in its log)
  local ok, public-busted missing  -> public routing reaches a different or
                                      stale process than the one warmed
  local + busted ok, plain missing -> edge cache still serving pre-shell HTML;
                                      plain retries cover the cache TTL
  public plain raw has the markers -> served correctly; an extractor that
                                      still shows nothing is ignoring the shell
                                      markup, which real browsers/crawlers see

Exit codes: 0 markers verified in served HTML · 1 not verified · 2 usage/refused.
Run from systemd ExecStartPost with a "-" prefix (best effort, failure logged, unit
never held down by it) and from ops/deploy.sh, where failure fails the deploy gate.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import os
import socket
import sys
import time
import urllib.error
import urllib.request

# BackMsg{rerun_script:{}} — field 11 (rerun_script), wire type 2, length 0.
# Verified byte-identical to streamlit.proto.BackMsg_pb2 on Streamlit 1.69 and
# proven to start a script run (and so install the shell) against a local app.
RERUN_MESSAGE = b"\x5a\x00"

LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
USER_AGENT = "ziondata-warm-shell/1.0"


def markers_present(page: bytes, markers: list[str]) -> list[str]:
    """The markers missing from `page` (empty list: all present)."""
    return [m for m in markers if m.encode("utf-8") not in page]


def fetch(url: str, timeout: float) -> bytes | None:
    """GET `url`; body bytes on HTTP 200, else None. Redirects are not followed
    past urllib's default handling of same-host redirects — a redirect to a login
    page must not count as the app page, so any non-200 final status fails."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            if response.status != 200:
                return None
            return response.read()
    except (urllib.error.URLError, OSError, ValueError):
        return None


def ws_frame(payload: bytes, opcode: int = 0x2, mask_key: bytes | None = None) -> bytes:
    """One masked client websocket frame (RFC 6455: client frames must be masked)."""
    mask_key = mask_key or os.urandom(4)
    header = bytearray([0x80 | opcode])  # FIN + opcode (0x2 binary, 0x8 close)
    length = len(payload)
    if length < 126:
        header.append(0x80 | length)
    elif length < 65536:
        header.append(0x80 | 126)
        header += length.to_bytes(2, "big")
    else:
        header.append(0x80 | 127)
        header += length.to_bytes(8, "big")
    masked = bytes(b ^ mask_key[i % 4] for i, b in enumerate(payload))
    return bytes(header) + mask_key + masked


def expected_accept(key: str) -> str:
    """Sec-WebSocket-Accept value a correct server returns for `key`."""
    digest = hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode()).digest()
    return base64.b64encode(digest).decode()


def handshake_ok(response: bytes, key: str) -> bool:
    """True if `response` is a 101 upgrade answering our key."""
    head = response.split(b"\r\n\r\n", 1)[0].decode("iso-8859-1", "replace")
    lines = head.split("\r\n")
    if not lines or " 101 " not in lines[0] + " ":
        return False
    headers = {}
    for line in lines[1:]:
        if ":" in line:
            name, value = line.split(":", 1)
            headers[name.strip().lower()] = value.strip()
    return headers.get("sec-websocket-accept") == expected_accept(key)


def start_session(host: str, port: int, timeout: float, drain_seconds: float = 3.0) -> bool:
    """Open the app websocket and send the frontend's first rerun request, so the
    page script runs once. Drains server messages briefly (the run's output), then
    closes politely. True if the handshake and send succeeded."""
    key = base64.b64encode(os.urandom(16)).decode()
    request = (
        "GET /_stcore/stream HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        f"Sec-WebSocket-Key: {key}\r\n"
        "Sec-WebSocket-Version: 13\r\n"
        f"User-Agent: {USER_AGENT}\r\n"
        "\r\n"
    )
    try:
        with socket.create_connection((host, port), timeout=timeout) as sock:
            sock.settimeout(timeout)
            sock.sendall(request.encode())
            response = b""
            while b"\r\n\r\n" not in response and len(response) < 65536:
                chunk = sock.recv(4096)
                if not chunk:
                    break
                response += chunk
            if not handshake_ok(response, key):
                return False
            sock.sendall(ws_frame(RERUN_MESSAGE))
            # Let the script run and apply() install the shell. The server streams
            # the run's messages back; read until it goes quiet or closes.
            sock.settimeout(drain_seconds)
            try:
                while sock.recv(65536):
                    pass
            except (TimeoutError, socket.timeout, OSError):
                pass
            try:
                sock.sendall(ws_frame(b"", opcode=0x8))
            except OSError:
                pass
            return True
    except OSError:
        return False


def diagnose(local_ok: bool, public_ok: bool | None, busted_ok: bool | None) -> str:
    """One-line verdict from the three raw-fetch results (None: not checked)."""
    if not local_ok:
        return ("injection failed in the app process (or it never ran): "
                "check the unit log for 'Link previews off'")
    if public_ok is None:
        return "origin serves the shell (public page not checked)"
    if public_ok:
        return ("public page serves the shell in raw HTML; a text extractor "
                "showing nothing is ignoring the shell markup")
    if busted_ok:
        return ("edge cache is serving pre-shell HTML on the plain URL; "
                "origin is correct, wait out the cache TTL or purge")
    return ("public routing reaches a different/stale process than the one "
            "warmed on loopback (cache-busted fetch also lacks the shell)")


def _public_checks(public_url: str, markers: list[str], timeout: float,
                   attempts: int, delay: float, log) -> tuple[bool, bool]:
    """Raw-fetch the public page plain (retrying: edge-cache TTL) and once
    cache-busted. Returns (plain_ok, busted_ok)."""
    sep = "&" if "?" in public_url else "?"
    busted_url = f"{public_url}{sep}ziondata-warm={int(time.time())}"
    page = fetch(busted_url, timeout)
    busted_ok = page is not None and not markers_present(page, markers)
    log(f"warm-shell: public cache-busted fetch markers "
        f"{'present' if busted_ok else 'MISSING'} ({busted_url})")
    for attempt in range(1, attempts + 1):
        page = fetch(public_url, timeout)
        if page is not None and not markers_present(page, markers):
            log(f"warm-shell: public page serves {markers} in raw HTML "
                f"(attempt {attempt})")
            return True, busted_ok
        if attempt < attempts:
            time.sleep(delay)
    log(f"warm-shell: public page raw HTML still missing "
        f"{markers_present(page or b'', markers)} after {attempts} tries")
    return False, busted_ok


def warm(
    host: str,
    port: int,
    markers: list[str],
    *,
    check_only: bool = False,
    health_attempts: int = 40,
    verify_attempts: int = 20,
    delay: float = 1.0,
    timeout: float = 5.0,
    deadline: float = 75.0,
    public_url: str | None = None,
    public_attempts: int = 25,
    public_delay: float = 5.0,
    log=print,
) -> bool:
    """Wait for health, warm one session if needed, verify markers in served HTML.
    Bounded by `deadline` seconds overall, so a systemd ExecStartPost running this
    can never eat the unit's start timeout (default 90s) even if the port hangs."""
    started = time.monotonic()
    base = f"http://{host}:{port}"
    for attempt in range(1, health_attempts + 1):
        body = fetch(f"{base}/_stcore/health", timeout)
        if body is not None and body.strip() == b"ok":
            break
        if attempt == health_attempts or time.monotonic() - started > deadline:
            log(f"warm-shell: {base}/_stcore/health never answered ok; not warmed")
            return False
        time.sleep(delay)
    page = fetch(f"{base}/", timeout)
    local_ok = page is not None and not markers_present(page, markers)
    if local_ok:
        log(f"warm-shell: {base}/ already serves {markers}; nothing to warm")
    elif check_only:
        missing = markers_present(page or b"", markers)
        log(f"warm-shell: {base}/ is missing {missing} (check only, not warming)")
    elif not start_session(host, port, timeout):
        log(f"warm-shell: could not start a session on {base}/_stcore/stream")
    else:
        for attempt in range(1, verify_attempts + 1):
            page = fetch(f"{base}/", timeout)
            if page is not None and not markers_present(page, markers):
                log(f"warm-shell: {base}/ now serves {markers} "
                    f"(raw fetch verified, attempt {attempt})")
                local_ok = True
                break
            if attempt < verify_attempts and time.monotonic() - started <= deadline:
                time.sleep(delay)
            else:
                break
        if not local_ok:
            missing = markers_present(page or b"", markers)
            log(f"warm-shell: {base}/ still missing {missing} after warming; "
                "first visitors will see the blank Streamlit page")
    if public_url is None:
        if not local_ok:
            log(f"warm-shell: diagnosis: {diagnose(False, None, None)}")
        return local_ok
    public_ok, busted_ok = _public_checks(
        public_url, markers, timeout, public_attempts, public_delay, log)
    log(f"warm-shell: diagnosis: {diagnose(local_ok, public_ok, busted_ok)}")
    return local_ok and public_ok


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, required=True, help="local Streamlit port")
    parser.add_argument("--host", default="127.0.0.1", help="loopback host (default 127.0.0.1)")
    parser.add_argument(
        "--marker", action="append", required=True, dest="markers",
        help="text that must appear in the served page (repeatable), "
             "e.g. ziondata-shell or 'ziondata link preview'",
    )
    parser.add_argument("--check-only", action="store_true",
                        help="verify markers without starting a session")
    parser.add_argument("--health-attempts", type=int, default=40)
    parser.add_argument("--verify-attempts", type=int, default=20)
    parser.add_argument("--delay", type=float, default=1.0, help="seconds between tries")
    parser.add_argument("--timeout", type=float, default=5.0, help="per-request timeout")
    parser.add_argument("--deadline", type=float, default=75.0,
                        help="overall bound in seconds (ExecStartPost safety)")
    parser.add_argument("--public-url", default=None,
                        help="also raw-fetch this public URL (plain + cache-busted) "
                             "and require the markers there; retries cover edge-cache TTL")
    parser.add_argument("--public-attempts", type=int, default=25)
    parser.add_argument("--public-delay", type=float, default=5.0)
    args = parser.parse_args(argv)
    if args.host not in LOOPBACK_HOSTS:
        print(f"refusing: --host {args.host} is not loopback; warming runs the app "
              "script and is loopback-only", file=sys.stderr)
        return 2
    if not (1 <= args.port <= 65535):
        print(f"refusing: --port {args.port} is not a port", file=sys.stderr)
        return 2
    ok = warm(
        args.host, args.port, args.markers,
        check_only=args.check_only,
        health_attempts=args.health_attempts,
        verify_attempts=args.verify_attempts,
        delay=args.delay,
        timeout=args.timeout,
        deadline=args.deadline,
        public_url=args.public_url,
        public_attempts=args.public_attempts,
        public_delay=args.public_delay,
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
