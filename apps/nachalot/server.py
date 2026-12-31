"""Nachalot Explorer: farmstead (nachala) businesses, yields and comps in Israel.

Standard library only. Serves a static phone-first page plus the curated
research dataset (data.json, as-of date inside). No upstream calls: every
number is dated in the data file and seller income claims are flagged
unverified in the UI.
"""

from __future__ import annotations

import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HOST = os.environ.get("NACHALOT_HOST", "127.0.0.1")
PORT = int(os.environ.get("NACHALOT_PORT", "8840"))

CSP = (
    "default-src 'self'; script-src 'self' 'unsafe-inline'; "
    "style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
    "connect-src 'self'; font-src 'self' data:; "
    "frame-ancestors https://ziondata.link https://www.ziondata.link; "
    "base-uri 'self'; form-action 'self'; object-src 'none'"
)

FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/data.json": ("data.json", "application/json; charset=utf-8"),
    "/robots.txt": ("robots.txt", "text/plain; charset=utf-8"),
    "/sitemap.xml": ("sitemap.xml", "application/xml; charset=utf-8"),
}


def load_meta() -> dict:
    try:
        data = json.loads((ROOT / "data.json").read_text(encoding="utf-8"))
        return data.get("meta", {})
    except Exception:
        return {}


class Handler(BaseHTTPRequestHandler):
    server_version = "ziondata-nachalot/1.0"

    def log_message(self, fmt, *args):  # quiet; systemd journal is enough
        pass

    def _send(self, code, body: bytes, ctype: str, cache="public, max-age=300"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.send_header("Content-Security-Policy", CSP)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "strict-origin-when-cross-origin")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/api/health":
            return self._send(200, b'{"ok": true}', "application/json", "no-store")
        if path == "/api/status":
            meta = load_meta()
            body = json.dumps(
                {"ok": True, "at": (meta.get("as_of") or "") + "T00:00:00+02:00", "as_of": meta.get("as_of"), "stale_after_s": 7776000, "note": "research dataset, refreshed manually"}
            ).encode()
            return self._send(200, body, "application/json", "no-store")
        if path == "/favicon.ico":
            svg = (
                "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'>"
                "<text y='.9em' font-size='90'>🌾</text></svg>"
            ).encode()
            return self._send(200, svg, "image/svg+xml", "public, max-age=86400")
        entry = FILES.get(path)
        if entry is None:
            return self._send(404, b"not found", "text/plain")
        name, ctype = entry
        try:
            body = (ROOT / name).read_bytes()
        except OSError:
            return self._send(404, b"not found", "text/plain")
        self._send(200, body, ctype)

    do_HEAD = do_GET


def main():
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()
