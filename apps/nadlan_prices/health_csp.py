"""A real /health answer, honest 404s, and a Content-Security-Policy.

Streamlit serves its index.html for every unknown address, so /health,
/healthz and /anything-at-all all answered 200 with the app shell: a
monitor checking /health could not tell a working app from a typo, and
the page carried no CSP of its own.

serve.py installs this before Streamlit starts. It wraps Starlette's
FileResponse (the same seam site_polish uses for the static shell):

- /health and /healthz answer plain JSON: status ok, plus the data
  freshness already published in static/freshness.json (when the price
  crawl ran and whether it is past its stale window). No secrets, no
  paths. Streamlit's own /_stcore/health is untouched.
- An unknown address that would have fallen back to the index shell
  answers 404 instead. The app itself lives at / (sections are query
  parameters), and Streamlit's own routes (/_stcore/..., /static/...,
  /app/static/...) never reach this wrapper as the index, so they are
  untouched, websockets included.
- The index page (and the health/404 answers) carry a CSP. Streamlit's
  front end needs inline scripts/styles (its boot script, emotion styles
  and the app's own CSS; removing 'unsafe-inline' logs CSP violations and
  breaks styling, verified rendered locally), so script-src/style-src
  keep 'unsafe-inline'. 'unsafe-eval' is NOT included: home and the
  Sales & streets map rendered with zero CSP violations without it.
  Everything else is pinned down: default-src 'self', no objects, no
  framing, forms and base URI same-origin, and network/image/font
  sources limited to this origin, the Google Fonts the theme loads and
  the CARTO/OpenStreetMap basemap tiles the maps draw.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path

_LOG = logging.getLogger(__name__)

HEALTH_PATHS = {"/health", "/health/", "/healthz", "/healthz/"}
# Addresses that may legitimately serve the app shell. Sections, towns
# and every other view are query parameters on /.
INDEX_PATHS = {"/", "/index.html"}

CSP = "; ".join(
    [
        "default-src 'self'",
        # Streamlit's bundled front end: inline boot script and emotion
        # styles need 'unsafe-inline' (verified rendered locally, with
        # and without); no eval anywhere in the tested views.
        "script-src 'self' 'unsafe-inline' blob:",
        "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com",
        "font-src 'self' data: https://fonts.gstatic.com",
        "img-src 'self' data: blob: https://*.basemaps.cartocdn.com"
        " https://tile.openstreetmap.org https://*.tile.openstreetmap.org",
        # The app websocket is same-origin (ws:/wss: for the tunnel);
        # basemap style/tiles and the theme font are the only fetches.
        "connect-src 'self' ws: wss: https://basemaps.cartocdn.com"
        " https://*.basemaps.cartocdn.com https://fonts.googleapis.com"
        " https://fonts.gstatic.com",
        "worker-src 'self' blob:",
        "frame-src 'self' blob: data:",
        "media-src 'self' data: blob:",
        "manifest-src 'self'",
        "object-src 'none'",
        "base-uri 'self'",
        "form-action 'self'",
        "frame-ancestors 'none'",
    ]
)

_FRESHNESS = Path(__file__).resolve().parent / "static" / "freshness.json"


def health_payload(now: datetime | None = None) -> dict:
    """Status plus published data freshness; never raises, never secrets."""
    payload: dict = {"status": "ok", "data_at": None, "data_stale": None}
    try:
        published = json.loads(_FRESHNESS.read_text(encoding="utf-8"))
        at = published.get("at")
        stale_after = published.get("stale_after_s")
        if isinstance(at, str) and len(at) <= 64:
            payload["data_at"] = at
            if isinstance(stale_after, (int, float)) and stale_after > 0:
                when = datetime.fromisoformat(at)
                if when.tzinfo is None:
                    when = when.replace(tzinfo=UTC)
                age = ((now or datetime.now(UTC)) - when).total_seconds()
                payload["data_stale"] = age > stale_after
    except (OSError, ValueError, TypeError):
        pass
    return payload


def _is_index(response) -> bool:
    return str(getattr(response, "path", "")).endswith("index.html")


async def _answer(scope, send, status: int, body: bytes, media_type: str) -> None:
    headers = [
        (b"content-type", media_type.encode("latin-1")),
        (b"content-length", str(len(body)).encode("latin-1")),
        (b"cache-control", b"no-store"),
        (b"content-security-policy", CSP.encode("latin-1")),
        (b"x-content-type-options", b"nosniff"),
    ]
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send(
        {
            "type": "http.response.body",
            "body": b"" if scope.get("method") == "HEAD" else body,
        }
    )


def install() -> bool:
    """Wrap FileResponse with health/404/CSP handling. Safe to call twice.

    Returns False (and changes nothing) if Starlette isn't available.
    Install after site_polish.install_preview so this wrapper is outermost
    and sees the request path before the shell is served.
    """
    try:
        from starlette.responses import FileResponse, Response
        from starlette.staticfiles import StaticFiles
    except ImportError:
        _LOG.info("Health/CSP off: Starlette isn't installed.")
        return False
    if getattr(FileResponse, "_nadlan_health_csp", False):
        return True
    original = FileResponse.__call__

    async def __call__(self, scope, receive, send):  # noqa: N807 (the method it replaces)
        if scope.get("type") != "http":
            return await original(self, scope, receive, send)
        path = scope.get("path") or "/"
        if path in HEALTH_PATHS:
            if scope.get("method") not in {"GET", "HEAD"}:
                return await _answer(scope, send, 405, b"Method not allowed\n", "text/plain")
            body = (json.dumps(health_payload()) + "\n").encode("utf-8")
            return await _answer(scope, send, 200, body, "application/json")
        if _is_index(self) and self.status_code == 200:
            if path not in INDEX_PATHS:
                return await _answer(scope, send, 404, b"Not found\n", "text/plain")

            async def send_with_csp(message):
                if message["type"] == "http.response.start":
                    headers = [
                        (k, v)
                        for k, v in message.get("headers") or []
                        if k.lower() != b"content-security-policy"
                    ]
                    headers.append((b"content-security-policy", CSP.encode("latin-1")))
                    headers.append((b"x-content-type-options", b"nosniff"))
                    message = {**message, "headers": headers}
                await send(message)

            return await original(self, scope, receive, send_with_csp)
        return await original(self, scope, receive, send)

    FileResponse.__call__ = __call__
    FileResponse._nadlan_health_csp = True

    # The root page itself is served by StaticFiles.file_response (which
    # site_polish also intercepts), bypassing FileResponse.__call__ -- the
    # CSP and 404 rules must apply there too.
    if not getattr(StaticFiles, "_nadlan_health_csp", False):
        original_file_response = StaticFiles.file_response

        def file_response(self, full_path, stat_result, scope, status_code=200):
            path = scope.get("path") or "/"
            if str(full_path).endswith("index.html") and status_code == 200:
                if path in HEALTH_PATHS:
                    return Response(
                        json.dumps(health_payload()) + "\n",
                        media_type="application/json",
                        headers={
                            "cache-control": "no-store",
                            "content-security-policy": CSP,
                            "x-content-type-options": "nosniff",
                        },
                    )
                if path not in INDEX_PATHS:
                    return Response(
                        "Not found\n",
                        status_code=404,
                        media_type="text/plain",
                        headers={
                            "cache-control": "no-store",
                            "content-security-policy": CSP,
                            "x-content-type-options": "nosniff",
                        },
                    )
                response = original_file_response(
                    self, full_path, stat_result, scope, status_code
                )
                response.headers["content-security-policy"] = CSP
                response.headers["x-content-type-options"] = "nosniff"
                return response
            return original_file_response(self, full_path, stat_result, scope, status_code)

        StaticFiles.file_response = file_response
        StaticFiles._nadlan_health_csp = True
    return True
