"""Fixes every Streamlit app on ziondata.link shares: link previews and phone map hover boxes.

Link previews. Streamlit serves one static index.html for every app, titled "Streamlit" and with
no description; the app's own title is only set later, by JavaScript. WhatsApp, Slack, Facebook,
X and iMessage don't run JavaScript, so a shared link showed "Streamlit". `apply()` makes this
process serve that page with the app's own title, description and Open Graph tags. It does so by
wrapping Starlette's FileResponse for Streamlit's index.html only; every other file is untouched.
The page script calls it, so after a restart it takes effect once the first visitor has opened
the app; until then a shared link still shows "Streamlit".

First-screen shell. That same index.html is blank until the app's JavaScript runs, so on a slow
connection (or with JavaScript off, or read as plain text) a visitor saw nothing at all. A
Preview may carry `shell` text: plain paragraphs saying what the app shows and where its data
comes from. `inject()` puts them, with a loading line, a retry link and a no-JavaScript note,
inside Streamlit's <div id="root">, which the app replaces when it renders; a CSS rule hides
the shell if the app renders beside it instead. Apps that pass no shell are served as before.

Phone menus. Tabs, pills and segmented choices wrap instead of scrolling sideways, so every
category stays visible at 360px. Phone hover boxes. deck.gl draws a map's hover box at the finger, up to ~360px wide, so on a
narrow phone it ran off the right of the screen. On screens up to 640px wide the box is pinned to
the bottom of the map instead, full width, and scrolls if it is long.

This file is copied into each app folder (each app is built and run on its own). Keep the copies
identical: buses/tests/test_site_polish.py checks.
"""

from __future__ import annotations

import hashlib
import html
import logging
import os
import re
from dataclasses import dataclass

_LOG = logging.getLogger(__name__)

# Marks a page that already carries our tags, so a page is never tagged twice.
MARK = "<!-- ziondata link preview -->"

_TITLE = re.compile(r"<title>.*?</title>", re.IGNORECASE | re.DOTALL)
_HEAD_END = re.compile(r"</head>", re.IGNORECASE)
# Response headers that describe the file on disk, not the page we send.
_FILE_HEADERS = {
    "content-length",
    "content-type",
    "content-range",
    "accept-ranges",
    "etag",
    "last-modified",
}

PHONE_CSS = """
<style>
/* Menus and options: tabs, pills and segmented choices wrap onto the next line on a
   narrow phone instead of scrolling sideways, so every category stays visible and
   the current one can be seen without swiping. */
@media (max-width: 640px) {
  [data-testid='stTabs'] [role='tablist'] { flex-wrap: wrap !important; height: auto !important;
    row-gap: 2px; overflow-x: visible !important; }
  [data-testid='stTabs'] [role='tab'] { min-height: 40px; }
  [data-testid='stButtonGroup'] > div, [data-testid='stButtonGroup'] [role='radiogroup'] {
    flex-wrap: wrap !important; overflow-x: visible !important; row-gap: 6px; }
  [data-testid='stTopNav'] nav, [data-testid='stHeader'] nav { flex-wrap: wrap !important; }
}

/* Phones: deck.gl draws the map's hover box at the finger and it ran off the right of the screen.
   Pin it to the bottom of the map instead, full width, scrolling if long. */
@media (max-width: 640px) {
  [data-testid='stDeckGlJsonChart'] .deck-widget-container {
    position: absolute !important; inset: 0; width: 100%; height: 100%; pointer-events: none; }
  [data-testid='stDeckGlJsonChart'] .deck-tooltip {
    transform: none !important; top: auto !important; bottom: 8px !important;
    left: 8px !important; right: 8px !important; margin: 0 !important;
    width: auto !important; max-width: none !important; max-height: 55% !important;
    overflow: auto !important; overflow-wrap: anywhere; box-sizing: border-box; }
}
</style>
"""


@dataclass(frozen=True)
class Preview:
    """What a shared link to this app shows, and optionally what the page itself
    says before the app's JavaScript runs (`shell`: plain paragraphs, blank line
    between them; empty means no shell)."""

    title: str
    description: str
    url: str  # the site's address, e.g. "https://bus.ziondata.link"
    site_name: str = "ziondata.link"
    locale: str = "en_IL"
    shell: str = ""


def page_url(preview: Preview, path: str = "/") -> str:
    """The address a preview points at: the site plus the page that was asked for."""
    path = path if path.startswith("/") else "/" + path
    return preview.url.rstrip("/") + path


def head_tags(preview: Preview, path: str = "/") -> str:
    """The <title> and meta tags for `preview`, every value escaped."""

    def esc(value: str) -> str:
        return html.escape(value, quote=True)

    title, desc, url = esc(preview.title), esc(preview.description), esc(page_url(preview, path))
    tags = [
        MARK,
        f"<title>{title}</title>",
        f'<meta name="description" content="{desc}" />',
        '<meta property="og:type" content="website" />',
        f'<meta property="og:site_name" content="{esc(preview.site_name)}" />',
        f'<meta property="og:locale" content="{esc(preview.locale)}" />',
        f'<meta property="og:title" content="{title}" />',
        f'<meta property="og:description" content="{desc}" />',
        f'<meta property="og:url" content="{url}" />',
        '<meta name="twitter:card" content="summary" />',
        f'<meta name="twitter:title" content="{title}" />',
        f'<meta name="twitter:description" content="{desc}" />',
    ]
    return "\n    ".join(tags)


def shell_html(preview: Preview) -> str:
    """The static first screen: title, the shell paragraphs, a loading line with a
    retry link (empty href reloads the current address, query string included),
    and a no-JavaScript note. All text escaped; inline styles only, in the
    shared dark theme colours, so it needs no stylesheet to be readable."""
    esc = lambda value: html.escape(value, quote=True)  # noqa: E731
    paragraphs = "".join(
        f'<p style="line-height:1.5;margin:0 0 1rem">{esc(p.strip())}</p>'
        for p in preview.shell.split("\n\n")
        if p.strip()
    )
    title = esc(preview.title)
    return (
        '<main id="ziondata-shell" style="max-width:44rem;margin:0 auto;padding:2.5rem 1rem;'
        "font-family:system-ui,-apple-system,'Segoe UI',sans-serif;"
        'color:#efefef;background:#0b0b0b">'
        # If the app renders beside the shell instead of replacing it, hide it.
        # (The style lives inside the shell: as a #root child it would match
        # the :not() itself and hide the shell before the app even loads.)
        "<style>#root:has(> :not(#ziondata-shell)) #ziondata-shell{display:none}</style>"
        f'<h1 style="font-size:1.9rem;line-height:1.15;margin:0 0 .75rem">{title}</h1>'
        f"{paragraphs}"
        '<p role="status" style="color:#a6a6a6;margin:0">Loading\u2026 '
        'If this does not load, <a href="" style="color:#efefef">try again</a>.</p>'
        f"<noscript><p style=\"line-height:1.5;margin:1rem 0 0\">{title} needs JavaScript "
        "to show its live data. Turn it on, then reload this page.</p></noscript>"
        "</main>"
    )


_ROOT = '<div id="root">'


def inject(page: str, preview: Preview, path: str = "/") -> str:
    """`page` with its <title> replaced by our title and meta tags (added before </head> if it
    has no title), and the static shell inside <div id="root"> when the preview carries one.
    A page that already has them, or has no <head>, is returned unchanged."""
    if MARK in page:
        return page
    tags = head_tags(preview, path)
    if _TITLE.search(page):
        page = _TITLE.sub(lambda _m: tags, page, count=1)
    elif _HEAD_END.search(page):
        page = _HEAD_END.sub(lambda _m: tags + "\n  </head>", page, count=1)
    else:
        return page
    if preview.shell.strip() and _ROOT in page:
        page = page.replace(_ROOT, _ROOT + shell_html(preview), 1)
    return page


def streamlit_index() -> str | None:
    """Where the installed Streamlit keeps the page it serves for every address."""
    try:
        import streamlit
    except ImportError:
        return None
    path = os.path.join(os.path.dirname(streamlit.__file__), "static", "index.html")
    return os.path.realpath(path) if os.path.isfile(path) else None


class _State:
    preview: Preview | None = None
    index_path: str | None = None
    page: str | None = None  # the original index.html, read once


def _etag(body: bytes) -> str:
    """Strong validator for the exact bytes we send (injected page, not the file)."""
    return '"' + hashlib.sha256(body).hexdigest() + '"'


def _none_match_matches(header: str | None, etag: str) -> bool:
    """If-None-Match against our ETag, weak comparison as HTTP requires."""
    if not header:
        return False
    tags = [tag.strip().removeprefix("W/") for tag in header.split(",")]
    return "*" in tags or etag in tags


def _request_header(scope, name: str) -> str | None:
    for key, value in scope.get("headers") or []:
        if key.decode("latin-1").lower() == name:
            return value.decode("latin-1")
    return None


def _injected_body(preview: Preview, scope) -> str | None:
    try:
        if _State.page is None:
            with open(_State.index_path, encoding="utf-8") as f:
                _State.page = f.read()
    except (OSError, TypeError):
        return None
    return inject(_State.page, preview, scope.get("path") or "/")


def _index_response(body: str, scope, base_headers):
    """The injected page with validators that describe it, not the file on disk.

    No Last-Modified is emitted and If-Modified-Since is ignored: the file's
    mtime says nothing about the injected title/shell, and answering 304 to
    it let an edge cache keep a pre-injection bare-"Streamlit" body forever.
    A matching If-None-Match (our ETag) is the only 304.
    """
    from starlette.responses import Response

    data = body.encode("utf-8")
    etag = _etag(data)
    headers = {k: v for k, v in base_headers.items() if k.lower() not in _FILE_HEADERS}
    headers["etag"] = etag
    headers["cache-control"] = "no-cache"
    if scope.get("method") in {"GET", "HEAD"} and _none_match_matches(
        _request_header(scope, "if-none-match"), etag
    ):
        return Response(
            status_code=304, headers={"etag": etag, "cache-control": "no-cache"}
        )
    return Response(data, status_code=200, headers=headers, media_type="text/html")


def install_preview(preview: Preview, index_path: str | None = None) -> bool:
    """Serve Streamlit's index.html with `preview`'s tags from now on, in this process.

    Safe to call on every rerun: the patch goes in once, and the latest preview is used.
    Returns False (and changes nothing) if this Streamlit doesn't serve pages through Starlette.
    """
    _State.preview = preview
    try:
        from starlette.responses import FileResponse
        from starlette.staticfiles import StaticFiles
    except ImportError:
        _LOG.info("Link previews off: Starlette isn't installed.")
        return False
    if getattr(FileResponse, "_ziondata_preview", False):
        return True
    index = index_path or streamlit_index()
    if index is None:
        _LOG.info("Link previews off: Streamlit's index.html wasn't found.")
        return False
    _State.index_path = os.path.realpath(index)
    original = FileResponse.__call__

    def is_index(response: FileResponse) -> bool:
        path = str(response.path)
        if not path.endswith("index.html"):
            return False
        return os.path.realpath(path) == _State.index_path

    async def __call__(self, scope, receive, send):  # noqa: N807 (the method it replaces)
        preview = _State.preview
        if (
            preview is None
            or scope.get("type") != "http"
            or self.status_code != 200
            or not is_index(self)
        ):
            return await original(self, scope, receive, send)
        body = _injected_body(preview, scope)
        if body is None:
            return await original(self, scope, receive, send)
        response = _index_response(body, scope, self.headers)
        return await response(scope, receive, send)

    FileResponse.__call__ = __call__
    FileResponse._ziondata_preview = True

    # StaticFiles.file_response answers conditional requests against the
    # file's own ETag/Last-Modified before FileResponse.__call__ ever runs,
    # so the index must be intercepted here too; every other file keeps
    # stock behaviour (hashed assets keep their long caching).
    original_file_response = StaticFiles.file_response

    def file_response(self, full_path, stat_result, scope, status_code=200):
        preview = _State.preview
        if (
            preview is None
            or status_code != 200
            or os.path.realpath(str(full_path)) != _State.index_path
        ):
            return original_file_response(self, full_path, stat_result, scope, status_code)
        body = _injected_body(preview, scope)
        if body is None:
            return original_file_response(self, full_path, stat_result, scope, status_code)
        return _index_response(body, scope, {})

    StaticFiles.file_response = file_response
    StaticFiles._ziondata_preview = True
    return True


def apply(preview: Preview) -> None:
    """Call right after st.set_page_config: link previews, plus the phone hover-box CSS."""
    import streamlit as st

    try:
        install_preview(preview)
    except Exception:  # a preview must never take the app down
        _LOG.exception("Link previews off: couldn't install.")
    st.markdown(PHONE_CSS, unsafe_allow_html=True)
