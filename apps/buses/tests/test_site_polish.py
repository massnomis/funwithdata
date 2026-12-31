"""Link previews and phone hover boxes (site_polish.py, shared by the five Streamlit apps)."""

import asyncio
from pathlib import Path

import pytest
import site_polish
from site_polish import MARK, PHONE_CSS, Preview, head_tags, inject, page_url, shell_html

REPO = Path(__file__).resolve().parents[3]
APPS = ["buses", "supermarkets", "flight_radar", "nadlan_prices", "mapping_aliyah", "weather_streamlit"]
PREVIEW = Preview(
    title="Zion Transport · Israel's transit, live",
    description='Buses "now" & <later>',
    url="https://bus.ziondata.link/",
)
STREAMLIT_PAGE = (
    '<!doctype html><html lang="en"><head><meta charset="UTF-8" />'
    '<title>Streamlit</title><script src="./static/js/index.js"></script></head>'
    '<body><div id="root"></div></body></html>'
)


def test_every_app_has_the_same_copy():
    copies = {
        app: (REPO / "apps" / app / "site_polish.py").read_text(encoding="utf-8") for app in APPS
    }
    assert len(set(copies.values())) == 1, "site_polish.py copies differ: " + ", ".join(APPS)


@pytest.mark.parametrize("app", APPS)
def test_every_app_calls_it_after_page_config(app):
    source = (REPO / "apps" / app / "app.py").read_text(encoding="utf-8")
    assert "site_polish.apply(" in source
    assert source.index("st.set_page_config(") < source.index("site_polish.apply(")


def test_page_url_joins_site_and_path():
    assert page_url(PREVIEW) == "https://bus.ziondata.link/"
    assert page_url(PREVIEW, "/Routes") == "https://bus.ziondata.link/Routes"
    assert page_url(PREVIEW, "history") == "https://bus.ziondata.link/history"


def test_head_tags_escape_every_value():
    tags = head_tags(PREVIEW, '/x"y')
    assert "<later>" not in tags and '"now"' not in tags
    assert "&quot;now&quot; &amp; &lt;later&gt;" in tags
    assert 'content="https://bus.ziondata.link/x&quot;y"' in tags
    assert "<title>Zion Transport · Israel&#x27;s transit, live</title>" in tags
    for name in ("og:title", "og:description", "og:url", "og:site_name", "twitter:card"):
        assert name in tags


def test_inject_replaces_streamlits_title_once():
    page = inject(STREAMLIT_PAGE, PREVIEW, "/Routes")
    assert "<title>Streamlit</title>" not in page
    assert page.count("<title>") == 1
    assert 'property="og:url" content="https://bus.ziondata.link/Routes"' in page
    assert page.index(MARK) < page.index("</head>")
    assert inject(page, PREVIEW, "/other") == page  # already done: unchanged


def test_inject_without_title_adds_before_head_end_and_leaves_other_pages():
    page = inject("<html><head></head><body></body></html>", PREVIEW)
    assert page.index("og:title") < page.index("</head>")
    assert inject("plain text", PREVIEW) == "plain text"


def test_phone_css_only_applies_on_narrow_screens():
    css = PHONE_CSS.split("<style>", 1)[1].split("*/", 1)[1].strip()
    assert css.startswith("@media (max-width: 640px)")
    assert ".deck-tooltip" in PHONE_CSS and "bottom: 8px" in PHONE_CSS


def _serve(response, path, headers=None):
    sent = []

    # Starlette's FileResponse waits for a disconnect event after the body is sent;
    # returning "http.request" forever made this test spin without ending.
    done = asyncio.Event()
    delivered = False

    async def receive():
        nonlocal delivered
        if not delivered:
            delivered = True
            return {"type": "http.request", "body": b"", "more_body": False}
        await done.wait()  # the client stays connected until the body is sent
        return {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)
        if message["type"] == "http.response.body" and not message.get("more_body", False):
            done.set()

    scope = {
        "type": "http",
        "method": "GET",
        "path": path,
        "headers": [(k.lower().encode(), v.encode()) for k, v in (headers or {}).items()],
    }
    asyncio.run(asyncio.wait_for(response(scope, receive, send), timeout=10))
    start = next(m for m in sent if m["type"] == "http.response.start")
    body = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
    return start, body.decode("utf-8")


def test_streamlits_index_is_served_with_the_preview(tmp_path, monkeypatch):
    responses = pytest.importorskip("starlette.responses")
    FileResponse = responses.FileResponse
    monkeypatch.setattr(FileResponse, "__call__", FileResponse.__call__)
    monkeypatch.setattr(FileResponse, "_ziondata_preview", False, raising=False)
    monkeypatch.setattr(site_polish._State, "page", None)
    monkeypatch.setattr(site_polish._State, "index_path", None)
    index = tmp_path / "static" / "index.html"
    index.parent.mkdir()
    index.write_text(STREAMLIT_PAGE, encoding="utf-8")
    other = tmp_path / "static" / "other.html"
    other.write_text("<html><head><title>Other</title></head></html>", encoding="utf-8")

    assert site_polish.install_preview(PREVIEW, str(index))
    assert site_polish.install_preview(PREVIEW, str(index))  # second call: no second patch

    start, body = _serve(FileResponse(str(index)), "/history")
    assert start["status"] == 200
    headers = {k.decode(): v.decode() for k, v in start["headers"]}
    assert headers["content-type"].startswith("text/html")
    assert int(headers["content-length"]) == len(body.encode("utf-8"))
    assert "<title>Streamlit</title>" not in body
    assert 'content="https://bus.ziondata.link/history"' in body
    assert '<div id="root"></div>' in body

    _, other_body = _serve(FileResponse(str(other)), "/other.html")
    assert "<title>Other</title>" in other_body and MARK not in other_body


SHELL_PREVIEW = Preview(
    title="Sky Radar · Israel and worldwide",
    description="Flights, live.",
    url="https://flights.ziondata.link",
    shell="Every flight in the air.\n\nLive positions come from adsb.lol & friends <here>.",
)


def test_shell_is_inside_root_with_retry_and_noscript():
    page = inject(STREAMLIT_PAGE, SHELL_PREVIEW, "/")
    root_at = page.index('<div id="root">')
    shell_at = page.index('id="ziondata-shell"')
    assert root_at < shell_at  # inside #root, so the app replaces it on render
    assert "Every flight in the air." in page
    assert "adsb.lol &amp; friends &lt;here&gt;" in page  # shell text is escaped
    assert "try again" in page and "<noscript>" in page
    assert "needs JavaScript" in page
    assert page.count('id="ziondata-shell"') == 1
    assert inject(page, SHELL_PREVIEW, "/") == page  # already done: unchanged


def test_no_shell_means_no_shell_markup():
    page = inject(STREAMLIT_PAGE, PREVIEW, "/")
    assert "ziondata-shell" not in page
    assert '<div id="root"></div>' in page


def test_shell_html_hides_itself_once_the_app_renders_beside_it():
    assert "#root:has(> :not(#ziondata-shell)) #ziondata-shell{display:none}" in shell_html(
        SHELL_PREVIEW
    )


def test_index_validators_describe_the_injected_page(tmp_path, monkeypatch):
    """Conditional requests must be answered against the injected bytes.

    Regression: StaticFiles used to answer If-Modified-Since against the
    index.html file mtime, so a cache holding the old bare-"Streamlit" body
    revalidated as 304 forever after the preview started being injected.
    """
    responses = pytest.importorskip("starlette.responses")
    staticfiles = pytest.importorskip("starlette.staticfiles")
    FileResponse, StaticFiles = responses.FileResponse, staticfiles.StaticFiles
    monkeypatch.setattr(FileResponse, "__call__", FileResponse.__call__)
    monkeypatch.setattr(FileResponse, "_ziondata_preview", False, raising=False)
    monkeypatch.setattr(StaticFiles, "file_response", StaticFiles.file_response)
    monkeypatch.setattr(StaticFiles, "_ziondata_preview", False, raising=False)
    monkeypatch.setattr(site_polish._State, "page", None)
    monkeypatch.setattr(site_polish._State, "index_path", None)
    monkeypatch.setattr(site_polish._State, "preview", None)
    static = tmp_path / "static"
    static.mkdir()
    index = static / "index.html"
    index.write_text(STREAMLIT_PAGE, encoding="utf-8")
    other = static / "other.html"
    other.write_text("<html><head><title>Other</title></head></html>", encoding="utf-8")

    assert site_polish.install_preview(SHELL_PREVIEW, str(index))
    handler = StaticFiles(directory=str(static), html=True)

    def fetch(path, headers=None, file=index):
        scope = {
            "type": "http",
            "method": "GET",
            "path": path,
            "headers": [(k.lower().encode(), v.encode()) for k, v in (headers or {}).items()],
        }
        response = handler.file_response(str(file), file.stat(), scope)
        return _serve(response, path, headers)

    start, body = fetch("/")
    headers = {k.decode(): v.decode() for k, v in start["headers"]}
    assert start["status"] == 200 and "<title>Streamlit</title>" not in body
    etag = headers["etag"]
    assert etag.startswith('"') and not etag.startswith('W/"')  # strong
    assert "last-modified" not in headers
    assert headers["cache-control"] == "no-cache"

    # Matching validator (exact, weak, or *) is the only 304, with no body.
    for value in (etag, f"W/{etag}", "*"):
        start, body = fetch("/", {"If-None-Match": value})
        assert start["status"] == 304 and body == ""
        assert {k.decode(): v.decode() for k, v in start["headers"]}["etag"] == etag

    # A stale validator gets the new body, never a 304.
    start, body = fetch("/", {"If-None-Match": '"stale"'})
    assert start["status"] == 200 and "ziondata-shell" in body

    # The old file-mtime validator must not 304 the injected page.
    start, body = fetch("/", {"If-Modified-Since": "Wed, 23 Dec 2026 09:17:20 GMT"})
    assert start["status"] == 200 and "ziondata-shell" in body

    # Changing the shell changes the ETag; the old ETag no longer matches.
    changed = Preview(
        title=SHELL_PREVIEW.title,
        description=SHELL_PREVIEW.description,
        url=SHELL_PREVIEW.url,
        shell="Different shell text.",
    )
    assert site_polish.install_preview(changed, str(index))
    start, body = fetch("/", {"If-None-Match": etag})
    headers = {k.decode(): v.decode() for k, v in start["headers"]}
    assert start["status"] == 200 and "Different shell text." in body
    assert headers["etag"] != etag

    # Non-index files keep stock conditional behaviour.
    start, _ = fetch(
        "/other.html",
        {"If-Modified-Since": "Wed, 01 Jan 2098 00:00:00 GMT"},
        file=other,
    )
    assert start["status"] == 304
