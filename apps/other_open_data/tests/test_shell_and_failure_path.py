"""First-screen shell and the unreachable-source failure path.

The shell is what the page says before JavaScript runs; the failure path
is what a tab says when its source does not answer. Both must be plain,
honest, and offer a way onward (retry / no-JS page) instead of a blank
page or a raw exception. No live APIs: failures are stubbed.
"""

from __future__ import annotations

import ast
import re
import sys
import urllib.error
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import site_polish  # noqa: E402

APP = ROOT / "app.py"


def _tree() -> ast.Module:
    return ast.parse(APP.read_text(encoding="utf-8"))


def _shell_text() -> str:
    for node in _tree().body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "SHELL_TEXT" for t in node.targets
        ):
            return ast.literal_eval(node.value)
    raise AssertionError("SHELL_TEXT not defined in app.py")


def _pure_functions(*names: str) -> dict:
    """Exec named top-level functions from app.py without importing the
    Streamlit app itself (importing it would render the whole page)."""
    wanted = [
        node for node in _tree().body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    assert {n.name for n in wanted} == set(names)
    namespace = {"re": re}
    exec(compile(ast.Module(body=wanted, type_ignores=[]), "app.py", "exec"),
         namespace)
    return namespace


def test_shell_names_topics_source_rules_and_nojs_route():
    text = _shell_text()
    for needle in (
        "live Israeli open-data resources",
        "data.gov.il catalogue",
        "Ben Gurion flight board",
        "arnona rates",
        "IMS weather forecasts",
        "full catalogue",
        "fetches its named official source live",
        "its licence and when it was checked",
        "instead of showing a guess",
        "not authoritative",
        "Love it, Maybe or Skip",
        "/app/static/nojs.html",
        "/app/static/llms.txt",
    ):
        assert needle in text, needle
    # A static shell cannot know today's date or counts; it must not
    # hardcode a year that silently rots.
    assert not re.search(r"\b20\d\d\b", text)


def test_app_passes_shell_and_page_carries_loading_retry_and_noscript():
    source = APP.read_text(encoding="utf-8")
    assert "shell=SHELL_TEXT" in source
    preview = site_polish.Preview(
        title="Other — Israel open data playground",
        description="Browse Israel's open-data resources side by side.",
        url="https://other.ziondata.link",
        shell=_shell_text(),
    )
    page = site_polish.inject(
        '<!doctype html><html><head><title>Streamlit</title></head>'
        '<body><div id="root"></div></body></html>',
        preview,
    )
    assert "<title>Other — Israel open data playground</title>" in page
    assert "ziondata-shell" in page
    assert "live Israeli open-data resources" in page
    assert "Loading" in page and "try again" in page
    assert "<noscript>" in page


def test_failure_message_is_plain_for_each_failure_kind():
    failure_message = _pure_functions("failure_message")["failure_message"]
    cases = {
        "TimeoutError: timed out": "did not answer in time",
        "URLError: <urlopen error timed out>": "did not answer in time",
        "HTTPError: HTTP Error 503: Service Unavailable": "HTTP 503",
        "URLError: <urlopen error [Errno 111] Connection refused>":
            "could not be reached",
        # Combined with the fetch-allowlist slice: its 8 MiB cap wording.
        "ValueError: response over 8388608 bytes; refusing":
            "far more data than this page will load",
        "ValueError: fetch refused (host not allowlisted): 'evil.example'":
            "somewhere it will not fetch from",
        "JSONDecodeError: Expecting value: line 1 column 1 (char 0)":
            "could not read",
    }
    for err, needle in cases.items():
        msg = failure_message("The IMS weather feed", err)
        assert needle in msg, (err, msg)
        assert "rather than a guess or old figures" in msg
        assert "The other tabs still work" in msg
        # No raw exception text in the visitor-facing sentence.
        assert "urlopen" not in msg and "Traceback" not in msg


def test_stubbed_dead_source_flows_through_safe_to_plain_message():
    fns = _pure_functions("safe", "failure_message")

    def dead_source():
        raise urllib.error.URLError("Connection refused")

    data, err = fns["safe"](dead_source)
    assert data is None and err.startswith("URLError")
    msg = fns["failure_message"]("data.gov.il", err)
    assert msg.startswith("data.gov.il could not be reached")


def test_fetch_cap_is_the_allowlist_cap():
    # Combined slice: the allowlist fetch path caps bodies at 8 MiB;
    # the shell slice's separate 20 MB reader was superseded by it.
    source = APP.read_text(encoding="utf-8")
    assert "MAX_FETCH_BYTES = 8 * 1024 * 1024" in source
    assert "r.read(MAX_FETCH_BYTES + 1)" in source
    assert "_read_capped" not in source
    assert "20_000_000" not in source


def test_every_tab_failure_uses_the_shared_retry_surface():
    source = APP.read_text(encoding="utf-8")
    # 17 source_error call sites (one per fetch failure) plus its def;
    # the alerts tab keeps its own safety wording pointing at the
    # official Pikud HaOref app.
    assert source.count("source_error(") >= 18
    assert '"↻ Try again"' in source
    assert "Technical detail:" in source
    # No tab still dumps a raw exception as its only failure message.
    assert "unreachable — {err}" not in source
    assert "unreachable right now — {err}" not in source
    # Fetches are time-bounded, size-capped and labelled while loading,
    # so a slow source shows a named spinner, not a blank tab.
    assert "timeout=FETCH_TIMEOUT" in source
    assert "MAX_FETCH_BYTES + 1" in source
    assert source.count('show_spinner="Fetching live data') == 2
