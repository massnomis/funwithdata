"""other_open_data: fetch allowlist, size cap, literal search, CSV safety.

Visitor input (search text, SQL, city key) is quoted into fixed-host
URLs; these tests pin that the server-side fetcher itself refuses
non-allowlisted hosts (including via redirect), caps response size,
treats search text as a literal substring, and neutralises
spreadsheet formula injection in downloaded CSVs. No network: the
pure helpers are lifted out of app.py by AST so importing the
Streamlit shell is not needed.
"""

from __future__ import annotations

import ast
import re
import urllib.parse
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
APP = (ROOT / "app.py").read_text(encoding="utf-8")


def _helpers() -> dict:
    tree = ast.parse(APP)
    wanted = {"ALLOWED_FETCH_HOSTS", "MAX_FETCH_BYTES",
              "check_fetch_url", "csv_safe_value"}
    nodes = [n for n in tree.body
             if (isinstance(n, ast.Assign)
                 and any(getattr(t, "id", None) in wanted for t in n.targets))
             or (isinstance(n, ast.FunctionDef) and n.name in wanted)]
    assert len(nodes) == len(wanted), [getattr(n, "name", "?") for n in nodes]
    ns = {"urllib": __import__("urllib")}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "app.py", "exec"), ns)
    return ns


H = _helpers()


def test_every_fetched_host_is_allowlisted_and_no_extras_are_fetched():
    fetched = set()
    for m in re.finditer(r'https://([A-Za-z0-9._-]+)', APP):
        fetched.add(m.group(1))
    # Link-out / credit hosts are never fetched server-side.
    link_only = {"github.com", "api.govmap.gov.il", "other.ziondata.link"}
    assert fetched - link_only <= H["ALLOWED_FETCH_HOSTS"], fetched
    assert "127.0.0.1" not in H["ALLOWED_FETCH_HOSTS"]
    assert "localhost" not in H["ALLOWED_FETCH_HOSTS"]


@pytest.mark.parametrize("url", [
    "http://data.gov.il/api",                      # not https
    "https://127.0.0.1:8810/_stcore/health",       # loopback SSRF
    "https://169.254.169.254/latest/meta-data/",   # cloud metadata
    "https://data.gov.il.evil.example/api",        # lookalike suffix
    "https://user:pass@data.gov.il/api",           # credentials in URL
    "file:///etc/passwd",
])
def test_fetch_refuses_non_allowlisted_urls(url):
    with pytest.raises(ValueError):
        H["check_fetch_url"](url)


def test_fetch_allows_named_sources():
    for host in H["ALLOWED_FETCH_HOSTS"]:
        assert H["check_fetch_url"](f"https://{host}/x?q=1")


def test_redirect_and_size_cap_are_enforced_in_the_fetcher():
    body = APP.split("def _fetch_bytes(url):", 1)[1].split("\n\n", 1)[0]
    assert "check_fetch_url(r.geturl())" in body
    assert "MAX_FETCH_BYTES + 1" in body
    assert 0 < H["MAX_FETCH_BYTES"] <= 16 * 1024 * 1024


def test_visitor_search_is_literal_not_regex():
    # A "[" or "(a+)+$" in the search box must not crash or hang a tab.
    assert APP.count("regex=False") >= 3
    assert ".str.contains(q, na=False)" not in APP
    assert ".str.contains(q, case=False, na=False)" not in APP


@pytest.mark.parametrize("value,expected", [
    ("=2+2", "'=2+2"), ("+cmd", "'+cmd"), ("-2+2", "'-2+2"),
    ("@SUM(A1)", "'@SUM(A1)"), ("  =x", "'  =x"),
    ("plain text", "plain text"), ("", ""), (7, 7), (-3.5, -3.5),
    (None, None),
])
def test_csv_formula_injection_neutralised(value, expected):
    assert H["csv_safe_value"](value) == expected


def test_download_csv_uses_csv_safe_and_verdicts_stay_in_session():
    body = APP.split("def download_csv(df, name, licence):", 1)[1].split("\ndef ", 1)[0]
    assert "csv_safe(df).to_csv" in body
    # Marks are session state only: no file/db write of verdicts.
    assert 'st.session_state.setdefault("verdicts", {})' in APP
    assert "verdicts" not in re.findall(r"open\(([^)]*)\)", APP).__str__()
    cfg = (ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8")
    assert "gatherUsageStats = false" in cfg
