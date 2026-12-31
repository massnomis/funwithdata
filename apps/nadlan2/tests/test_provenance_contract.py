"""Provenance and shell contract for nadlan2 (standard library only).

The static shell in index.html hard-codes the national headline so a
visitor (or a text reader) sees a real, dated answer before scripts
load. Those numbers must never drift from the bundled data they
summarise: a data refresh that forgets the shell fails here, with the
exact stale value in the message, instead of quietly publishing two
different answers on one page.
"""

import json
import re
from pathlib import Path

SITE = Path(__file__).resolve().parents[1]
DATA = SITE / "data"


def _json(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def _shell():
    return (SITE / "index.html").read_text(encoding="utf-8")


def _app():
    return (SITE / "assets" / "app.js").read_text(encoding="utf-8")


def _fmt(n):
    return f"{n:,}"


def test_shell_headline_matches_bundled_data():
    meta = _json("meta.json")
    national = _json("national.json")["series"]
    row = next(r for r in national if r["year"] == meta["latest_full_year"])
    shell = _shell()
    # Both the no-script block and the pre-script main block carry it.
    assert shell.count(f"median ₪{_fmt(row['median_ppm'])} per m² in {row['year']}") == 2
    assert f"from {_fmt(row['clean_sales'])} clean home sales" in shell
    assert f"across {_fmt(meta['towns_reliable_full_year'])} towns with a figure (5+ sales; under 10 not ranked; reliable at 30+)" in shell
    assert shell.count(meta["deals_through"]) == 2
    assert "Tax Authority deal records" in shell
    assert "Not an appraisal" in shell


def test_meta_counts_match_towns_file():
    meta = _json("meta.json")
    towns = _json("towns.json")
    assert meta["towns_with_prices"] == len(towns)
    reliable = [
        t for t in towns
        if t["ppm_year"] == meta["latest_full_year"] and t["reliable"] and t["clean_sales"] >= 5
    ]
    assert meta["towns_reliable_full_year"] == len(reliable)


def test_meta_dates_are_internally_consistent():
    meta = _json("meta.json")
    assert meta["ytd_year"] == meta["latest_full_year"] + 1
    assert meta["deals_through"][:4] == str(meta["ytd_year"])
    assert meta["archive_retrieved"][:10] >= meta["deals_through"]
    assert meta["built_at"] >= meta["archive_retrieved"]
    # Sibling exports built from the same records must agree on the cut-off.
    assert _json("quarters.json")["deals_through"] == meta["deals_through"]
    assert _json("rooms.json")["year"] == meta["latest_full_year"]


def test_trust_line_derives_from_meta_not_hardcoded_numbers():
    app = _app()
    assert '"trust.source": "Israel Tax Authority deal records (gov.il), via over.org.il"' in app
    for field in ("deals_through", "latest_full_year", "towns_reliable_full_year", "towns_with_prices"):
        assert f"m.{field}" in app, field
    assert "not asking prices" in app
    assert "not an appraisal" in app


def test_attribution_for_every_bundled_source_is_on_the_about_page():
    app = _app()
    for credit in (
        "Israel Tax Authority",
        "over.org.il",
        "Central Bureau of Statistics",
        "OpenFreeMap",
        "© OpenStreetMap contributors",
        "Licence and attribution",
        "nadlan.gov.il",
    ):
        assert credit in app, credit


def test_external_origins_are_the_known_allowlist_with_sri():
    shell = _shell()
    origins = set(re.findall(r'https://([a-z0-9.-]+)', shell))
    # tiles.openfreemap.org is a preconnect hint only; app.js already fetches its tiles.
    assert origins <= {"unpkg.com", "www.nadlan.gov.il", "nadlan2.ziondata.link", "tiles.openfreemap.org"}, origins
    # Every third-party script/style from unpkg carries an integrity hash.
    for tag in re.findall(r'<(?:script|link)[^>]+unpkg\.com[^>]*>', shell):
        if 'rel="preconnect"' in tag:
            continue  # a connection hint loads no code, so no hash applies
        assert 'integrity="sha384-' in tag, tag
        assert 'crossorigin="anonymous"' in tag, tag
    # Outbound links opened in a new tab cannot reach back into the page.
    for tag in re.findall(r'<a [^>]*target="_blank"[^>]*>', shell):
        assert 'rel="noopener noreferrer"' in tag, tag
    app_origins = set(re.findall(r'https://([a-z0-9.-]+)', _app()))
    # data.gov.il/openstreetmap.org are About licence links only.
    assert app_origins <= {"tiles.openfreemap.org", "www.nadlan.gov.il", "data.gov.il", "www.openstreetmap.org"}, app_origins


def test_optional_service_stays_unwired_by_default():
    # The dormant service (saved searches) must not be silently connected:
    # wiring it is a deployment decision, and the static site is complete
    # without it. No accounts, no cookies are set by the shell either.
    config = (SITE / "assets" / "config.js").read_text(encoding="utf-8")
    assert 'window.NADLAN_API = "";' in config
    assert "document.cookie" not in _app()


def test_readme_documents_source_gates_and_shell_update():
    readme = (SITE / "README.md").read_text(encoding="utf-8")
    for phrase in (
        "## Source, licence and attribution",
        "## Reliability gates",
        "at least 5 clean sales",
        "n ≥ 30",
        "index.html",
        "test_provenance_contract.py",
        "used under the data.gov.il licence",
        "openstreetmap.org/copyright",
        "licence for the underlying deal records is published",
        "אשכול כלכלי חברתי של מועצות מקומיות ויישובים לשנת 2019",
        "access",
        "?lang=he",
        "fewer than 10 sales in the",
    ):
        assert phrase in readme, phrase
