"""Phone visitor-task smoke checks for nadlan2 (static/data level).

This is NOT a rendered-browser test: no browser harness is bundled with the
site, and these tests must not call live outside services. They pin the data
and link contracts the phone flow depends on, against the bundled files only.

Manual 390px checklist (real phone or device toolbar, after any deploy):
  1. Open the home page at 390px: headline median, source and records-to
     date are readable before/without scrolling; menu button opens plain
     categories (Explore / Tools / About & data) and "Hot streets" is there.
  2. Find a town (English and Hebrew names): town page shows median price,
     price per m2, clean-sales count and the year, together.
  3. Add two towns to compare, open Compare: both towns, figures and the
     reliability wording show; the address reads #/compare?c=<code>,<code>.
  4. Copy that link, reload / reopen it: the same two towns are compared.
  5. Open a shared #/town/<code> link cold: same town page, no search needed.
  6. Block the data files (offline): a plain failure message with a working
     "Try again" button appears instead of a blank or endless loading page.
"""

import gzip
import json
import re
from pathlib import Path
from urllib.parse import parse_qs

SITE = Path(__file__).resolve().parents[1]
DATA = SITE / "data"

# Everything the first route waits on: shell + assets + eager load() files.
# Heavy files (series, hoods, amenities, hood_extra; ~336 KB gzip) lazy-load
# on the first route/control that needs them. Budget is a regression guard,
# not a target. Raised 380k->382k 2026-12-31 for geography hierarchy +
# thin-town honesty (badges/ranges/unranked, HE+EN); copy trimmed first.
INITIAL_GZIP_BUDGET = 382_000
LAZY_DATA = ["data/series.json", "data/hoods.geojson",
             "data/amenities.json", "data/hood_extra.json",
             "data/valuation.json"]


def _json(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def _index():
    return (SITE / "index.html").read_text(encoding="utf-8")


def _app():
    return (SITE / "assets" / "app.js").read_text(encoding="utf-8")


def test_shell_is_phone_ready_and_menu_is_plain():
    html = _index()
    assert '<meta name="viewport" content="width=device-width, initial-scale=1">' in html
    for label in ("Explore", "Tools", "About &amp; data", "Hot streets",
                  "Map &amp; towns", "Town rankings", "Compare towns",
                  "Estimate a home price", "About the data"):
        assert label in html, label
    # Scripts must not block first paint on a phone.
    for tag in re.findall(r"<script [^>]*>", html):
        assert " defer" in tag, tag
    # The basemap host app.js fetches from is preconnected, like unpkg.
    assert "https://tiles.openfreemap.org" in _app()
    assert '<link rel="preconnect" href="https://tiles.openfreemap.org" crossorigin>' in html


def test_static_shell_figures_match_bundled_data():
    meta = _json("meta.json")
    national = {r["year"]: r for r in _json("national.json")["series"]}
    latest = national[meta["latest_full_year"]]
    html = _index()
    assert f"median ₪{latest['median_ppm']:,} per m² in {meta['latest_full_year']}" in html
    assert f"{latest['clean_sales']:,} clean home sales" in html
    assert f"records to {meta['deals_through']}" in html
    assert "Tax Authority" in html and "Not an appraisal" in html
    assert "<noscript>" in html


def test_find_a_town_by_english_or_hebrew_name():
    towns = _json("towns.json")
    # Mirror goToTown(): exact English or Hebrew name, then prefix.
    for query in ("tel aviv-yafo", "תל אביב -יפו"):
        hit = next(
            (t for t in towns
             if (t.get("en") or "").lower() == query or t["he"].strip().lower() == query),
            None,
        )
        assert hit is not None and hit["code"] == 5000, query
    assert 'location.hash = `#/town/${t.code}`' in _app()


def test_town_headline_figures_are_present_together():
    meta = _json("meta.json")
    town = next(t for t in _json("towns.json") if t["code"] == 5000)
    assert town["ppm"] > 0            # median price per m2
    assert town["price"] > 0          # median price
    assert town["clean_sales"] >= 5   # sales count behind the figure
    assert town["ppm_year"] == meta["latest_full_year"]  # period
    assert town["reliable"] is True
    assert meta["deals_through"]      # data cut-off shown beside figures


def _parse_hash(link):
    path, _, qs = link.removeprefix("#").partition("?")
    return [p for p in path.split("/") if p], parse_qs(qs)


def test_compare_link_round_trips_and_reload_parses_the_same():
    towns = {str(t["code"]) for t in _json("towns.json")}
    link = "#/compare?c=5000,3000"
    for _ in range(2):  # first open, then a cold reload of the shared link
        parts, params = _parse_hash(link)
        assert parts == ["compare"]
        codes = [c for c in params["c"][0].split(",") if c in towns][:4]
        assert codes == ["5000", "3000"]
    # The app really routes and caps compare this way.
    app = _app()
    assert 'gatedRoute(seq, ["series"], tr("cmp.title"), () => comparePage(params))' in app
    assert '.filter((c) => S.byCode.has(c)).slice(0, 4)' in app
    # Unknown codes in a shared link are dropped, not fatal.
    parts, params = _parse_hash("#/compare?c=5000,999999")
    assert [c for c in params["c"][0].split(",") if c in towns] == ["5000"]


def test_shared_town_link_parses_cold():
    parts, _ = _parse_hash("#/town/5000")
    assert parts == ["town", "5000"]
    assert 'gatedRoute(seq, ["series", "hoods", "amenities", "hoodExtra"]' in _app()
    assert "() => townPage(parts[1])" in _app()


def _eager_refs():
    """Data files in load()'s initial Promise.all, and only those."""
    app = _app()
    load_body = app[app.index("async function load()"):app.index("const natRow")]
    return sorted(set(re.findall(r'(?:getJSON|optionalJSON)\("(data/[^"]+)"\)', load_body)))


def test_every_initial_data_file_exists_and_parses():
    refs = _eager_refs() + LAZY_DATA
    assert len(_eager_refs()) >= 8, _eager_refs()
    for ref in refs:
        path = SITE / ref
        assert path.exists(), ref
        json.loads(path.read_text(encoding="utf-8"))


def test_heavy_files_are_lazy_not_in_initial_load():
    app = _app()
    eager = _eager_refs()
    for ref in LAZY_DATA:
        assert ref not in eager, f"{ref} is back in the initial Promise.all"
        # ...and registered exactly once as a lazy file, so routes can await it.
        assert app.count(f'path: "{ref}"') == 1, ref
    # Town outlines stay eager: the home map draws them on first paint.
    assert "data/town_shapes.geojson" in eager
    # Routes await what they need behind a loading state, with retry.
    for needle in (
        'gatedRoute(seq, ["series", "hoods", "amenities", "hoodExtra"]',
        'gatedRoute(seq, ["hoods"], tr("streets.title")',
        'gatedRoute(seq, ["series"], tr("cmp.title")',
        'gatedRoute(seq, ["series"], tr("nav.analyst")',
        'ensureLazy(["series"])',          # home explorer, after hero renders
        'ensureLazy(["hoods"])',           # explorer select / search focus
        'tr("gate.loading")',
        'id="lazy-retry"',
        "lazyPromises.delete(name)",       # failed loads evicted, retry refetches
    ):
        assert needle in app, needle


def test_initial_payload_stays_within_budget():
    refs = _eager_refs()
    files = ["index.html", "assets/site.css", "assets/config.js",
             "assets/analyst-core.js", "assets/valuation-core.js", "assets/app.js", *refs]
    total = sum(len(gzip.compress((SITE / f).read_bytes(), 9)) for f in files)
    assert total <= INITIAL_GZIP_BUDGET, (
        f"initial gzip payload {total:,} B over budget {INITIAL_GZIP_BUDGET:,} B; "
        "lazy-load something instead of raising the budget silently"
    )
