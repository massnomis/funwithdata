"""Static visitor-trust checks for nadlan2: town headline, load failure,
About attribution, and plain menu labels. No network, no live APIs."""

from pathlib import Path

SITE = Path(__file__).resolve().parents[1]
APP = (SITE / "assets" / "app.js").read_text(encoding="utf-8")
INDEX = (SITE / "index.html").read_text(encoding="utf-8")


def _answer_html():
    start = APP.index("function answerHTML")
    return APP[start : APP.index("\n  function ", start + 1)]


def test_town_headline_shows_sales_period_cutoff_reliability_together():
    body = _answer_html()
    # One trust line directly under the headline figure.
    assert 'class="muted town-trust"' in body
    assert '"town.trustLine": "Based on {n} clean sales in {year}' in APP  # sales count + period
    assert 'tr("town.trustLine"' in body
    assert "records to {date}" in APP  # data cut-off
    assert "S.meta.deals_through" in body  # cut-off reuses existing meta
    assert "reliability: {rel}" in APP
    assert "sampleWording(t.clean_sales)" in body  # reliable only at 30+ sales
    assert "reference only" in APP  # not-current / too-few towns labelled
    assert "Source: {source}" in APP
    assert "source: trustSource()" in body
    assert "closed deals only, not asking prices" in APP


def test_town_without_figure_still_shows_period_sales_cutoff_reliability():
    body = _answer_html()
    assert "no median price is published" in APP
    assert 'tr("town.noMedian"' in body
    assert "reliability: no figure" in APP
    assert body.count("town-trust") == 2  # both branches carry the line


def test_load_failure_keeps_shell_and_offers_wired_retry():
    assert "Sale prices did not load" in APP
    assert 'id="load-retry"' in APP
    assert 'addEventListener("click", () => location.reload())' in APP
    assert 'setAttribute("role", "alert")' in APP
    assert "main.prepend(alertBox)" in APP  # shell summary stays on screen
    assert 'onclick="location.reload()"' not in APP  # no inline handler
    # Static shell + noscript summary remain in the HTML.
    assert "<noscript>" in INDEX
    assert "Loading sale prices" in INDEX
    assert "Tax Authority deal records to" in INDEX


def test_about_credits_every_source_without_inventing_terms():
    start = APP.index("<h2>Licence and attribution</h2>")
    section = APP[start : APP.index("</section>", start)]
    for credit in [
        "Israel Tax Authority deal records",
        "over.org.il",
        "nadlan.gov.il",
        "OpenFreeMap",
        "© OpenMapTiles",
        "© OpenStreetMap contributors",
        "Central Bureau of Statistics",
        "data.gov.il",
        "credit the Tax Authority and link back",
        # Known terms stated plainly (CBS/OSM); hedge only where no
        # licence is published (Tax Authority records, GovMap layer).
        "which places no terms on reuse",
        "No reuse licence for the underlying deal records is published",
        "used under the data.gov.il licence",
        "commercial use and derivatives allowed",
        "https://data.gov.il/he/terms-of-use",
        "available under the Open Database License",
        "https://www.openstreetmap.org/copyright",
        "no reuse terms for that layer are stated here",
    ]:
        assert credit in section, credit
    assert "does not set or change the reuse terms" not in section


def test_menus_plain_categories_and_hot_streets_kept():
    for label in [
        "Explore",
        "Hot streets",
        "Map &amp; towns",
        "Town rankings",
        "Tools",
        "Compare towns",
        "Estimate a home price",
        "Investment analysis",
        "Sales on one plot",
        "About &amp; data",
        "About the data",
    ]:
        assert label in INDEX, label
    assert "Sexy Neighbourhoods" in APP
    assert "Plot lookup" not in INDEX and "Plot lookup" not in APP
    assert '"an.tabWatch": "Watchlist ·' in APP
    assert '"metric.sales": "How many sales"' in APP
    assert 'labelKey: "metric.sales"' in APP
    assert "Minimum sales" in APP
    assert "Min. sales" not in APP
