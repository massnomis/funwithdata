"""Sources, GTFS vintage wording, and the cache TTLs visitors rely on.

No network: feed meta is passed in as dicts, exactly as meta.json holds it.
"""

import config
import trust


def test_terms_credit_both_sources_without_inventing_terms():
    terms = dict(trust.ABOUT)["Terms"]
    assert trust.DOCS_URL in terms
    assert trust.GTFS_URL in terms
    assert "does not restate their terms" in terms
    # No licence name is claimed anywhere in the About block.
    about = " ".join(body for _, body in trust.ABOUT).lower()
    for invented in ("cc-by", "creative commons", "open data licence", "mit licence"):
        assert invented not in about


def test_gtfs_feed_line_shows_publish_and_build_dates():
    line = trust.gtfs_feed_line(
        {"version": "Mon, 28 Dec 2026 04:00:00 GMT", "built_at": "2026-12-29T06:10:00+0200"}
    )
    assert "GTFS feed published 28 Dec 2026" in line
    assert "copy built 29 Dec 2026 06:10" in line
    assert "every three hours" in line


def test_gtfs_feed_line_is_honest_when_meta_is_missing():
    line = trust.gtfs_feed_line({})
    assert "date not provided yet" in line
    assert "still be building" in line


def test_gtfs_feed_line_etag_version_claims_no_publish_date():
    line = trust.gtfs_feed_line(
        {"version": '"abc123etag"', "built_at": "2026-12-29T06:10:00+0200"}
    )
    assert "publish date not provided by the source" in line
    assert "copy built 29 Dec 2026 06:10" in line


def test_gtfs_feed_line_survives_junk_meta():
    assert "not provided yet" in trust.gtfs_feed_line({"version": 7, "built_at": "soon"})
    assert "not provided yet" in trust.gtfs_feed_line({"version": None, "built_at": None})


def test_cache_ttls_are_ordered_live_fastest_reference_slowest():
    # Repeat loads: live positions refresh in seconds, reference data (stops)
    # is shared for hours; nothing live is cached longer than the refresh.
    assert config.CACHE_TTL_LIVE_SEC == 10
    assert (
        config.CACHE_TTL_LIVE_SEC
        < config.CACHE_TTL_ROUTES_SEC
        < config.CACHE_TTL_SHAPE_SEC
        < config.CACHE_TTL_REFERENCE_SEC
    )
    assert config.LIVE_REFRESH_EVERY == "15s"
    assert config.DISK_CACHE_KEEP_DAYS == 3
