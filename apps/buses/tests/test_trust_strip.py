"""Trust strip, ping-age chip, badges and About-this-data: wording, not new numbers."""

import trust


def test_trust_strip_has_all_four_fields_in_order():
    s = trust.trust_strip_text(
        source=trust.SOURCE, as_of="2026-12-28 17:00", coverage="Tel Aviv-Yafo, 12 vehicles",
        caveat="last known positions",
    )
    for part in ("Source: ", "Data as of: 2026-12-28 17:00", "Coverage: Tel Aviv-Yafo",
                 "Caveat: last known positions"):
        assert part in s
    assert s.index("Source: ") < s.index("Data as of: ") < s.index("Coverage: ") < s.index("Caveat: ")


def test_freshness_chip_shows_the_real_age():
    assert trust.freshness_chip(42) == "Live - newest report 42 s ago"
    assert trust.freshness_chip(trust.LIVE_WITHIN_S).startswith("Live -")
    old = trust.freshness_chip(trust.LIVE_WITHIN_S + 1)
    assert old.startswith("Delayed -") and "ago" in old


def test_freshness_chip_never_claims_live_without_a_report():
    chip = trust.freshness_chip(None)
    assert chip == "No vehicle report in this view yet"


def test_badges_are_plain_words_with_meaning():
    assert list(trust.BADGES) == ["Live", "Estimated", "Scheduled"]
    legend = trust.badge_legend()
    for name in trust.BADGES:
        assert f"{name}: " in legend
    # plain text: no colour / markup sneaked in
    assert "#" not in legend and "<" not in legend


def test_about_this_data_covers_every_required_field():
    heads = [h for h, _ in trust.ABOUT]
    assert heads == ["Source", "Vintage", "Unit", "Caveats", "Citation", "Terms",
                     "What this can't tell you"]
    assert all(body.strip() for _, body in trust.ABOUT)
