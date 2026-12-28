"""Local favourites: pure helpers, and the widget stays local-only."""

from favourites import (
    FAVS_KEY,
    component_html,
    entry_href,
    from_json,
    normalise,
    pinned_first,
    to_json,
)


def test_normalise_drops_junk_and_duplicates():
    items = [
        {"kind": "line", "key": "480", "label": "Line 480"},
        {"kind": "line", "key": "480", "label": "Line 480 again"},
        {"kind": "stop", "key": "", "label": "no key"},
        {"kind": "town", "key": "1", "label": "wrong kind"},
        "not a dict",
        {"kind": "stop", "key": " 12345 ", "label": "  Herzliya station "},
    ]
    out = normalise(items)
    assert [ (i["kind"], i["key"]) for i in out ] == [("line", "480"), ("stop", "12345")]
    assert out[1]["label"] == "Herzliya station"
    assert all(i["pinned"] is False for i in out)


def test_normalise_rejects_non_lists():
    assert normalise(None) == []
    assert normalise({"kind": "line"}) == []


def test_pinned_first_keeps_saved_order_inside_groups():
    items = [
        {"kind": "line", "key": "1", "label": "a", "pinned": False},
        {"kind": "line", "key": "2", "label": "b", "pinned": False},
        {"kind": "line", "key": "3", "label": "c", "pinned": True},
        {"kind": "line", "key": "4", "label": "d", "pinned": True},
    ]
    assert [i["key"] for i in pinned_first(items)] == ["3", "4", "1", "2"]


def test_json_round_trip_is_normalised():
    text = to_json([{"kind": "line", "key": "66", "label": "Line 66", "pinned": True}])
    back = from_json(text)
    assert back == [{"kind": "line", "key": "66", "label": "Line 66", "pinned": True}]
    assert from_json("not json") == []
    assert from_json("") == []


def test_line_favourite_points_at_existing_lines_page():
    assert entry_href("line", "480") == "/lines?line=480"


def test_widget_is_local_only_and_shares_the_key():
    html = component_html()
    assert FAVS_KEY in html
    assert "localStorage" in html
    assert "localStorage.setItem" in html and "localStorage.getItem" in html
    # No network: no fetch/XHR, no analytics, no account wording beyond the
    # honesty note that there is no account.
    for banned in ("fetch(", "XMLHttpRequest", "sendBeacon", "gtag(", "google-analytics"):
        assert banned not in html
    assert "No account" in html


def test_widget_pins_before_the_rest():
    html = component_html()
    assert "function pinnedFirst" in html
    assert "pinnedFirst(load())" in html
