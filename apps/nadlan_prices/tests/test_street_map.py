import pandas as pd
import pytest
import street_map as sm
import street_ranks as sr

SQUARE = {"type": "Polygon", "coordinates": [[[0, 0], [0, 1], [1, 1], [0, 0]]]}


def _shapes(code):
    if code != "1":
        return {}
    return {(10, i): (34.77 + i / 1000, 32.08, SQUARE) for i in range(1, 6)}


def _sales(rows):
    d = pd.DataFrame(rows, columns=["street", "helka", "ppm"])
    return d.assign(
        settlement="A",
        settlement_code="1",
        gush="0010",
        date=pd.Timestamp("2026-10-01"),
        addresses=d["street"] + " 5",
        amount=3_000_000.0,
    )


@pytest.fixture
def ranked():
    deals = _sales(
        [("dear", str(h), 90_000.0) for h in (1, 2, 3, 3, 3)]
        + [("cheap", "4", 20_000.0)] * 5
        + [("lost", "99", 50_000.0)] * 5
    )
    table = sr.street_table(deals, 24, hood_fn=lambda g, c, t: pd.Series([None] * len(g), g.index))
    return sr.town_streets(table, "A", 5), sr.window_sales(deals, 24)


def test_place_puts_each_street_on_its_parcels(ranked):
    placed = sm.place(*ranked, shapes_fn=_shapes)
    dear = placed.parcels[placed.parcels["street"] == "dear"]
    assert sorted(dear["parcel_sales"]) == [1, 1, 3]  # '0010' and 10 are the same block
    assert placed.streets_placed == 2 and placed.streets_total == 3  # "lost" has no outline
    assert placed.parcels["street"].iloc[-1] == "dear"  # drawn last, so on top


def test_window_sales_are_the_ones_the_table_counts(ranked):
    streets, sales = ranked
    assert sales.groupby("street").size().to_dict() == dict(
        zip(streets["street"], streets["sales"], strict=True)
    )


def test_place_without_any_outline_is_empty(ranked):
    placed = sm.place(*ranked, shapes_fn=lambda code: {})
    assert placed.parcels.empty and placed.streets_placed == 0


def test_badge_sits_on_a_real_parcel_in_the_middle(ranked):
    marks = sm.badges(sm.place(*ranked, shapes_fn=_shapes).parcels)
    first = marks[marks["rank"] == 1].iloc[0]
    assert first["text"] == "1" and first["lon"] == pytest.approx(34.772)


def test_dearest_street_is_deep_blue_and_cheapest_pale_sand(ranked):
    streets, sales = ranked
    parcels = sm.place(streets, sales, _shapes).parcels
    lines = sm.line_records(parcels, streets["median_ppm"])
    fill = {r["street"]: r["fill"] for r in lines}
    # "cheap" has one placed parcel, so it is a dot with no line.
    assert set(fill) == {"dear"}
    # Dots carry the same colour as their street's line.
    dots = sm.dot_records(parcels, streets["median_ppm"])
    dot_fill = {r["street"]: r["fill"] for r in dots}
    assert dot_fill["dear"] == fill["dear"]
    # Solid green-to-red: dearest street red-dominant, cheapest green-dominant, alpha 255.
    assert fill["dear"][0] > fill["dear"][1] and fill["dear"][3] == 255
    assert dot_fill["cheap"][1] > dot_fill["cheap"][0] and dot_fill["cheap"][3] == 255


def _pts(*xy_m):
    """(lon, lat) points from metres east/north of a Tel Aviv-ish origin."""
    return [(34.77 + x / 94_000, 32.08 + y / 111_320) for x, y in xy_m]


def test_street_line_joins_plots_on_both_sides_along_the_middle():
    # Plots alternating 25 m either side of an east-west street, every 40 m.
    points = _pts(*[(40 * i, 25 if i % 2 else -25) for i in range(11)])
    (seg,) = sm.street_segments(points)
    xs = [(lon - 34.77) * 94_000 for lon, _ in seg]
    ys = [(lat - 32.08) * 111_320 for _, lat in seg]
    assert xs == sorted(xs) or xs == sorted(xs, reverse=True)  # in street order, end to end
    # Ends reach the end plots, give or take the fit pulling in a little.
    assert min(xs) == pytest.approx(0, abs=45) and max(xs) == pytest.approx(400, abs=45)
    # Averaged toward the middle: interior points sit well inside the plots' ±25 m.
    assert max(abs(y) for y in ys[2:-2]) < 13


def test_street_line_breaks_across_a_long_gap_with_no_sales():
    points = _pts((0, 0), (50, 10), (100, -10), (1200, 0), (1250, 10), (1300, -10))
    segs = sm.street_segments(points)
    assert len(segs) == 2
    for seg in segs:  # no segment spans the 1.1 km gap
        xs = [(lon - 34.77) * 94_000 for lon, _ in seg]
        assert max(xs) - min(xs) < 200


def test_one_plot_makes_no_line_and_duplicates_collapse():
    assert sm.street_segments(_pts((0, 0))) == []
    assert sm.street_segments(_pts((0, 0), (0, 0))) == []
    (seg,) = sm.street_segments(_pts((0, 0), (0, 0), (80, 0)))
    assert len(seg) == 2


def test_curved_street_line_follows_the_curve_without_jumps():
    import math

    points = _pts(*[(300 * math.cos(a), 300 * math.sin(a)) for a in
                    [i * 0.12 for i in range(14)]])
    (seg,) = sm.street_segments(points)
    steps = [
        math.hypot((b[0] - a[0]) * 94_000, (b[1] - a[1]) * 111_320)
        for a, b in zip(seg, seg[1:], strict=False)
    ]
    assert max(steps) < 80  # chained neighbour to neighbour, never across the curve


def test_deck_draws_lines_not_filled_parcels(ranked):
    streets, sales = ranked
    parcels = sm.place(streets, sales, _shapes).parcels
    layers = sm.deck(parcels, streets["median_ppm"], ("A", "dear")).layers
    kinds = [(layer.type, layer.id) for layer in layers]
    assert ("PathLayer", sm.LINE_LAYER) in kinds
    assert ("ScatterplotLayer", sm.DOT_LAYER) in kinds
    assert not any(kind == "GeoJsonLayer" for kind, _ in kinds)  # no filled plots


def test_view_fits_and_handles_one_parcel():
    one = pd.DataFrame({"rank": [1], "lon": [34.77], "lat": [32.08]})
    assert sm.view(one)[2] == 16
    wide = pd.DataFrame({"rank": [1, 2], "lon": [34.5, 35.5], "lat": [31.0, 33.0]})
    assert 6.5 <= sm.view(wide)[2] < 9


def test_picked_reads_line_and_dot_clicks():
    hit = {"settlement": "A", "street": "dear"}
    line = {"selection": {"objects": {sm.LINE_LAYER: [hit]}}}
    dot = {"selection": {"objects": {sm.DOT_LAYER: [hit]}}}
    assert sm.picked(line) == sm.picked(dot) == ("A", "dear")
    assert sm.picked(None) is None and sm.picked({"selection": {"objects": {}}}) is None


def test_view_keeps_a_far_street_with_one_parcel_in_sight():
    near = pd.DataFrame({"rank": 1, "lon": [34.77] * 500, "lat": [32.08] * 500})
    far = pd.DataFrame({"rank": [3], "lon": [34.82], "lat": [32.17]})
    lat, lon, zoom = sm.view(pd.concat([near, far], ignore_index=True))
    px = 512 * 2**zoom / 360
    assert abs(34.82 - lon) * px < 450
    assert abs(32.17 - lat) * px / 0.846 < sm.MAP_HEIGHT / 2


def test_spread_keeps_badges_apart_and_the_first_in_place():
    marks = pd.DataFrame({"rank": range(1, 11), "text": "1", "lon": 34.77, "lat": 32.08})
    offsets = sm.spread(marks, 13)["offset"].tolist()
    assert offsets[0] == [0, -17]
    for i, (ax, ay) in enumerate(offsets):
        for bx, by in offsets[:i]:
            assert abs(ax - bx) >= 28 or abs(ay - by) >= 24


def test_view_ignores_stray_coordinates_outside_israel():
    town = pd.DataFrame(
        {"rank": [1, 2, 3], "lon": [34.76, 34.78, 34.77], "lat": [32.07, 32.09, 32.08]}
    )
    stray = pd.DataFrame({"rank": [1], "lon": [0.0], "lat": [0.0]})
    lat, lon, zoom = sm.view(pd.concat([town, stray], ignore_index=True))
    assert 32.0 < lat < 32.2 and 34.6 < lon < 34.9 and zoom > 11
    assert sm.view(stray) == (32.0, 34.95, 7.3)  # nothing placed: Israel, not the world


def test_chart_key_changes_with_focus_so_the_opening_view_remounts():
    assert sm.chart_key("streets_map_town", None) == "streets_map_town"
    zoomed = sm.chart_key("streets_map_town", ("Tel Aviv - Yafo", "Dizengoff"))
    assert zoomed != "streets_map_town" and "Dizengoff" in zoomed


def test_legend_clears_the_chart_toolbar_and_keeps_direction_words():
    html = sm.legend_html(pd.Series([29_000.0, 72_000.0, 106_000.0]))
    assert "map-legend" in html  # CSS pads the right end clear of fullscreen
    assert "cheaper" in html and "dearer (hotter)" in html
    assert "green = cheaper, red = dearer" in html
