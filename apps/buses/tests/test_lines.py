import pandas as pd
from data_processor import (
    bilingual,
    bilingual_text,
    filter_catalog,
    hebrew_html,
    iso,
    line_name,
    service_type,
    translate,
)

NAMES = {
    'שדרות שז"ר': "Shazar Blvd",
    "בנייני האומה": "Binyenei HaUma",
    "תל אביב יפו": "Tel Aviv Yafo",
}


def test_translate_quote_variants_and_compound():
    assert translate("שדרות שז''ר", NAMES) == "Shazar Blvd"
    assert translate("שדרות שז''ר/בנייני האומה", NAMES) == "Shazar Blvd/Binyenei HaUma"
    assert translate("תל אביב יפו", NAMES) == "Tel Aviv-Yafo"


def test_bilingual():
    he = '<bdi lang="he" dir="rtl">עצירה</bdi>'
    assert bilingual("Stop", "עצירה") == f"Stop · {he}"
    assert bilingual_text("Stop", "עצירה") == "Stop · ⁨עצירה⁩"
    assert bilingual("עצירה") == he
    assert bilingual("", "עצירה") == he
    assert bilingual("Stop") == "Stop"


def test_hebrew_html_mixed_with_number_keeps_order():
    # A stop name with a house number must stay one RTL unit, number included,
    # so the digits cannot shuffle to the wrong end of the name.
    out = hebrew_html("הרצל 12")
    assert out == '<bdi lang="he" dir="rtl">הרצל 12</bdi>'
    assert bilingual("Herzl 12", "הרצל 12") == f"Herzl 12 · {out}"


def test_iso_plain_text_labels():
    assert iso("הרצל 12") == "⁨הרצל 12⁩"
    assert iso("Herzl 12") == "Herzl 12"


def test_service_and_names():
    assert service_type("0") == "Light rail" and service_type("2") == "Train"
    assert service_type("5", 20) == "Underground funicular" and service_type("3") == "Bus"
    assert line_name("NaN", "Train") == "Train" and line_name("480") == "Line 480"


def test_filter_catalog():
    cat = pd.DataFrame(
        {
            "operator": ["Egged", "Dan", "Israel Railways"],
            "service": ["Bus", "Bus", "Train"],
            "kind": ["Intercity bus", "City bus", "Train"],
            "night": [False, True, False],
        }
    )
    assert len(filter_catalog(cat)) == 3
    assert list(filter_catalog(cat, services=["Train"])["operator"]) == ["Israel Railways"]
    assert list(
        filter_catalog(cat, operators=["Egged", "Dan"], kinds=["Night line"])["operator"]
    ) == ["Dan"]
    assert len(filter_catalog(cat, kinds=["City bus", "Intercity bus"])) == 2


def _routes(rows):
    """Today's routes for one line, as gtfs_routes/list gives them."""
    from data_processor import build_routes_table

    keys = (
        "route_mkt",
        "route_direction",
        "route_alternative",
        "line_ref",
        "id",
        "route_long_name",
    )
    return build_routes_table(
        [
            {
                **dict(zip(keys, r, strict=True)),
                "route_short_name": "36",
                "operator_ref": 15,
                "agency_name": "מטרופולין",
                "route_type": "3",
            }
            for r in rows
        ]
    )


def test_line_directions_group_variants_by_direction():
    from data_processor import line_directions

    routes = _routes(
        [
            (
                "26036",
                "1",
                "#",
                15271,
                1,
                "ת.מרכזית באר שבע/רציפים-באר שבע<->תיכון אורט-ביר הדאג'-1#",
            ),
            (
                "26036",
                "2",
                "#",
                15272,
                2,
                "תיכון אורט-ביר הדאג'<->ת.מרכזית באר שבע/הורדה-באר שבע-2#",
            ),
            ("26036", "2", "1", 28125, 3, "תיכון אורט-ביר הדאג'<->מסוף רגר-באר שבע-21"),
            (
                "26036",
                "1",
                "1",
                30779,
                4,
                "ת.מרכזית באר שבע/רציפים-באר שבע<->תיכון אורט-ביר הדאג'-11",
            ),
        ]
    )
    dirs = line_directions(routes)
    assert [d["direction"] for d in dirs] == ["1", "2"]
    assert dirs[0]["label"] == "To ביר הדאג'" and dirs[1]["label"] == "To באר שבע"
    # A bus on the shortened variant still counts as going that way.
    assert dirs[1]["line_refs"] == {15272, 28125}
    assert list(dirs[1]["rows"]["route_alternative"]) == ["#", "1"]
    assert list(dirs[1]["rows"]["variant_label"]) == ["Main route", "תיכון אורט to מסוף רגר"]


def test_line_directions_loop_run_both_ways():
    from data_processor import line_directions

    routes = _routes(
        [
            ("13036", "1", "#", 1, 1, "א/ב-ירושלים<->א/ב-ירושלים-1#"),
            ("13036", "2", "#", 2, 2, "א/ב-ירושלים<->א/ב-ירושלים-2#"),
        ]
    )
    labels = [d["label"] for d in line_directions(routes)]
    assert len(set(labels)) == 2
