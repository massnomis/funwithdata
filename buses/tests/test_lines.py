import pandas as pd
from data_processor import (
    bilingual,
    bilingual_text,
    filter_catalog,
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
    assert bilingual("Stop", "עצירה") == "Stop · <bdi>עצירה</bdi>"
    assert bilingual_text("Stop", "עצירה") == "Stop · ⁨עצירה⁩"
    assert bilingual("עצירה") == "<bdi>עצירה</bdi>"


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
