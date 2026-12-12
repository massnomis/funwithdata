import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import store_locations as S  # noqa: E402

COORDS = {
    "תל אביב יפו": (32.08, 34.78),
    "פתח תקווה": (32.09, 34.88),
    "קרית ביאליק": (32.83, 35.08),
    "קרית גת": (31.61, 34.77),
    "רחובות": (31.89, 34.81),
    "ירושלים": (31.78, 35.21),
    "נוף הגליל": (32.70, 35.32),
    "חרות": (32.25, 34.93),
}
LOCALITIES = [
    {"code": 5000, "he": "תל אביב -יפו", "en": "Tel Aviv - Yafo", "lat": 32.084, "lon": 34.792},
    {"code": 7900, "he": "פתח תקווה", "en": "Petah Tiqwa", "lat": 32.09, "lon": 34.88},
    {"code": 1309, "he": "אלעד", "en": "El'ad", "lat": 32.05, "lon": 34.95},
]


def gaz():
    return S.Gazetteer(COORDS, LOCALITIES, {"Jerusalem": "ירושלים"})


def row(city="", address="", name="", sid="s1"):
    return {
        "store_id": sid,
        "chain": "Chain A",
        "store_name": name,
        "address": address,
        "city": city,
    }


# --- town field ---------------------------------------------------------------------


def test_spellings_and_short_forms_find_the_app_town():
    g = gaz()
    for raw, key in [
        ('ת"א', "תל אביב יפו"),
        ("תל-אביב", "תל אביב יפו"),
        ("פתח תקוה", "פתח תקווה"),
        ("ק. גת", "קרית גת"),
        ("קריית ביאליק", "קרית ביאליק"),
        ("נצרת עילית", "נוף הגליל"),
        ("Jerusalem", "ירושלים"),
        ("Petah Tiqwa", "פתח תקווה"),
        ("עיריית רחובות", "רחובות"),
        ("ירושלים - תלפיות", "ירושלים"),
    ]:
        town, method = g.lookup(raw)
        assert (town.key, method) == (key, "spelling"), raw


def test_cbs_locality_code_in_the_town_field():
    town, method = gaz().lookup("5000")
    assert (town.key, method) == ("תל אביב יפו", "code")
    assert gaz().lookup("99999") is None


def test_blank_placeholder_and_nonsense_give_nothing():
    g = gaz()
    for raw in ["", "  ", "מחנות (חסר בקובץ)", "-", "0", "xyzzy"]:
        assert g.lookup(raw) is None, raw


def test_a_town_only_the_locality_list_has_is_marked_as_such():
    fill = S.fill_one(row(city="אלעד"), gaz(), None)
    assert fill.method == "locality"
    assert (fill.lat, fill.lon, fill.city_key) == (32.05, 34.95, "אלעד")


# --- address and store name ---------------------------------------------------------


def test_town_found_in_the_address_or_the_store_name():
    g = gaz()
    assert g.find_in("רחוב הרצל 5, רחובות").key == "רחובות"
    assert g.find_in("שופרסל דיל קרית ביאליק").key == "קרית ביאליק"  # not a shorter name inside
    assert g.find_in("רח' ירושלים 4") is None  # a street named after a town
    assert g.find_in("שדרות ירושלים 10, יפו").key == "תל אביב יפו"  # the last part wins


def test_short_one_word_name_mid_text_is_not_taken_for_a_town():
    assert gaz().find_in("רחוב חרות 5 בסניף") is None
    assert gaz().find_in("סניף חרות").key == "חרות"  # at the end it counts


def test_fill_order_town_then_address_then_name():
    g = gaz()
    assert S.fill_one(row(city='ת"א', address="הרצל 1"), g, None).method == "spelling"
    f = S.fill_one(row(address="הרצל 1, רחובות", name="סניף קרית גת"), g, None)
    assert (f.method, f.city_key) == ("address", "רחובות")
    f = S.fill_one(row(name="שופרסל דיל קרית גת"), g, None)
    assert (f.method, f.city_key) == ("name", "קרית גת")
    assert S.fill_one(row(address="הרצל 1"), g, None) is None


# --- never overwrite, geocode only what's left --------------------------------------


def test_stores_the_file_already_places_are_never_filled():
    rows = [
        row(city="רחובות", name="סניף קרית גת", sid="a"),
        row(city="", name="סניף קרית גת", sid="b"),
    ]
    out = S.fill_all(rows, gaz(), COORDS)
    assert set(out) == {"b"}


def test_geocoder_only_asked_for_what_the_names_cannot_place():
    asked = []

    def geocode(q):
        asked.append(q)
        return (32.0, 34.9, "אלעד")

    rows = [row(city='ת"א', sid="a"), row(address="הנשיא 12", city="xyz", sid="b"), row(sid="c")]
    out = S.fill_all(rows, gaz(), COORDS, geocode=geocode)
    assert asked == ["הנשיא 12, xyz"]
    assert out["b"].method == "geocoded" and out["b"].city_key == "אלעד"
    assert "c" not in out  # no town, no address: nothing to go on


def test_an_earlier_lookup_is_kept_without_asking_again():
    prev = {
        "b": {
            "store_id": "b",
            "lat": 32.0,
            "lon": 34.9,
            "city_key": "",
            "city": "",
            "method": "geocoded",
            "matched": "הנשיא 12",
            "filled_at": 1.0,
        }
    }
    out = S.fill_all([row(address="הנשיא 12", sid="b")], gaz(), COORDS, prev, geocode=None)
    assert out["b"].lat == 32.0


def test_reasons():
    assert S.reason(row(city="רחובות"), COORDS) == ""
    assert S.reason(row(), COORDS) == "no town, no address"
    assert S.reason(row(address="הרצל 1"), COORDS) == "no town"
    assert S.reason(row(city="5000"), COORDS) == "town given as a number"
    assert S.reason(row(city='ת"א'), COORDS) == "town not recognised"


def test_report_counts_before_and_after():
    rows = [row(city="רחובות", sid="a"), row(city='ת"א', sid="b"), row(sid="c")]
    rep = S.report(rows, {"b": {}}, COORDS)
    assert rep == [{"chain": "Chain A", "stores": 3, "missing": 2, "filled": 1, "still": 1}]


def test_nominatim_is_polite_and_caches(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "GEOCODE_CACHE_FILE", str(tmp_path / "geo.json"))
    monkeypatch.setattr(S, "GEOCODE_GAP_SEC", 0)
    calls = []

    class Resp:
        status_code = 200

        def json(self):
            return [{"lat": "32.05", "lon": "34.95", "address": {"city": "אלעד"}}]

    class Sess:
        def get(self, url, params, headers, timeout):
            calls.append(params["q"])
            assert "User-Agent" in headers and params["countrycodes"] == "il"
            return Resp()

    geo = S.Nominatim(limit=1, session=Sess())
    assert geo("הנשיא 12, אלעד") == (32.05, 34.95, "אלעד")
    assert geo("הנשיא 12, אלעד") == (32.05, 34.95, "אלעד")  # from the cache
    assert geo("another") is None  # over the per-run limit
    assert calls == ["הנשיא 12, אלעד"]
    assert S.Nominatim(limit=0, session=Sess())("הנשיא 12, אלעד") == (32.05, 34.95, "אלעד")


def test_point_in_area():
    sq = [[34.0, 31.0], [35.0, 31.0], [35.0, 32.0], [34.0, 32.0], [34.0, 31.0]]
    assert S._in_ring(34.5, 31.5, sq)
    assert not S._in_ring(35.5, 31.5, sq)


# --- data.py applies fills only where the file gives nothing -----------------------


def test_data_fills_only_unplaced_stores_and_marks_them(monkeypatch):
    import data as D

    stores = pd.DataFrame(
        {
            "store_id": ["a", "b", "c"],
            "banner": ["X", "X", "X"],
            "city": ["רחובות", 'ת"א', ""],
            "city_key": ["רחובות", "תא", ""],
            "city_en": ["Rehovot", "", ""],
            "store_en": ["X, Rehovot", "", ""],
            "lat": [31.89, np.nan, np.nan],
            "lon": [34.81, np.nan, np.nan],
            "area_id": ["r1", np.nan, np.nan],
        }
    )
    fills = {
        "a": {"lat": 0.0, "lon": 0.0, "city_key": "x", "city": "x", "method": "name"},  # ignored
        "b": {
            "lat": 32.08,
            "lon": 34.78,
            "city_key": "תל אביב יפו",
            "city": "תל אביב יפו",
            "method": "spelling",
        },
    }
    monkeypatch.setattr(D.store_locations, "load", lambda: fills)
    monkeypatch.setattr(
        D, "_area_data", lambda: (pd.DataFrame(), pd.DataFrame(), {"תל אביב יפו": "r2"})
    )
    monkeypatch.setattr(D, "_town_en", lambda: {"תל אביב יפו": "Tel Aviv-Yafo"})
    D._apply_filled_locations(stores)
    a, b, c = (stores.iloc[i] for i in range(3))
    assert (a["lat"], a["city"], a["location_source"]) == (31.89, "רחובות", "feed")
    assert (b["lat"], b["area_id"], b["city"], b["city_feed"]) == (
        32.08,
        "r2",
        "תל אביב יפו",
        'ת"א',
    )
    assert b["location_source"] == "filled" and b["location_how"] == "Filled in: town spelling"
    assert b["store_en"] == "X, Tel Aviv-Yafo"
    assert c["location_source"] == "none" and np.isnan(c["lat"])


# --- cases from the first run on the real store list (12 Dec 2026) ------------------
# These use the app's own town list and the CBS locality list in assets/.


def real(city="", address="", name=""):
    return S.fill_one(row(city=city, address=address, name=name), S.gazetteer(), None)


def test_region_names_are_not_taken_for_a_village_of_the_same_name():
    # Tiv Taam's Krayot picker: "קריות" is the Haifa bay towns, not a place near the Jordan.
    assert real(name="ליקוט טיב טעם קריות") is None


def test_neighbourhoods_mean_their_city():
    f = real(name="אונליין - רמות")  # Shuk HaIr's Ramot, Jerusalem, not moshav Ramot
    assert f.city_key == "ירושלים"
    assert real(name="סופר רמת אביב").city_key == "תל אביב יפו"


def test_address_beats_a_conflicting_file_town():
    # Netiv HaHesed: the file says kibbutz Masilot, the address is in Modi'in Illit.
    f = real(city="מסילות", address="מסילת יוסף 21/קרית ספר")
    assert (f.city_key, f.method) == ("מודיעין עילית", "address")


def test_a_store_name_that_disagrees_with_the_file_town_is_left_blank():
    # Super Sapir "בית אל" with a file town of Baqa al-Gharbiyye: either could be wrong.
    for city in ("באקה אל גרביה", "באקה אל-גרביה", "באקה אלגרביה"):
        assert real(city=city, name="סופר ספיר בית אל") is None, city
    # A name that names Baqa as well as Beit El still disagrees with itself.
    assert real(city="באקה אל גרביה", name="סופר ספיר בית אל - באקה אל גרביה") is None
    # ...but a name that agrees, or names no town, keeps the file's town.
    assert real(city="באקה אל גרביה", name="סופר ספיר").city_key == "באקה אל ערביה"


def test_chain_words_that_are_also_villages_are_not_towns_in_store_names():
    assert real(name="סופר ספיר") is None  # not moshav Sapir in the Arava
    assert real(name="ברקת") is None


def test_towns_missed_on_the_first_run_are_found():
    for name, key in [
        ("מיני קינג דיר חנא", "דייר חנא"),  # the CBS list spells it with two yods
        ("ליקוט ראשון מזרח", "ראשון לציון"),
        ("סופר ספיר חצור", "חצור הגלילית"),
        ("סופר ספיר חצור 2", "חצור הגלילית"),
        ("מרכז לפין 1 תל אביב", "תל אביב יפו"),
        ("פז ילו בועיינה", "בועיינה נוגיידאת"),
        ("פז ילו גוש חלב", "גיש"),
        ("פז ילו עפרה", "עפרה"),
        ("פז ילו בעינה", "בועיינה נוגיידאת"),  # as Paz Yellow's file spells them
        ("פז ילו עופרה", "עפרה"),
    ]:
        f = real(name=name)
        assert f is not None and f.city_key == key, name


def test_or_yam_is_not_kibbutz_urim():
    # "אור ים" without its space reads as אורים in the Negev; it is an area, not a town.
    assert real(name="אונליין - אור ים") is None
    assert real(name="און - ליין - אור ים ת.") is None
    assert real(city="אור ים") is None
    assert real(name="אורים").city_key == "אורים"  # the kibbutz itself still matches


def test_hidden_marks_in_a_store_name_are_ignored():
    # A right-to-left mark after "בית אל" hid the town, so the file's Baqa won.
    for name in ("סופר ספיר בית אל\u200f", "סופר ספיר בית\u00a0אל", "\u200fסופר ספיר בית אל"):
        assert real(city="באקה אל-גרביה", name=name) is None, repr(name)
    f = real(city="באקה אל-גרביה\u200f", name="סופר ספיר")
    assert (f.city_key, f.method) == ("באקה אל ערביה", "spelling")


def test_a_spelling_fill_still_checks_the_store_name():
    f = real(city="באקה אל-גרביה")
    assert f.method == "spelling"
    assert real(city="באקה אל-גרביה", name="סופר ספיר בית אל") is None


def test_everyday_words_that_are_villages_are_no_town_in_a_store_name():
    # Salach Dabach "מסעדה עין המפרץ": a restaurant at Ein HaMifratz, not Mas'ade.
    f = real(city="עין המפרץ", name="מסעדה עין המפרץ")
    assert f is not None and f.city_key == "עין המפרץ"
    assert real(name="מסעדה") is None
    assert real(name="סופר כרמל") is None
    # A town that is two words still counts.
    assert real(name="מסעדה עין המפרץ").city_key == "עין המפרץ"


def test_super_sapir_beit_el_as_its_file_has_it():
    # The exact store from the chain's file: "*" right after the town hid "בית אל",
    # so the file's town Baqa won on spelling. Name and town disagree: left blank.
    assert real(city="באקה אל-גרביה", name="סופר ספיר בית אל* ת.") is None
    for name in ("סופר ספיר בית אל.", "סופר ספיר (בית אל)", "סופר ספיר בית אל!"):
        assert real(city="באקה אל-גרביה", name=name) is None, name
    # With no file town, the name alone places it in Beit El.
    assert real(name="סופר ספיר בית אל* ת.").city_key == "בית אל"
