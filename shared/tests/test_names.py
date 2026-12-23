from shared.names import TOWN_ALIASES, city_form, match_key


def test_city_form_keeps_the_display_key_supermarkets_has_always_used():
    assert city_form("תל אביב - יפו") == "תל אביב יפו"
    assert city_form("קריית-שמונה") == "קרית שמונה"
    assert city_form("בני ברק'") == "בני ברק"
    assert city_form(None) == ""


def test_match_key_folds_spellings_of_one_town():
    assert match_key("קריית גת") == match_key("קרית גת")
    assert match_key("תל אביב-יפו") == match_key("תל־אביב–יפו") == "תלאביב"
    assert match_key("תל אביב -יפו") == "תלאביב"
    assert match_key("מחנה יהודית*") == match_key("מחנה יהודית")


def test_yafo_is_dropped_only_as_a_suffix():
    assert match_key("יפו") == "יפו"  # a bare name is never emptied
    assert match_key("יפות") == "יפות"  # a word that contains it is left alone


def test_every_alias_maps_to_the_same_key_as_its_target():
    for old, new in TOWN_ALIASES.items():
        assert match_key(old) == match_key(new), (old, new)


def test_empty_names_have_an_empty_key():
    assert match_key(None) == ""
    assert match_key("") == ""
    assert match_key("  -  ") == ""
