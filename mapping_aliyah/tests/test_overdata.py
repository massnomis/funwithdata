import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mapdata  # noqa: E402
import overdata  # noqa: E402

LABELS = {"B": ("תעשייה", "Manufacturing"), "D": ("בינוי", "Construction")}


def row(code, **shares):
    r = {"LocalityCode": str(code)}
    r.update({f"Indst{k}_pcnt": str(v) for k, v in shares.items()})
    return r


def test_industry_main_second_ignores_x_and_blank():
    rows = [row(1, B=30.0, D=12.5, X=50.0, C="")]
    got = overdata.industry_rows(rows, LABELS)["1"]
    assert got["industry_main_code"] == "B" and got["industry_main_pct"] == 30.0
    assert got["industry_main"] == "תעשייה"
    assert got["industry_second_code"] == "D" and got["industry_second"] == "בינוי"


def test_industry_tie_goes_to_earlier_letter_and_duplicates_collapse():
    rows = [row(2, D=20, B=20), row(2, F=99), row(3, X=100), row("", B=5)]
    got = overdata.industry_rows(rows, LABELS)
    assert got["2"]["industry_main_code"] == "B"
    assert "3" not in got and list(got) == ["2"]


def test_industry_without_labels_has_only_codes():
    got = overdata.industry_rows([row(9, A=40)], {})["9"]
    assert got == {"industry_main_code": "A", "industry_main_pct": 40.0}


def test_founding_periods_use_estab_fixed():
    feats = [
        {"properties": {"value3": "531", "estab_fixed": "1948 - 1967", "estab_period": "1967 - 1948"}},
        {"properties": {"value3": "7", "estab_fixed": "אין מידע"}},
        {"properties": {"value3": "8", "estab_fixed": ""}},
        {"properties": {"value3": "1290", "estab_fixed": "עד 1919"}},
    ]
    assert overdata.founding_periods(feats) == {"531": "1948 - 1967", "1290": "עד 1919"}


def _collection():
    def f(key, name):
        return {"properties": {"key": key, "name_he": name}}

    return {"features": [f("cbs-1", "אלף"), f("cbs-2", "טייבה"), f("cbs-3", "טייבה"),
                         f("osm-node-9", "אלף"), f("cbs-2710", "אום אל-פחם")]}


def test_mosque_counts_exact_alias_and_ambiguous():
    names = overdata.unique_names(_collection())
    assert "טייבה" not in names and names["אלף"] == "1"  # shared name dropped; osm ignored
    recs = [
        {"שם היישוב": "אלף ", "שם המסגד": "א"},
        {"שם היישוב": "אלף", "שם המסגד": "א"},  # duplicate pair
        {"שם היישוב": "אלף", "שם המסגד": "ב"},
        {"שם היישוב": "אום אלפחם", "שם המסגד": "ג"},  # alias
        {"שם היישוב": "טייבה", "שם המסגד": "ד"},
    ]
    counts, unmatched = overdata.mosque_counts(recs, names)
    assert counts == {"1": 2, "2710": 1} and unmatched == ["טייבה"]


def test_enrich_adds_fields_only_to_israeli_places_and_sources():
    c = _collection()
    c["sources"] = {"x": 1}
    n = overdata.enrich(c, {"1": {"industry_main_code": "B", "industry_main_pct": 30.0}}, {"1": "עד 1919"}, {"1": 2})
    p = c["features"][0]["properties"]
    assert p["industry_main_code"] == "B" and p["founding_period"] == "עד 1919" and p["mosques"] == 2
    assert p["mosques_source"] and p["industry_source"] and p["founding_period_source"]
    assert "mosques" not in c["features"][3]["properties"]
    assert n["industry"] == n["founding_period"] == n["mosques"] == 1
    assert {"x", "over_industry_2008", "over_founding_period", "over_mosques"} <= set(c["sources"])


def test_tooltip_shows_new_rows_and_hides_empty_ones():
    p = {"industry_main_code": "I", "industry_main_pct": 23.0, "industry_second_code": "K",
         "industry_second_pct": 8.1, "founding_period": "עד 1919", "mosques": 3}
    lines = mapdata.tooltip_lines(p)
    text = " ".join(lines.values())
    assert "section I, 23% of employed (2008 census); then section K 8%" in text
    assert "Mosques: 3" in text and "Founding period: עד 1919" in text
    assert "Mosques" not in " ".join(mapdata.tooltip_lines({"mosques": None}).values())


def test_real_legend_covers_a_to_o_and_labels_default():
    assert set(overdata.INDUSTRY_LABELS) == set(overdata.SECTIONS) and "X" not in overdata.INDUSTRY_LABELS
    got = overdata.industry_rows([row(2710, D=32.3, E=20.0, X=5.0)])["2710"]
    assert got["industry_main"].startswith("בינוי") and got["industry_main_en"].startswith("Construction")
    assert got["industry_second"].startswith("מסחר סיטונאי")


def origin_row(code, **kw):
    cols = dict(j_isr_pcnt="", j_abr_pcnt="", aliya1960_pcnt="", aliya61_89_pcnt="", aliya90_01_pcnt="",
                aliya2002_pcnt="", israel_pcnt="", asia_pcnt="", africa_pcnt="", europe_pcnt="", america_pcnt="")
    cols.update({k: str(v) for k, v in kw.items()})
    return {"LocalityCode": str(code), **cols}


def test_origin_rows_fields_main_group_and_blanks():
    got = overdata.origin_rows([
        origin_row(5000, j_isr_pcnt=72.8, j_abr_pcnt=27.2, israel_pcnt=37.2, asia_pcnt=15.2, africa_pcnt=9.1,
                   europe_pcnt=34.2, america_pcnt=4.3, aliya1960_pcnt=39.8, aliya2002_pcnt=7.0),
        origin_row(5000, israel_pcnt=99),  # duplicate code: first wins
        origin_row(6, asia_pcnt=40, africa_pcnt=40, israel_pcnt=0),  # tie goes to the earlier group
        origin_row(7),  # nothing at all: left out
        origin_row(8, j_isr_pcnt=0, israel_pcnt=0, asia_pcnt=0),  # zeros only: shares kept, no main group
    ])
    tlv = got["5000"]
    assert tlv["jewish_origin_main"] == "Israel" and tlv["jewish_origin_main_pct"] == 37.2
    assert tlv["jew_origin_europe_pct"] == 34.2 and tlv["jew_aliya_to1960_pct"] == 39.8
    assert "jew_aliya_1961_1989_pct" not in tlv  # blank source cell stays blank
    assert got["6"]["jewish_origin_main"] == "Asia" and got["6"]["jew_origin_israel_pct"] == 0.0
    assert "7" not in got
    assert "jewish_origin_main" not in got["8"] and got["8"]["jew_born_israel_pct"] == 0.0


def test_enrich_origin_counts_and_sources():
    c = _collection()
    c["sources"] = {}
    n = overdata.enrich(c, {}, {}, {}, {"1": {"jewish_origin_main": "Asia", "jewish_origin_main_pct": 50.0}})
    assert c["features"][0]["properties"]["jewish_origin_main"] == "Asia"
    assert c["features"][0]["properties"]["origin_source"]
    assert n["origin"] == n["origin_main"] == 1
    assert {"over_origin_2008", "cbs_origin_legend_2008"} <= set(c["sources"])


def test_tooltip_origin_and_aliya_rows():
    p = {"jewish_origin_main": "Israel", "jewish_origin_main_pct": 43.0, "jew_origin_israel_pct": 43.0,
         "jew_origin_asia_pct": 2.0, "jew_origin_africa_pct": 4.0, "jew_origin_europe_pct": 41.0,
         "jew_origin_america_pct": 10.0, "jew_born_abroad_pct": 27.2, "jew_aliya_to1960_pct": 39.8,
         "jew_aliya_1961_1989_pct": 24.7, "jew_aliya_1990_2001_pct": 28.4, "jew_aliya_2002plus_pct": 7.0}
    lines = mapdata.tooltip_lines(p)
    text = " ".join(lines.values())
    assert "Jewish origin (2008): Israel 43% of Jews" in text
    assert "Israel 43% · Asia 2% · Africa 4% · Europe 41% · America 10%" in text
    assert "Jewish aliya (2008): 27% of Jews born abroad" in text and "2002+ 7%" in text
    assert "Jewish origin" not in " ".join(mapdata.tooltip_lines({"mosques": 1}).values())
