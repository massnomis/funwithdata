from pathlib import Path

import pandas as pd
from pipeline import clean as C
from pipeline import localities as L

HEADER = (
    "settlement_code,settlement,gush,chelka,sub_chelka,deal_date,deal_amount,declared_amount,"
    "deal_nature,portion,year_built,asset_area,room_num,scraped_at,first_seen"
)
SEEN = "2026-09-19 10:23:28.860986+00"
FIRST = "2026-09-19 11:21:49.851975+00:00"


def row(
    code="70",
    date="01/09/2026",
    amount="2000000",
    nature="דירה בבית קומות",
    portion="1.000",
    area="100",
    extra="",
):
    return f"{code},אשדוד,2815,17,054,{date},{amount},{amount},{nature},{portion},2011,{area},3,{SEEN},{FIRST}{extra}"


def write(tmp_path: Path, rows: list[str]) -> Path:
    path = tmp_path / "archive.csv"
    path.write_text("﻿" + HEADER + "\n" + "\n".join(rows) + "\n", encoding="utf-8")
    return path


def test_parse_itm_splits_twelve_digits():
    assert L.parse_itm("174014614251") == (174014, 614251)
    assert L.parse_itm(174014614251.0) == (174014, 614251)
    assert L.parse_itm("12345") is None
    assert L.parse_itm("") is None
    assert L.parse_itm(None) is None


def test_each_home_sale_gets_one_reason(tmp_path):
    rows = [
        row(),  # clean: 2,000,000 / 100 m² = 20,000 per m²
        row(portion="0.500"),  # partial share
        row(area="0"),  # no area
        row(amount="5000"),  # below the amount floor
        row(amount="900000000", area="100"),  # 9,000,000 per m², above the ceiling
        row(nature="קרקע"),  # not a home
        row(date="31/02/2026"),  # the date does not exist; it is counted as unparseable
    ]
    deals, stats = C.load(write(tmp_path, rows))
    reasons = deals["price_reason"].tolist()
    assert reasons[0] == "clean"
    assert reasons[1] == "partial_share"
    assert reasons[2] == "area_missing_or_implausible"
    assert reasons[3] == "amount_implausible"
    assert reasons[4] == "price_per_m2_implausible"
    assert reasons[5] == "not_home"
    assert reasons[6] == "date_unparseable"
    assert stats["parse_failures"]["deal_date"] == 1
    assert deals["is_clean"].sum() == 1


def test_exact_deal_copies_are_dropped_and_counted(tmp_path):
    rows = [row(), row()]
    deals, stats = C.load(write(tmp_path, rows))
    assert stats["rows_read"] == 2
    assert stats["duplicate_full_rows"] == 1
    assert stats["duplicate_deal_keys_dropped"] == 1
    assert len(deals) == 1


def test_dedupe_ignores_scrape_columns(tmp_path):
    raw = pd.DataFrame(
        {col: ["x", "x"] for col in C.DEAL_KEY}
        | {"scraped_at": ["a", "b"], "first_seen": ["c", "d"]}
    )
    kept, dropped = C.dedupe(raw)
    assert dropped == 1 and len(kept) == 1


def test_blank_code_is_kept_but_never_priced(tmp_path):
    deals, _ = C.load(write(tmp_path, [row(code="")]))
    assert deals["settlement_code"].tolist() == [""]
    assert deals["price_reason"].tolist() == ["no_settlement_code"]
    assert not deals["is_clean"].any()
