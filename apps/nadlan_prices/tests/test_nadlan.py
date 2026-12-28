import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cbs
import colors
import crawl
import source
from db import Store

DOC = {
    "settlementID": 5000,
    "settlementName": "Tel Aviv",
    "x": 180000,
    "y": 665000,
    "version": "01-01-2026",
    "trends": {
        "rooms": [
            {
                "numRooms": 3,
                "graphData": [
                    {"year": 2025, "month": 3, "settlementPrice": 2000000, "countryPrice": 1500000},
                    {
                        "year": 2025,
                        "month": 6,
                        "settlementPrice": float("nan"),
                        "countryPrice": "1600000",
                    },
                ],
                "summary": {"lastYearAvgPrice": 2100000, "priceDifferencePercentage": 3.5},
            },
            {"numRooms": 4, "graphData": [], "summary": {"lastYearAvgPrice": 3000000}},
        ],
        "indexes": {"yield": 2.8, "priceIncreases": 4.1},
    },
    "otherNeighborhoods": [{"id": 7, "title": "Old North"}],
}


def test_parse_json_handles_bom_and_nan():
    assert source.parse_json(b'\xef\xbb\xbf{"a": NaN, "b": 1}') == {"a": None, "b": 1}


def test_itm_to_wgs84_lands_in_israel():
    lat, lon = source.itm_to_wgs84(180000, 665000)
    assert 31 < lat < 34 and 34 < lon < 36
    assert source.itm_to_wgs84(None, 1) is None


def test_settlement_ids():
    idx = {"a": [1, 2, 5000], "b": [3, 4, 5000], "c": [1, 1, 3000], "d": "junk", "e": [1, 2, 0]}
    assert source.settlement_ids(idx) == [3000, 5000]


def test_parse_page():
    page = source.parse_page("settlement", "buy", DOC)
    assert page["id"] == 5000 and page["lat"] and page["neighborhoods"] == [(7, "Old North")]
    assert page["series"][0] == ("3", 2025, 3, 2000000.0, 1500000.0)
    assert page["series"][1][3] is None and page["series"][1][4] == 1600000.0
    assert ("4", 3000000.0, None) in page["summary"]
    assert page["indexes"]["yield"] == 2.8


def test_parse_page_requires_id():
    with pytest.raises(ValueError):
        source.parse_page("settlement", "buy", {})


class FakeResponse:
    def __init__(self, status, content=b"{}"):
        self.status_code, self.content = status, content


class FakeSession:
    def __init__(self, *responses):
        self.headers, self.responses, self.calls = {}, list(responses), 0

    def get(self, url, timeout):
        self.calls += 1
        return self.responses.pop(0)


def test_client_missing_file_is_none_and_delay_applies():
    sleeps, now = [], [100.0]
    client = source.Client(
        5,
        FakeSession(FakeResponse(403), FakeResponse(200, b'{"x": 1}')),
        sleep=sleeps.append,
        clock=lambda: now[0],
    )
    assert client.get("a") is None
    assert client.get("b") == {"x": 1}
    assert sleeps == [5.0]


def test_client_server_error_raises():
    client = source.Client(0, FakeSession(FakeResponse(500)), sleep=lambda s: None)
    with pytest.raises(source.SourceError):
        client.get("a")


def test_store_roundtrip_and_tables(tmp_path):
    st = Store(tmp_path / "t.sqlite")
    st.save_page("settlement", "buy", source.parse_page("settlement", "buy", DOC))
    assert st.is_fresh("settlement", 5000, "buy", 1)
    assert not st.is_fresh("settlement", 5000, "rent", 1)
    assert st.neighborhood_ids() == [7]
    t = st.places_table("settlement", "buy", "3")
    assert t.loc[0, "price"] == 2100000 and t.loc[0, "country_price"] == 1600000
    assert t.loc[0, "yield"] == 2.8
    assert len(st.series_table("settlement", 5000, "buy", "3")) == 2
    assert st.coverage()["settlements"] == 1
    st.save_page("settlement", "buy", source.parse_page("settlement", "buy", DOC))  # idempotent
    assert len(st.series_table("settlement", 5000, "buy", "3")) == 2


def test_crawl_stops_when_everything_is_refused(tmp_path):
    st = Store(tmp_path / "t.sqlite")
    st.save_settlement_ids(list(range(1, 100)))
    client = source.Client(0, FakeSession(*[FakeResponse(403)] * 99), sleep=lambda s: None)
    with pytest.raises(crawl.Stop):
        crawl.run(st, client, only="settlements", log=lambda m: None, sleep=lambda s: None)


def test_crawl_skips_fresh_pages(tmp_path):
    st = Store(tmp_path / "t.sqlite")
    st.save_settlement_ids([5000])
    st.save_page("settlement", "buy", source.parse_page("settlement", "buy", DOC))
    sess = FakeSession(FakeResponse(404))  # only the rent page is requested
    tally = crawl.run(
        st,
        source.Client(0, sess, sleep=lambda s: None),
        only="settlements",
        log=lambda m: None,
        sleep=lambda s: None,
    )
    assert sess.calls == 1 and tally.skipped == 1 and tally.missing == 1


def test_colors_scale_and_missing():
    out = colors.scale(pd.Series([1.0, 2.0, 3.0, None]))
    assert len(out) == 4 and out[3] == [138, 138, 138, 255]  # solid grey no-data
    assert out[0][:3] == [15, 122, 69] and out[2][:3] == [214, 59, 59]  # cheap green, dear red
    assert all(c[3] == 255 for c in out)  # solid fills, no half-shading
    div = colors.scale(pd.Series([-5.0, 0.0, 5.0]), diverging=True)
    assert div[0][1] > div[0][0] and div[2][0] > div[2][1]  # falling green, rising red
    rev = colors.scale(pd.Series([1.0, 3.0]), reverse=True)  # yield/counts
    assert rev[0][:3] == [214, 59, 59] and rev[1][:3] == [15, 122, 69]  # low red, high green


def test_cbs_parse_and_rebase():
    doc = {
        "month": [
            {
                "code": 60100,
                "name": "x",
                "date": [
                    {"year": 2026, "month": 2, "percent": 1.0, "currBase": {"value": 110.0}},
                    {"year": 2026, "month": 1, "percent": 0.5, "currBase": {"value": 100.0}},
                ],
            }
        ]
    }
    df = cbs.parse(doc)
    assert set(df["region"]) == {"North"}
    rb = cbs.rebase(df, pd.Timestamp(2026, 1, 1))
    assert rb["rebased"].max() == pytest.approx(110.0)


def test_urban_join_matches_spellings():
    import urban

    cities = pd.DataFrame(
        [{"key": urban.normalize("קריית מוצקין"), "name": "קריית מוצקין", "units_pipeline": 10}]
    )
    towns = pd.DataFrame(
        [{"id": 1, "settlement_name": "קרית מוצקין"}, {"id": 2, "settlement_name": "תל אביב -יפו"}]
    )
    out = urban.join(towns, cities)
    assert out.loc[0, "units_pipeline"] == 10 and pd.isna(out.loc[1, "units_pipeline"])


def test_urban_file_loads():
    import urban

    df, meta = urban.load()
    assert len(df) == 81 and meta["license"].endswith("/by/4.0/")


def test_boundaries_build_and_join(tmp_path):
    import json

    import build_boundaries
    import geo

    src = tmp_path / "m.geojson"
    sq = lambda x, y: [[x, y], [x + 0.01, y], [x + 0.01, y + 0.01], [x, y + 0.01], [x, y]]  # noqa: E731
    src.write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "properties": {"name:he": "נווה מדבר"},
                        "geometry": {"type": "Polygon", "coordinates": [sq(34.0, 31.0)]},
                    },
                    {
                        "type": "Feature",
                        "properties": {"name:he": "נווה מדבר"},
                        "geometry": {"type": "Polygon", "coordinates": [sq(34.02, 31.0)]},
                    },
                    {
                        "type": "Feature",
                        "properties": {"name:he": "קרית ים"},
                        "geometry": {"type": "Polygon", "coordinates": [sq(35.0, 32.0)]},
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    out = tmp_path / "o.geojson"
    assert build_boundaries.build(src, out) == 2
    b = geo.load(out)
    towns = pd.DataFrame(
        [
            {
                "id": 1,
                "label": "נוה מדבר",
                "settlement_name": "נווה מדבר",
                "price": 1.0,
                "lat": 31.0,
                "lon": 34.0,
            },
            {
                "id": 2,
                "label": "כפר",
                "settlement_name": "כפר לא קיים",
                "price": 2.0,
                "lat": 31.0,
                "lon": 34.0,
            },
            {
                "id": 3,
                "label": "קריית ים",
                "settlement_name": "קרית ים",
                "price": 3.0,
                "lat": 32.0,
                "lon": 35.0,
            },
        ],
        index=[10, 11, 12],
    )
    cov = geo.coverage(towns, b)
    assert cov.tolist() == [True, False, True]
    fc = geo.choropleth(towns[cov], towns.loc[cov, "price"], b, False, lambda v: f"{v:.0f}")
    assert len(fc["features"]) == 2
    assert all(len(f["properties"]["fill"]) == 4 for f in fc["features"])
    # the merged polygon has both parts
    assert fc["features"][0]["geometry"]["type"] in ("Polygon", "MultiPolygon")


def test_lotteries_parse_and_town_summary():
    import lotteries

    recs = [
        {
            "LotteryId": 1,
            "ProjectId": 10,
            "LamasName": "יהוד",
            "PriceForMeter": "18,000.00",
            "LotteryHousingUnits": 10,
            "Subscribers": 100,
            "Winners": 10,
            "LotteryExecutionDate": "2024-01-01 10:00:00",
        },
        {
            "LotteryId": 1,
            "ProjectId": 10,
            "LamasName": "יהוד",
            "PriceForMeter": "18,000.00",
            "LotteryHousingUnits": 10,
            "Subscribers": 100,
            "Winners": 10,
            "LotteryExecutionDate": "2024-01-01 10:00:00",
        },
        {
            "LotteryId": 2,
            "ProjectId": 11,
            "LamasName": "יהוד",
            "PriceForMeter": "20,000.00",
            "LotteryHousingUnits": 30,
            "Subscribers": 300,
            "Winners": 30,
            "LotteryExecutionDate": "2024-06-01 10:00:00",
        },
        {
            "LotteryId": 3,
            "ProjectId": 12,
            "LamasName": "בית שמש",
            "PriceForMeter": "-",
            "LotteryHousingUnits": 5,
            "Subscribers": 5,
            "Winners": 5,
            "LotteryExecutionDate": "2024-06-01 10:00:00",
        },
    ]
    df = lotteries.parse(recs)
    assert df["price_m2"].isna().sum() == 1
    t = lotteries.by_town(df).set_index("town")
    assert t.loc["יהוד", "units"] == 40  # each lottery counted once
    assert t.loc["יהוד", "lotteries"] == 2
    assert t.loc["יהוד", "median_price_m2"] == 19000
    assert t.loc["יהוד", "demand"] == 10
    assert "בית שמש" not in t.index  # no price, so not summarised


def test_over_deals_split_capped_week_and_resume(tmp_path):
    import sqlite3
    from datetime import date

    import over_deals as O

    class Resp:
        def __init__(self, status, body=None, headers=None):
            self.status_code, self._body, self.headers = status, body or {}, headers or {}

        def json(self):
            return self._body

    class Sess:
        headers = {}

        def __init__(self):
            self.calls = []

        def get(self, url, params, timeout):
            self.calls.append(params)
            start, end = params["date_from"], params["date_to"]
            if start != end:  # any window longer than a day is capped
                return Resp(200, {"total": 10000, "total_capped": True, "data": []})
            row = {
                "date": start,
                "amount": 1.0,
                "price_per_sqm_normalized": 100,
                "settlement": "X",
                "addresses": ["a", "b"],
            }
            return Resp(200, {"total": 1, "total_capped": False, "data": [row]})

    conn = sqlite3.connect(tmp_path / "d.sqlite")
    sess = Sess()
    n = O.run(
        conn,
        date(2024, 3, 1),
        date(2024, 3, 7),
        log=lambda m: None,
        sleep=lambda s: None,
        session=sess,
    )
    assert n == 7  # one deal per day, no duplicates
    assert conn.execute("SELECT COUNT(*) FROM deals").fetchone()[0] == 7
    assert (
        conn.execute(
            "SELECT rows FROM deal_windows WHERE start='2024-03-01' AND end='2024-03-07'"
        ).fetchone()[0]
        == 7
    )
    # a rerun fetches nothing new
    sess2 = Sess()
    assert (
        O.run(
            conn,
            date(2024, 3, 1),
            date(2024, 3, 7),
            log=lambda m: None,
            sleep=lambda s: None,
            session=sess2,
        )
        == 0
    )
    assert sess2.calls == []
    assert conn.execute("SELECT COUNT(*) FROM deals").fetchone()[0] == 7


def test_over_deals_row_shape():
    import over_deals as O

    row = O._row({"date": "2026-07-26", "amount": 3420000, "addresses": ["א", "ב"], "rooms": 3})
    assert row[0] == "2026-07-26" and row[14] == "א; ב" and len(row) == 15


def test_over_history_dates_and_console_row_mapping():
    import over_history as H

    assert H.iso_date("21/02/2024") == "2024-02-21"
    assert H.iso_date("31.12.1998") == "1998-12-31"
    assert H.iso_date("2024-02-21") == "2024-02-21"
    assert H.iso_date("") is None and H.iso_date("Feb 2024") is None

    row = H.row_for_deals(
        {
            "deal_date": "26/06/2024",
            "deal_amount": "6200000",
            "declared_amount": "6200000",
            "deal_nature": "דירה בבית קומות",
            "asset_area": "121",
            "room_num": "5",
            "year_built": "1990",
            "portion": "0.500",
            "settlement": "ראש העין",
            "settlement_code": "2640",
            "gush": "5485",
            "chelka": "007",
            "sub_chelka": "",
        }
    )
    assert row[0] == "2024-06-26" and row[1] == 6200000.0 and row[3] == "דירה בבית קומות"
    assert row[4] == 121.0 and row[5] == 5.0 and row[6] == 1990 and row[7] == 0.5
    assert row[8] == pytest.approx(6200000 / (121 * 0.5))
    assert (
        row[10] == "2640"
        and row[11] == "5485"
        and row[12] == "007"
        and row[13] is None
        and row[14] is None
    )

    blank = H.row_for_deals(
        {
            "deal_date": "01/01/1999",
            "deal_amount": "0",
            "asset_area": "0",
            "portion": "1",
            "year_built": "0",
        }
    )
    assert blank[8] is None and blank[6] is None
    assert H.row_for_deals({"deal_date": "n/a"}) is None


def test_over_history_loads_a_year_and_replaces_it(tmp_path):
    import sqlite3

    import over_deals as O
    import over_history as H

    csv_path = tmp_path / "over_deals_1999.csv"
    csv_path.write_text(
        "﻿settlement_code,settlement,gush,chelka,sub_chelka,deal_date,deal_amount,declared_amount,"
        "deal_nature,portion,year_built,asset_area,room_num,scraped_at,first_seen\n"
        "2011,ינון,6649,251,003,14/04/1999,93891,93891,קרקע,1.000,0,0,0,x,y\n"
        "2011,ינון,6649,251,004,,100,100,דירה,1.000,1990,80,3,x,y\n"
        "2011,ינון,6649,252,005,03/11/1999,200000,200000,דירה,0.500,1990,100,4,x,y\n",
        encoding="utf-8",
    )
    db_path = tmp_path / "nadlan.sqlite"
    conn = sqlite3.connect(db_path)
    conn.executescript(O.SCHEMA)
    # an API row for 2024 must not be touched by loading 1999
    conn.execute(
        "INSERT INTO deals (date, amount, settlement_code) VALUES ('2024-02-01', 5, '2011')"
    )
    conn.commit()

    assert H.load_file(conn, csv_path, 1999) == (2, 1)
    assert H.load_file(conn, csv_path, 1999) == (2, 1)  # loading again replaces, it does not double
    assert conn.execute("SELECT COUNT(*) FROM deals WHERE date LIKE '1999-%'").fetchone()[0] == 2
    assert conn.execute("SELECT COUNT(*) FROM deals WHERE date = '2024-02-01'").fetchone()[0] == 1
    conn.close()


def test_over_history_skips_api_years(tmp_path, capsys):
    import over_history as H

    (tmp_path / "over_deals_2024.csv").write_text("settlement_code\n", encoding="utf-8")
    (tmp_path / "over_deals_2023.csv").write_text(
        "settlement_code,deal_date,deal_amount\n2011,05/05/2023,100\n", encoding="utf-8"
    )
    H.main(["--dir", str(tmp_path), "--db", str(tmp_path / "x.sqlite")])
    out = capsys.readouterr().out
    assert "over_deals_2024.csv: skipped" in out
    assert "over_deals_2023.csv: 1 deals stored" in out


def test_over_history_loads_the_full_history_by_default(tmp_path, capsys):
    import over_history as H

    (tmp_path / "over_deals_1997.csv").write_text(
        "settlement_code,deal_date,deal_amount\n2011,05/05/1997,100\n", encoding="utf-8"
    )
    (tmp_path / "over_deals_1998.csv").write_text(
        "settlement_code,deal_date,deal_amount\n2011,05/05/1998,100\n", encoding="utf-8"
    )
    H.main(["--dir", str(tmp_path), "--db", str(tmp_path / "x.sqlite")])
    out = capsys.readouterr().out
    assert H.KEEP_FROM_YEAR == 1998
    assert "over_deals_1997.csv: skipped, before 1998" in out
    assert "over_deals_1998.csv: 1 deals stored" in out
    # --from-year can still trim the start
    H.main(["--dir", str(tmp_path), "--db", str(tmp_path / "x.sqlite"), "--from-year", "2021"])
    assert "over_deals_1998.csv: skipped, before 2021" in capsys.readouterr().out


def test_deals_csv_has_english_headers_and_a_bom():
    import deals as dealmod

    df = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-03-01"]),
            "settlement": ["קצרין"],
            "settlement_code": [4100],
            "addresses": ["דליות 1"],
            "nature": ["דירה בבית קומות"],
            "amount": [1_200_000.0],
            "area_sqm": [80.0],
            "ppm": [15_000.0],
            "rooms": [4.0],
            "year_built": [1985],
            "gush": [1],
            "helka": [2],
            "key": ["קצרין"],
            "quarter": pd.to_datetime(["2026-01-01"]),
        }
    )
    raw = dealmod.to_csv(df)
    assert raw.startswith(b"\xef\xbb\xbf")
    header, row = raw.decode("utf-8-sig").splitlines()
    assert header.split(",")[:4] == [
        "deal_date",
        "place_hebrew",
        "place_english",
        "settlement_code",
    ]
    assert "key" not in header and "quarter" not in header
    assert row.startswith("2026-03-01,קצרין,Katzrin,4100")


def _fake_over_session(per_day):
    """A fake over.org.il session: per_day(day) gives that day's deal count."""
    from datetime import date, timedelta

    class Resp:
        status_code, headers = 200, {}

        def __init__(self, body):
            self._body = body

        def json(self):
            return self._body

    class Sess:
        headers = {}

        def __init__(self):
            self.calls = []

        def get(self, url, params, timeout):
            self.calls.append(dict(params))
            d = date.fromisoformat(params["date_from"])
            last = date.fromisoformat(params["date_to"])
            rows = []
            while d <= last:
                rows += [{"date": d.isoformat(), "amount": 1.0, "settlement": "X"}] * per_day(d)
                d += timedelta(days=1)
            off = params["offset"]
            return Resp({"total": len(rows), "data": rows[off : off + params["limit"]]})

    return Sess()


def test_over_deals_refresh_replaces_recent_days_without_duplicates(tmp_path):
    import sqlite3
    from datetime import date

    import over_deals as O

    conn = sqlite3.connect(tmp_path / "d.sqlite")
    quiet = dict(log=lambda m: None, sleep=lambda s: None)
    # first download: one deal a day for 1-14 March
    O.run(
        conn, date(2026, 3, 1), date(2026, 3, 14), session=_fake_over_session(lambda d: 1), **quiet
    )
    assert conn.execute("SELECT COUNT(*) FROM deals").fetchone()[0] == 14
    # later the source has two a day (late reports); refresh the last 7 days up to 14 March
    r = O.refresh(conn, date(2026, 3, 14), 7, session=_fake_over_session(lambda d: 2), **quiet)
    assert r == {"added": 7, "weeks": 1, "kept": 0}
    counts = dict(conn.execute("SELECT date, COUNT(*) FROM deals GROUP BY date").fetchall())
    assert counts["2026-03-07"] == 1 and counts["2026-03-08"] == 2 and counts["2026-03-14"] == 2
    # running it again changes nothing
    r = O.refresh(conn, date(2026, 3, 14), 7, session=_fake_over_session(lambda d: 2), **quiet)
    assert r["added"] == 0
    assert conn.execute("SELECT COUNT(*) FROM deals").fetchone()[0] == 21


def test_over_deals_refresh_keeps_rows_when_source_shrinks(tmp_path):
    import sqlite3
    from datetime import date

    import over_deals as O

    conn = sqlite3.connect(tmp_path / "d.sqlite")
    quiet = dict(log=lambda m: None, sleep=lambda s: None)
    O.run(
        conn, date(2026, 3, 8), date(2026, 3, 14), session=_fake_over_session(lambda d: 3), **quiet
    )
    r = O.refresh(conn, date(2026, 3, 14), 7, session=_fake_over_session(lambda d: 1), **quiet)
    assert r == {"added": 0, "weeks": 1, "kept": 1}
    assert conn.execute("SELECT COUNT(*) FROM deals").fetchone()[0] == 21


def test_over_deals_refresh_fills_a_gap_older_than_the_lookback(tmp_path):
    import sqlite3
    from datetime import date

    import over_deals as O

    conn = sqlite3.connect(tmp_path / "d.sqlite")
    quiet = dict(log=lambda m: None, sleep=lambda s: None)
    O.run(
        conn, date(2026, 1, 1), date(2026, 1, 7), session=_fake_over_session(lambda d: 1), **quiet
    )
    # the job did not run for two months; a 7-day refresh still starts on 8 January
    assert O.refresh_start(conn, date(2026, 3, 14), 7) == date(2026, 1, 8)
    O.refresh(conn, date(2026, 3, 14), 7, session=_fake_over_session(lambda d: 1), **quiet)
    n, first, last = conn.execute("SELECT COUNT(*), MIN(date), MAX(date) FROM deals").fetchone()
    assert (n, first, last) == (73, "2026-01-01", "2026-03-14")


def test_over_deals_refresh_splits_a_capped_week(tmp_path, monkeypatch):
    import sqlite3
    from datetime import date

    import over_deals as O

    monkeypatch.setattr(O, "CAP", 10)
    conn = sqlite3.connect(tmp_path / "d.sqlite")
    sess = _fake_over_session(lambda d: 3)  # 21 a week is over the cap of 10
    r = O.refresh(
        conn, date(2026, 3, 14), 7, session=sess, log=lambda m: None, sleep=lambda s: None
    )
    assert r["added"] == 21
    assert sum(1 for c in sess.calls if c["date_from"] == c["date_to"]) == 7
