"""Run the whole app on a small synthetic database for every combination of the sidebar choices.

Each combination opens every view in the navigation. A raw traceback anywhere (the KeyError on an
empty frame was one) fails the test.
"""

import itertools
import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

import cbs  # noqa: E402
import lotteries  # noqa: E402
import ui  # noqa: E402
from db import Store  # noqa: E402
from over_deals import SCHEMA as DEALS_SCHEMA  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

TOWNS = [  # id, Hebrew name (as the Tax Authority spells it), lat, lon, deals in the last year
    (5000, "תל אביב -יפו", 32.08, 34.78, 120),
    (3000, "ירושלים", 31.77, 35.21, 90),
    (4000, "חיפה", 32.79, 34.99, 60),
    (7000, "נופית", 32.7, 35.1, 3),  # a tiny place: must not be ranked
    (9999, "יישוב ללא קו גבול", 31.0, 34.8, 50),  # no polygon: drawn as a dot
    (8888, "יישוב ללא נתונים", 31.5, 34.9, 0),  # no figures at all
]
HOODS = [
    (5000, 1, "צהלה"),
    (5000, 2, "תל ברוך"),
    (5000, 3, "שכונה ללא נתונים"),
    (3000, 4, "שכונה בירושלים"),
]


def build_db(path: Path) -> None:
    st = Store(path)
    db = st._db
    for tid, name, lat, lon, _ in TOWNS:
        db.execute(
            "INSERT INTO places VALUES ('settlement',?,?,?,?,?,?)", (tid, name, tid, name, lat, lon)
        )
    for tid, nid, name in HOODS:
        town = next(t for t in TOWNS if t[0] == tid)
        db.execute(
            "INSERT INTO places VALUES ('neighborhood',?,?,?,?,?,?)",
            (nid, name, tid, town[1], town[2], town[3]),
        )
        db.execute("INSERT INTO neighborhoods VALUES (?,?,?)", (tid, nid, name))
    priced = {
        5000: 3_000_000.0,
        3000: 2_400_000.0,
        4000: 1_800_000.0,
        7000: 5_800_000.0,
        9999: 1_100_000.0,
    }
    hood_priced = {1: 3_500_000.0, 2: 2_900_000.0, 4: 2_100_000.0}
    for kind, table in (("settlement", priced), ("neighborhood", hood_priced)):
        for pid, base in table.items():
            for market, mult in (("buy", 1.0), ("rent", 0.0025)):
                if kind == "neighborhood" and market == "rent":
                    continue  # neighbourhood rent exists only in neighborhood_rent
                for i, rooms in enumerate(("all", "3", "4", "5")):
                    price = base * mult * (0.8 + 0.12 * i)
                    db.execute(
                        "INSERT INTO summary VALUES (?,?,?,?,?,?)",
                        (kind, pid, market, rooms, price, 2.5 - pid % 5),
                    )
                    for y, m in ((2025, 3), (2025, 6), (2026, 3), (2026, 6)):
                        db.execute(
                            "INSERT INTO series VALUES (?,?,?,?,?,?,?,?)",
                            (
                                kind,
                                pid,
                                market,
                                rooms,
                                y,
                                m,
                                price * (1 + (y - 2026) * 0.03),
                                price * 0.9,
                            ),
                        )
            db.execute(
                "INSERT INTO indexes VALUES (?,?,?,?,?,?)", (kind, pid, "buy", 1.0, 3.1, 0.0)
            )
            db.execute(
                "INSERT INTO fetched VALUES (?,?,?,?,?,?)",
                (kind, pid, "buy", "ok", "2026-12-08T09:00:00+00:00", "20-08-2026"),
            )
    db.execute("INSERT INTO neighborhood_rent VALUES (1, 5000, 'צהלה', 7500)")
    db.execute("INSERT INTO neighborhood_rent VALUES (2, 5000, 'תל ברוך', 6900)")
    db.execute(
        "INSERT INTO fetched VALUES ('settlement', 5000, 'rent', 'ok', '2026-12-08T09:00:00+00:00', '20-08-2026')"
    )
    db.execute(
        "INSERT INTO fetched VALUES ('settlement', 8888, 'buy', 'ok', '2026-12-08T09:00:00+00:00', '20-08-2026')"
    )
    db.execute(
        "INSERT INTO fetched VALUES ('neighborhood', 1, 'rent', 'ok', '2026-12-08T09:00:00+00:00', '20-08-2026')"
    )
    db.executescript(DEALS_SCHEMA)
    newest = date(2026, 9, 17)
    rows = []
    for _, name, _, _, n in TOWNS:
        for k in range(n):
            rows.append(
                (
                    (newest - timedelta(days=k * 2 % 300)).isoformat(),
                    2_000_000.0 + k,
                    2_000_000.0,
                    "דירה בבית קומות",
                    90.0,
                    3.0 + k % 3,
                    2000,
                    1.0,
                    20_000.0 + k,
                    name,
                    "1",
                    "1",
                    "1",
                    "000",
                    "הרצל 1",
                )
            )
    db.executemany("INSERT INTO deals VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    db.commit()
    st.close()


@pytest.fixture()
def app(tmp_path, monkeypatch):
    db_path = tmp_path / "t.sqlite"
    build_db(db_path)
    monkeypatch.setenv("NADLAN_DB", str(db_path))
    monkeypatch.setattr(
        lotteries, "fetch", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("offline"))
    )
    monkeypatch.setattr(
        cbs,
        "fetch",
        lambda *a, **k: pd.DataFrame(
            {
                "region": ["Israel"],
                "date": [pd.Timestamp("2026-06-01")],
                "index": [100.0],
                "month_pct": [0.1],
                "year_pct": [1.0],
            }
        ),
    )
    import streamlit as st

    st.cache_data.clear()
    st.cache_resource.clear()
    at = AppTest.from_file(str(HERE / "app.py"), default_timeout=60)
    at.run()
    return at


VIEWS = [(section, view) for section, (_, views) in ui.SECTIONS.items() for view in views]


def open_view(at, section, view):
    at.session_state["section"] = section
    if len(ui.SECTIONS[section][1]) > 1:
        at.session_state[f"view_{section}"] = view
    at.run()
    assert not at.exception, (section, view, at.exception)
    return at


def test_first_screen_has_title_and_date(app):
    assert not app.exception
    assert [t.value for t in app.title] == ["Israel Property Prices"]
    assert any("Data as of 17 Sep 2026" in m.value for m in app.markdown)
    open_view(app, "more", "about")
    text = " ".join(m.value for m in app.markdown)
    assert "20 Aug 2026" in text and "17 Sep 2026" in text


def test_trust_strip_and_honesty_labels(app):
    text = " ".join(m.value for m in app.markdown)
    for token in ("<strong>Source:</strong>", "<strong>Data as of:</strong>", "<strong>Coverage:</strong>", "<strong>Caveat:</strong>"):
        assert token in text, token
    assert "asking prices are not closing prices" in text
    assert "lang='he'" in text and "dir='rtl'" in text
    assert "https://www.nadlan.gov.il/" in text
    assert "have too few sales and are not guessed" in text
    assert any("Method & limitations" in b.label for b in app.button)


def test_renting_neighbourhoods_does_not_crash(app):
    app.session_state["f_market"] = "rent"
    app.session_state["f_level"] = "neighborhood"
    for section, view in VIEWS:
        open_view(app, section, view)


@pytest.mark.parametrize(
    "market,level", list(itertools.product(("buy", "rent"), ("settlement", "neighborhood")))
)
def test_every_combination_runs_without_an_error(app, market, level):
    app.session_state["f_market"] = market
    app.session_state["f_level"] = level
    sizes = ["all"] if (market, level) == ("rent", "neighborhood") else ["all", "3", "4", "5"]
    metrics = [
        k
        for k in ("price", "change_pct", "vs_country", "yield", "units_pipeline")
        if not (k == "yield" and market == "rent")
        and not (k == "units_pipeline" and level == "neighborhood")
    ]
    if market == "rent" and level == "neighborhood":
        metrics = ["price"]
    for r in sizes:
        app.session_state["f_rooms"] = r
        for section, view in VIEWS:
            if section in ("map", "town", "compare"):
                open_view(app, section, view)
        for m in metrics:
            app.session_state[f"metric_{level}_{market}"] = m
            open_view(app, "map", "map")
            open_view(app, "map", "rankings")


@pytest.mark.parametrize("section,view", VIEWS)
def test_every_view_opens(app, section, view):
    open_view(app, section, view)


def test_choices_survive_a_visit_to_another_section(app):
    app.session_state["f_market"] = "rent"
    open_view(app, "map", "map")
    open_view(app, "more", "about")
    open_view(app, "map", "map")
    assert app.session_state["f_market"] == "rent"


def test_compare_opens_on_places_with_data(app):
    open_view(app, "compare", "compare")
    picked = app.multiselect[0]
    assert picked.value, "the comparison starts empty"
    names = [picked.format_func(i) for i in picked.value]
    assert any("Tel Aviv" in n for n in names) and any("Jerusalem" in n for n in names)
    assert not any("ללא נתונים" in n for n in names)


def test_top_five_skips_tiny_places(app):
    top = next(m.value for m in app.markdown if m.value.startswith("<ol class='top'>"))
    assert "₪5.80M" not in top  # Nofit-like place with 3 deals is not ranked
    assert "<b>₪" in top


def test_no_raw_none_or_na_in_tables(app):
    for section, view in VIEWS:
        for df in open_view(app, section, view).dataframe:
            values = df.value.astype(str).to_numpy().ravel()
            assert "None" not in values and "n/a" not in values and "nan" not in values, view
