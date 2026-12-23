"""Basket price alerts: rules, area and aisle filters, dedupe, the owner's feed and
owner-only access. Fake prices and promotions only; no network. Nothing is sent
anywhere, and a guard test keeps it that way."""

import sys
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import alerts as A  # noqa: E402
import data as D  # noqa: E402

NOW = datetime(2026, 12, 22, 10, 0, tzinfo=UTC)  # 12:00 in Israel
TS = pd.Timestamp(NOW)
MILK = 7290000000011
MILK_NAME = "חלב תנובה 3%"  # categorises as dairy


def _store(sid, chain, banner, city, price, lat=32.0, lon=34.8, area="", days_old=1):
    return {
        "store_id": sid,
        "chain_id": chain,
        "banner": banner,
        "store_name": f"{banner} {city}",
        "city": city,
        "area_id": area,
        "lat": lat,
        "lon": lon,
        "price": float(price),
        "last_changed": TS - pd.Timedelta(days=days_old),
    }


def _pp(barcode, name, rows, typical):
    df = pd.DataFrame(rows)
    return D.ProductPrices(barcode, name, "", df, pd.DataFrame(), float(typical), pd.DataFrame())


def _promo(chain, banner, saving, *, item=True, ends=None, per_unit=None, shelf=10.0):
    return pd.DataFrame(
        [
            {
                "chain_id": chain,
                "banner": banner,
                "deal": "מבצע",
                "kind": "Deal",
                "buy": 1,
                "pay": per_unit or shelf * (1 - saving / 100),
                "per_unit": per_unit or shelf * (1 - saving / 100),
                "shelf": shelf,
                "saving_pct": saving if item else float("nan"),
                "item_deal": item,
                "min_basket": float("nan"),
                "ends": ends if ends is not None else pd.NaT,
            }
        ]
    )


def _basket_milk():
    return A.groups_of([{"id": "p:x", "kind": "product", "label": "Milk", "barcodes": [MILK]}])


# Stores: two confirm an 8.0 price (typical 10.0), one sits at 9.5, the rest are above.
TYPICAL_ROWS = [
    _store("s1", "c1", "Rami", "Tel Aviv", 8.0, lat=32.07, lon=34.78),
    _store("s2", "c1", "Rami", "Tel Aviv", 8.1, lat=32.08, lon=34.79),
    _store("s3", "c2", "Shufersal", "Haifa", 9.5, lat=32.79, lon=34.99),
    _store("s4", "c2", "Shufersal", "Haifa", 10.2, lat=32.80, lon=35.00),
    _store("s5", "c3", "Osher", "Jerusalem", 10.5, lat=31.77, lon=35.21),
    _store("s6", "c3", "Osher", "Jerusalem", 11.0, lat=31.78, lon=35.22),
    _store("s7", "c3", "Osher", "Jerusalem", 10.0, lat=31.79, lon=35.23),
]


def _prices():
    return {MILK: _pp(MILK, MILK_NAME, TYPICAL_ROWS, 10.0)}


def _sales(**kw):
    args = dict(
        groups=_basket_milk(),
        prices=_prices(),
        promos={},
        area=A.Area(),
        aisles=frozenset(),
        threshold=10.0,
        now=TS,
        last=None,
    )
    args.update(kw)
    return A.find_sales(**args)


# --- rules --------------------------------------------------------------------


def test_typical_rule_needs_confirmation_and_15_percent():
    found = _sales()
    typical = sorted(s.store for s in found if s.rule == "typical")
    assert all(s.rule == "typical" for s in found)
    assert typical == ["Rami · Rami Tel Aviv"] * 2  # s1 and s2 confirm each other
    assert all(s.off >= 15 for s in found)


def test_lone_low_price_is_not_confirmed():
    rows = [
        _store("l1", "c1", "Rami", "Ashdod", 7.5),
        _store("l2", "c2", "Osher", "Ashdod", 10.0),
        _store("l3", "c2", "Osher", "Ashdod", 10.2),
        _store("l4", "c3", "Shufersal", "Ashdod", 10.5),
    ]
    found = A.find_sales(
        A.groups_of([{"id": "p:x", "kind": "product", "label": "Milk", "barcodes": [MILK]}]),
        {MILK: _pp(MILK, MILK_NAME, rows, 10.0)},
        {},
        A.Area(),
        frozenset(),
        10.0,
        TS,
    )
    assert found == []


def test_deeper_than_55_percent_is_a_typo_not_a_deal():
    rows = [
        _store("t1", "c1", "Rami", "Ashdod", 3.0),
        _store("t2", "c1", "Rami", "Ashdod", 3.1),
        _store("t3", "c2", "Osher", "Ashdod", 10.0),
        _store("t4", "c2", "Osher", "Ashdod", 10.5),
        _store("t5", "c3", "Shufersal", "Ashdod", 11.0),
    ]
    found = A.find_sales(
        A.groups_of([{"id": "p:x", "kind": "product", "label": "Milk", "barcodes": [MILK]}]),
        {MILK: _pp(MILK, MILK_NAME, rows, 10.0)},
        {},
        A.Area(),
        frozenset(),
        10.0,
        TS,
    )
    assert found == []


def test_stale_price_is_ignored():
    rows = [dict(r, last_changed=TS - pd.Timedelta(days=400)) for r in TYPICAL_ROWS]
    assert _sales(prices={MILK: _pp(MILK, MILK_NAME, rows, 10.0)}) == []


def test_deal_rule_item_deal_threshold_and_ends():
    promos = {MILK: _promo("c1", "Rami", 12.0)}
    found = _sales(promos=promos)
    deal = [s for s in found if s.rule == "deal"]
    assert len(deal) == 1 and deal[0].store == "Rami" and deal[0].off == pytest.approx(12.0)
    assert "Rami" in deal[0].text and "chain deal" in deal[0].text

    assert [s for s in _sales(promos={MILK: _promo("c1", "Rami", 8.0)}) if s.rule == "deal"] == []
    assert [
        s for s in _sales(promos={MILK: _promo("c1", "Rami", 12.0, item=False)}) if s.rule == "deal"
    ] == []
    assert [
        s
        for s in _sales(promos={MILK: _promo("c1", "Rami", 12.0, ends=TS - pd.Timedelta(days=1))})
        if s.rule == "deal"
    ] == []
    assert [s for s in _sales(promos={MILK: _promo("c1", "Rami", 60.0)}) if s.rule == "deal"] == []


def test_deal_applies_only_to_that_chains_stores_in_the_area():
    promos = {MILK: _promo("c2", "Shufersal", 15.0)}
    deal = [s for s in _sales(promos=promos, area=A.Area(towns=("Tel Aviv",))) if s.rule == "deal"]
    assert deal == []  # Shufersal has no store in Tel Aviv
    deal = [s for s in _sales(promos=promos, area=A.Area(towns=("Haifa",))) if s.rule == "deal"]
    assert len(deal) == 1 and deal[0].city == "Haifa"


def test_drop_rule_needs_a_previous_price_and_5_percent():
    last = {str(MILK): {"s3": 10.0, "s4": 10.2}}
    found = _sales(last=last)
    drops = [s for s in found if s.rule == "drop"]
    assert len(drops) == 1 and drops[0].barcode == MILK  # s3 fell 9.5 -> from 10.0 is 5%
    assert drops[0].off == pytest.approx(5.0)

    last = {str(MILK): {"s3": 9.9}}  # 9.5 from 9.9 is under 5%
    assert [s for s in _sales(last=last) if s.rule == "drop"] == []
    assert [s for s in _sales(last=None) if s.rule == "drop"] == []


# --- area and aisle filters ------------------------------------------------------


def test_town_filter():
    found = _sales(area=A.Area(towns=("Jerusalem",)))
    assert found == []  # Jerusalem stores are all above typical
    found = _sales(area=A.Area(towns=("Tel Aviv",)))
    assert len(found) == 2 and {s.city for s in found} == {"Tel Aviv"}


def test_municipal_area_filter():
    rows = [dict(r, area_id="TLV-1") for r in TYPICAL_ROWS[:2]] + TYPICAL_ROWS[2:]
    found = _sales(
        prices={MILK: _pp(MILK, MILK_NAME, rows, 10.0)}, area=A.Area(area_ids=("TLV-1",))
    )
    assert len(found) == 2 and all(s.city == "Tel Aviv" for s in found)


def test_within_km_of_a_town(monkeypatch):
    monkeypatch.setattr(D, "city_coords", lambda: {"תל אביב": (32.07, 34.78)})
    area = A.Area(near_town="תל אביב", near_km=5.0)
    found = _sales(area=area)
    assert len(found) == 2 and {s.city for s in found} == {"Tel Aviv"}
    tight = _sales(area=A.Area(near_town="תל אביב", near_km=0.5))
    assert [s.store for s in tight] == ["Rami · Rami Tel Aviv"]  # only the store at the centre


def test_aisle_filter():
    assert len(_sales(aisles=frozenset({"dairy"}))) == 2
    assert _sales(aisles=frozenset({"drinks"})) == []


def test_live_sales_uses_towns_and_aisles_and_default_threshold():
    promos = {MILK: _promo("c1", "Rami", 12.0)}
    out = A.live_sales(_basket_milk(), _prices(), promos, ["Tel Aviv"], frozenset({"dairy"}), TS)
    assert {s.rule for s in out} == {"deal", "typical"}
    assert (
        A.live_sales(_basket_milk(), _prices(), promos, ["Haifa"], frozenset({"drinks"}), TS) == []
    )


def test_produce_is_not_watched():
    items = [
        {"id": "f:tomato", "kind": "produce", "key": "tomato", "label": "Tomato", "barcodes": []}
    ]
    assert A.groups_of(items) == []


# --- watches, the feed, dedupe, owner access ------------------------------------


@pytest.fixture
def files(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "WATCHES_FILE", str(tmp_path / "watches.json"))
    monkeypatch.setattr(A, "STATE_FILE", str(tmp_path / "state.json"))
    return tmp_path


def _code():
    return "p" + "|" + str(MILK) + "|1|Milk"


def _watch(**kw):
    args = dict(
        name="Weekly", code=_code(), area=A.Area(towns=("Tel Aviv",)), aisles=[], threshold=10
    )
    args.update(kw)
    return A.add_watch(**args)


def _fetch_prices(barcodes):
    return {bc: p for bc, p in _prices().items() if bc in barcodes}


def _promos(prices):
    return {MILK: _promo("c1", "Rami", 12.0)}


DAY = datetime(2026, 12, 22, 10, 0, tzinfo=UTC)


def test_watches_round_trip_and_delete(files):
    w = _watch(threshold=99)
    assert w["threshold"] == 50.0  # clamped
    assert [x["id"] for x in A.load_watches()] == [w["id"]]
    assert A.delete_watch(w["id"]) is True and A.load_watches() == []
    with pytest.raises(ValueError):
        A.add_watch(name="x", code="f|tomato|1|x", area=A.Area(), aisles=[], threshold=10)


def test_check_adds_each_sale_to_the_feed_once(files):
    _watch()
    first = A.check_watches(DAY, price_fetch=_fetch_prices, promo_fetch=_promos)
    assert first["new"] == 3  # two typical + one deal
    assert len(A.load_feed()) == 3
    again = A.check_watches(DAY.replace(hour=11), price_fetch=_fetch_prices, promo_fetch=_promos)
    assert again["new"] == 0 and len(A.load_feed()) == 3  # never listed twice


def test_feed_is_newest_first_and_new_ones_are_marked(files):
    _watch()
    A.check_watches(DAY, price_fetch=_fetch_prices, promo_fetch=_promos)
    assert A.unseen_count() == 3
    # a later sale at a new price is a new entry, and it sorts above the older ones
    later = {
        MILK: _pp(MILK, MILK_NAME, [dict(r, price=r["price"] - 0.5) for r in TYPICAL_ROWS], 10.0)
    }
    A.check_watches(
        DAY.replace(hour=15),
        price_fetch=lambda bcs: {bc: p for bc, p in later.items() if bc in bcs},
        promo_fetch=lambda prices: {},
    )
    feed = A.load_feed()
    assert feed[0]["at"] > feed[-1]["at"]
    assert all(not e["seen"] for e in feed if e["at"] == feed[0]["at"])


def test_mark_all_seen_clears_the_markers(files):
    _watch()
    A.check_watches(DAY, price_fetch=_fetch_prices, promo_fetch=_promos)
    assert A.mark_all_seen() == 3
    assert A.unseen_count() == 0 and all(e["seen"] for e in A.load_feed())
    assert A.mark_all_seen() == 0


def test_drop_rule_uses_the_previous_check(files):
    _watch(area=A.Area())  # the store that drops is in Haifa
    # first check: store s3 at 10.0, so nothing is below typical there
    flat = [dict(r, price=10.0) if r["store_id"] == "s3" else r for r in TYPICAL_ROWS]
    A.check_watches(
        DAY,
        price_fetch=lambda bcs: {MILK: _pp(MILK, MILK_NAME, flat, 10.0)},
        promo_fetch=lambda p: {},
    )
    assert [e for e in A.load_feed() if "Haifa" in e["line"]] == []
    # next check: s3 falls to 9.5, a 5% drop since the last check
    out = A.check_watches(
        DAY.replace(hour=12),
        price_fetch=lambda bcs: {MILK: _pp(MILK, MILK_NAME, TYPICAL_ROWS, 10.0)},
        promo_fetch=lambda p: {},
    )
    assert out["new"] == 1  # the drop; the typical-rule sales were listed on the first check
    assert A.load_feed()[0]["line"].count("since the last check") == 1


def test_owner_key(monkeypatch):
    monkeypatch.setattr(A, "secrets", lambda: {"alerts_owner_key": "s3cret-key"})
    assert A.owner_key_ok("s3cret-key")
    assert not A.owner_key_ok("wrong")
    assert not A.owner_key_ok(None) and not A.owner_key_ok("")
    monkeypatch.setattr(A, "secrets", lambda: {})
    assert not A.owner_key_ok("anything")  # no key configured: nobody is the owner


def test_no_sending_code_is_left():
    """The alerts are shown on the site only. Guard against a sender creeping back."""
    assert not (ROOT / "notifier.py").exists()
    banned = ("smtplib", "urllib.request", "ntfy", "send_message", "alerts_backends", "quiet")
    for rel in ("alerts.py", "jobs.py", "views/basket.py"):
        text = (ROOT / rel).read_text(encoding="utf-8").lower()
        for word in banned:
            assert word not in text, f"{rel} mentions {word!r}"


# --- chain deals on several items, and the aisle best sellers -------------------------

CHEESE = 7290000000028
CHEESE_NAME = "גבינה לבנה 5%"  # categorises as dairy


def test_one_chain_deal_on_several_items_is_one_line():
    groups = A.groups_of(
        [
            {"id": "p:a", "kind": "product", "label": "Milk", "barcodes": [MILK]},
            {"id": "p:b", "kind": "product", "label": "Cheese", "barcodes": [CHEESE]},
        ]
    )
    prices = {
        MILK: _pp(MILK, MILK_NAME, TYPICAL_ROWS, 10.0),
        CHEESE: _pp(CHEESE, CHEESE_NAME, TYPICAL_ROWS, 10.0),
    }
    promos = {MILK: _promo("c1", "Rami", 12.0), CHEESE: _promo("c1", "Rami", 12.0)}
    found = A.find_sales(groups, prices, promos, A.Area(), frozenset(), 10.0, TS)
    deals = [s for s in found if s.rule == "deal"]
    assert len(deals) == 1
    assert "Milk" in deals[0].item and "Cheese" in deals[0].item
    assert "2 items" in deals[0].text and "Rami" in deals[0].text
    # the two items' typical-rule sales are still separate lines
    assert sum(1 for s in found if s.rule == "typical") == 4


def test_different_chains_stay_separate_lines():
    groups = A.groups_of(
        [
            {"id": "p:a", "kind": "product", "label": "Milk", "barcodes": [MILK]},
            {"id": "p:b", "kind": "product", "label": "Cheese", "barcodes": [CHEESE]},
        ]
    )
    prices = {
        MILK: _pp(MILK, MILK_NAME, TYPICAL_ROWS, 10.0),
        CHEESE: _pp(CHEESE, CHEESE_NAME, [dict(r) for r in TYPICAL_ROWS], 10.0),
    }
    promos = {MILK: _promo("c1", "Rami", 12.0), CHEESE: _promo("c2", "Osher", 12.0)}
    deals = [
        s
        for s in A.find_sales(groups, prices, promos, A.Area(), frozenset(), 10.0, TS)
        if s.rule == "deal"
    ]
    assert sorted(s.store for s in deals) == ["Osher", "Rami"]


def test_merged_deal_reaches_the_feed_once(files):
    watch_code = f"p|{MILK}|1|Milk~p|{CHEESE}|1|Cheese"
    A.add_watch(
        name="Two", code=watch_code, area=A.Area(towns=("Tel Aviv",)), aisles=[], threshold=10
    )
    both = {
        MILK: _pp(MILK, MILK_NAME, TYPICAL_ROWS, 10.0),
        CHEESE: _pp(CHEESE, CHEESE_NAME, TYPICAL_ROWS, 10.0),
    }

    def promo(prices):
        return {MILK: _promo("c1", "Rami", 12.0), CHEESE: _promo("c1", "Rami", 12.0)}

    A.check_watches(DAY, price_fetch=lambda bcs: both, promo_fetch=promo)
    deal_lines = [e["line"] for e in A.load_feed() if "chain deal" in e["line"]]
    assert len(deal_lines) == 1 and "Milk" in deal_lines[0] and "Cheese" in deal_lines[0]
    again = A.check_watches(DAY.replace(hour=11), price_fetch=lambda bcs: both, promo_fetch=promo)
    assert again["new"] == 0


def test_aisle_best_sellers_are_top_40_per_aisle(monkeypatch):
    rows = []
    for i in range(45):  # dairy: 45 products, store counts 1..45
        rows.append({"barcode": 1000 + i, "category": "dairy", "stores": i + 1})
    rows += [{"barcode": 2000 + i, "category": "drinks", "stores": i + 1} for i in range(3)]
    monkeypatch.setattr(A.C, "products", lambda: pd.DataFrame(rows))
    dairy = A.best_seller_barcodes(["dairy"])
    assert len(dairy) == A.SALES_PRODUCTS_MAX == 40
    assert dairy[0] == 1044  # most stores first
    both = A.best_seller_barcodes(["dairy", "drinks"])
    assert len(both) == 43  # 40 dairy + the 3 drinks
    assert set(both) >= {2000, 2001, 2002}
    assert A.best_seller_barcodes([]) == []
    assert A.best_seller_barcodes(["frozen"]) == []


# --- aisle snapshots (the empty-basket sales view reads these) --------------------------


@pytest.fixture
def aisle_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "AISLE_DIR", str(tmp_path / "aisles"))
    return tmp_path


def _dairy_catalogue(monkeypatch):
    monkeypatch.setattr(
        A.C,
        "products",
        lambda: pd.DataFrame([{"barcode": MILK, "category": "dairy", "stores": 9, "name": "x"}]),
    )


def test_build_aisle_checks_fewer_chains_and_round_trips(aisle_dir, monkeypatch):
    _dairy_catalogue(monkeypatch)
    monkeypatch.setattr(A.D, "many_product_prices", lambda bcs, workers=6: _prices())
    seen = {}

    def fake_promos(prices, workers=6, max_chains=16):
        seen["max_chains"] = max_chains
        return {MILK: _promo("c1", "Rami", 12.0)}

    monkeypatch.setattr(A, "promos_for", fake_promos)
    assert A.build_aisle("dairy", now=NOW) == 1
    assert seen["max_chains"] == A.AISLE_CHAINS == 8 and seen["max_chains"] < 16
    snap = A.load_aisle("dairy")
    assert snap["aisle"] == "dairy" and snap["at"].startswith("2026-12-22T10:00")
    assert snap["items"][MILK]["name"] == MILK_NAME
    assert A.load_aisle("frozen") is None  # not prepared yet
    assert A.load_aisle("../secrets") is None  # only known aisle keys are read or written
    with pytest.raises(ValueError):
        A.build_aisle("../secrets")


def test_build_aisle_writes_nothing_without_a_catalogue(aisle_dir, monkeypatch):
    monkeypatch.setattr(A.C, "products", lambda: pd.DataFrame())
    assert A.build_aisle("dairy") == 0
    assert A.load_aisle("dairy") is None


def test_aisle_sales_reads_snapshots_only_and_filters_towns_and_aisles(monkeypatch):
    def no_network(*a, **k):
        raise AssertionError("snapshot reads must not touch the chains")

    monkeypatch.setattr(A.D, "many_product_prices", no_network)
    monkeypatch.setattr(A, "promos_for", no_network)
    monkeypatch.setattr(A.C, "products", no_network)
    snap = {
        "aisle": "dairy",
        "items": {
            MILK: {
                "name": MILK_NAME,
                "typical": 10.0,
                "stores": pd.DataFrame(TYPICAL_ROWS),
                "promos": _promo("c1", "Rami", 12.0),
            }
        },
    }
    snaps = {"dairy": snap}
    tel_aviv = A.aisle_sales(snaps, ["Tel Aviv"], {"dairy"}, TS)
    assert {s.rule for s in tel_aviv} == {"deal", "typical"} and {s.city for s in tel_aviv} == {
        "Tel Aviv"
    }
    assert A.aisle_sales(snaps, ["Haifa"], {"dairy"}, TS) == []  # the deal is only at Rami's stores
    assert (
        A.aisle_sales(snaps, [], {"drinks"}, TS) == []
    )  # the aisle filter uses the snapshot's aisle
    assert A.aisle_sales(snaps, [], {"dairy"}, TS)  # anywhere in Israel


def test_request_aisle_starts_one_build_at_a_time(aisle_dir, monkeypatch):
    import threading

    gate = threading.Event()
    calls = []

    def slow_build(aisle, now=None):
        calls.append(aisle)
        gate.wait(5)
        return 1

    monkeypatch.setattr(A, "build_aisle", slow_build)
    assert A.request_aisle("dairy") is True
    assert A.request_aisle("dairy") is False  # already being prepared
    gate.set()
    for _ in range(100):
        with A._building_lock:
            if "dairy" not in A._building:
                break
        threading.Event().wait(0.02)
    assert calls == ["dairy"] and "dairy" not in A._building


def test_build_aisle_keeps_the_old_snapshot_when_prices_fail(aisle_dir, monkeypatch):
    _dairy_catalogue(monkeypatch)
    monkeypatch.setattr(A.D, "many_product_prices", lambda bcs, workers=6: _prices())
    monkeypatch.setattr(
        A, "promos_for", lambda prices, workers=6, max_chains=16: {MILK: _promo("c1", "Rami", 12.0)}
    )
    assert A.build_aisle("dairy", now=NOW) == 1
    good = A.load_aisle("dairy")
    kept = {bc: it["name"] for bc, it in good["items"].items()}
    # a run where the price lookups fail must not replace the good snapshot
    monkeypatch.setattr(A.D, "many_product_prices", lambda bcs, workers=6: {})
    assert A.build_aisle("dairy", now=NOW) == 0
    again = A.load_aisle("dairy")
    assert (
        again["at"] == good["at"] and {bc: it["name"] for bc, it in again["items"].items()} == kept
    )
