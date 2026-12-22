"""Basket price alerts: rules, area and aisle filters, dedupe, quiet hours, and no
sending when delivery is off. Fake prices and promotions only; no network."""

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from zoneinfo import ZoneInfo

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import alerts as A  # noqa: E402
import data as D  # noqa: E402
import notifier  # noqa: E402

NOW = datetime(2026, 12, 22, 10, 0, tzinfo=timezone.utc)  # 12:00 in Israel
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
    assert "Rami" in deal[0].text and "promotion" in deal[0].text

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
    found = _sales(prices={MILK: _pp(MILK, MILK_NAME, rows, 10.0)}, area=A.Area(area_ids=("TLV-1",)))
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
    assert A.live_sales(_basket_milk(), _prices(), promos, ["Haifa"], frozenset({"drinks"}), TS) == []


def test_produce_is_not_watched():
    items = [{"id": "f:tomato", "kind": "produce", "key": "tomato", "label": "Tomato", "barcodes": []}]
    assert A.groups_of(items) == []


# --- watches, dedupe, quiet hours, delivery ----------------------------------------


@pytest.fixture
def files(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "WATCHES_FILE", str(tmp_path / "watches.json"))
    monkeypatch.setattr(A, "STATE_FILE", str(tmp_path / "state.json"))
    return tmp_path


def _code():
    return "p" + "|" + str(MILK) + "|1|Milk"


def _watch(files, **kw):
    args = dict(name="Weekly", code=_code(), area=A.Area(towns=("Tel Aviv",)), aisles=[], threshold=10)
    args.update(kw)
    return A.add_watch(**args)


def _fetch_prices(barcodes):
    return {bc: p for bc, p in _prices().items() if bc in barcodes}


def _promos(prices):
    return {MILK: _promo("c1", "Rami", 12.0)}


def test_watches_round_trip_and_delete(files):
    w = _watch(files, threshold=99)
    assert w["threshold"] == 50.0  # clamped
    assert [x["id"] for x in A.load_watches()] == [w["id"]]
    assert A.delete_watch(w["id"]) is True and A.load_watches() == []
    with pytest.raises(ValueError):
        A.add_watch(name="x", code="f|tomato|1|x", area=A.Area(), aisles=[], threshold=10)


def test_check_sends_once_and_never_repeats(files):
    _watch(files)
    sent = []

    def send(cfg, title, body):
        sent.append(body)
        return notifier.Result("sent", "ntfy")

    day = datetime(2026, 12, 22, 10, 0, tzinfo=timezone.utc)
    first = A.check_watches(day, price_fetch=_fetch_prices, promo_fetch=_promos, send=send, cfg={})
    assert first["new"] == 3 and len(sent) == 1  # two typical + one deal
    second = A.check_watches(
        day + timedelta(hours=1), price_fetch=_fetch_prices, promo_fetch=_promos, send=send, cfg={}
    )
    assert second["new"] == 0 and len(sent) == 1


def test_quiet_hours_hold_alerts_until_morning(files):
    _watch(files)
    sent = []

    def send(cfg, title, body):
        sent.append(body)
        return notifier.Result("sent", "ntfy")

    night = datetime(2026, 12, 22, 21, 30, tzinfo=timezone.utc)  # 23:30 Israel
    out = A.check_watches(night, price_fetch=_fetch_prices, promo_fetch=_promos, send=send, cfg={})
    assert out["status"] == "quiet hours" and sent == []
    assert len(A.load_state()["pending"]) == 3

    morning = datetime(2026, 12, 22, 6, 30, tzinfo=timezone.utc)  # 08:30 Israel
    out = A.check_watches(morning, price_fetch=_fetch_prices, promo_fetch=_promos, send=send, cfg={})
    assert out["status"] == "sent" and len(sent) == 1
    assert A.load_state()["pending"] == []


def test_quiet_window_edges():
    il = lambda h: datetime(2026, 12, 22, h, 0, tzinfo=ZoneInfo("Asia/Jerusalem"))
    assert A.quiet_now(il(22)) and A.quiet_now(il(6)) and A.quiet_now(il(0))
    assert not A.quiet_now(il(7)) and not A.quiet_now(il(21))


def test_nothing_is_sent_when_delivery_is_off(files, monkeypatch):
    _watch(files)
    called = []
    monkeypatch.setitem(notifier._SENDERS, "ntfy", lambda *a: called.append(a))
    monkeypatch.setitem(notifier._SENDERS, "email", lambda *a: called.append(a))
    day = datetime(2026, 12, 22, 10, 0, tzinfo=timezone.utc)
    out = A.check_watches(day, price_fetch=_fetch_prices, promo_fetch=_promos, cfg={})
    assert out["status"] == "off" and called == []
    log = A.load_state()["log"][-1]
    assert log["status"] == "off" and log["count"] == 3
    assert A.load_state()["pending"] == []  # logged, and never queued again


def test_notifier_defaults_and_failures():
    assert notifier.send({}, "t", "b").status == "off"
    assert notifier.send({"alerts_backends": []}, "t", "b").status == "off"
    # ntfy listed but no topic: a clear failure, not a crash
    bad = notifier.send({"alerts_backends": ["ntfy"]}, "t", "b")
    assert bad.status == "failed"


def test_failed_delivery_keeps_alerts_for_retry(files):
    _watch(files)

    def send(cfg, title, body):
        return notifier.Result("failed", "timeout")

    day = datetime(2026, 12, 22, 10, 0, tzinfo=timezone.utc)
    A.check_watches(day, price_fetch=_fetch_prices, promo_fetch=_promos, send=send, cfg={})
    assert len(A.load_state()["pending"]) == 3


def test_owner_key(monkeypatch):
    monkeypatch.setattr(A, "secrets", lambda: {"alerts_owner_key": "s3cret-key"})
    assert A.owner_key_ok("s3cret-key")
    assert not A.owner_key_ok("wrong")
    assert not A.owner_key_ok(None) and not A.owner_key_ok("")
    monkeypatch.setattr(A, "secrets", lambda: {})
    assert not A.owner_key_ok("anything")  # no key configured: nobody is the owner
