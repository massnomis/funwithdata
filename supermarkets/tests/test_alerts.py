"""Basket price alerts: rules, area and aisle filters, dedupe, owner-only access.

Prices and deals are fake: stores are plain DataFrames, promotions are hand-written rows.
"""

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import alerts  # noqa: E402
import nav  # noqa: E402
from config import norm_city  # noqa: E402

NOW = pd.Timestamp("2026-12-22T12:00:00Z")
RECENT = NOW - pd.Timedelta(days=2)

TLV, HFA, JLM = "תל אביב", "חיפה", "ירושלים"


def store(sid, chain, city, price, area, lat=0.0, lon=0.0, last=RECENT):
    return {
        "store_id": sid,
        "chain_id": chain,
        "banner": f"chain-{chain}",
        "store_name": f"{chain} {city}",
        "city": city,
        "city_key": norm_city(city),
        "area_id": area,
        "lat": lat,
        "lon": lon,
        "price": price,
        "last_changed": last,
    }


def snap(barcode=1, rows=None, typical=10.0, promos=None, cat="dairy", name="Milk"):
    rows = rows if rows is not None else [
        store("s1", "A", TLV, 8.0, "t1", 32.08, 34.78),  # 20% under typical
        store("s2", "B", HFA, 8.2, "h1", 32.79, 34.98),  # 18% under typical
        store("s3", "A", JLM, 12.0, "j1", 31.77, 35.21),  # lone price: not confirmed
    ]
    df = pd.DataFrame(rows)
    df["barcode"] = barcode
    promo = pd.DataFrame(promos or [])
    if promo.empty:
        promo = pd.DataFrame(columns=["chain_id", "banner", "deal", "saving_pct", "item_deal", "ends"])
    promo["ends"] = pd.to_datetime(promo["ends"], utc=True)
    return alerts.Snapshot(barcode, name, cat, typical, df, promo)


def deal(chain="A", pct=12.0, item=True, ends=None, deal_text="2nd at half"):
    return {
        "chain_id": chain,
        "banner": f"chain-{chain}",
        "deal": deal_text,
        "saving_pct": pct,
        "item_deal": item,
        "ends": pd.NaT if ends is None else ends,
    }


def watch(area=None, aisles=(), min_pct=0.0, code=None):
    code = code or nav.encode([{"kind": "product", "barcodes": [1], "qty": 1, "label": "Milk", "id": "p:1"}])
    return alerts.Watch("w1", "Milk", code, area or alerts.Area(towns=(TLV, HFA, JLM)), tuple(aisles), min_pct)


def kinds(found):
    return sorted(a["kind"] for a in found)


# --- rules -------------------------------------------------------------------


def test_under_typical_needs_store_price_backed_by_another_store():
    found = alerts.find_alerts([snap()], watch(), None, NOW)
    got = {(a["store_id"], a["kind"]) for a in found}
    assert ("s1", "under_typical") in got and ("s2", "under_typical") in got
    assert ("s3", "under_typical") not in got  # 12.00 is not backed by anyone


def test_under_typical_respects_the_15_percent_floor():
    rows = [store("s1", "A", TLV, 9.0, "t1"), store("s2", "B", HFA, 9.1, "h1")]
    found = alerts.find_alerts([snap(rows=rows, typical=10.0)], watch(), None, NOW)
    assert found == []  # 10% under typical: below the 15% floor


def test_chain_item_deal_alerts_at_the_cheapest_store_of_that_chain_in_area():
    s = snap(promos=[deal("A", 12.0)])
    found = alerts.find_alerts([s], watch(area=alerts.Area(towns=(TLV,))), None, NOW)
    deals = [a for a in found if a["kind"] == "deal"]
    assert len(deals) == 1
    assert deals[0]["store_id"] == "s1" and deals[0]["pct"] == 12.0
    assert "saves 12%" in deals[0]["detail"]


def test_deal_below_10_percent_or_not_an_item_deal_or_ended_is_ignored():
    past = NOW - pd.Timedelta(days=1)
    s = snap(promos=[deal("A", 9.0), deal("A", 30.0, item=False), deal("A", 30.0, ends=past)])
    found = alerts.find_alerts([s], watch(area=alerts.Area(towns=(TLV,))), None, NOW)
    assert not [a for a in found if a["kind"] == "deal"]


def test_typo_deep_deal_is_not_alerted():
    s = snap(promos=[deal("A", 80.0)])
    found = alerts.find_alerts([s], watch(area=alerts.Area(towns=(TLV,))), None, NOW)
    assert not [a for a in found if a["kind"] == "deal"]


def test_stale_price_is_not_alerted():
    rows = [
        store("s1", "A", TLV, 8.0, "t1", last=NOW - pd.Timedelta(days=400)),
        store("s2", "B", HFA, 8.2, "h1"),
    ]
    found = alerts.find_alerts([snap(rows=rows)], watch(), None, NOW)
    assert not [a for a in found if a["store_id"] == "s1"]


def test_drop_rule_needs_a_previous_price_and_five_percent():
    prev = {alerts.price_key(1, "s1"): 8.6, alerts.price_key(1, "s2"): 8.2}
    found = alerts.find_alerts([snap()], watch(), prev, NOW)
    drops = [a for a in found if a["kind"] == "drop"]
    assert [a["store_id"] for a in drops] == ["s1"]  # 8.6 -> 8.0 is 7%; 8.2 unchanged
    assert drops[0]["pct"] == pytest.approx(7.0, abs=0.05)
    # No earlier check at all: no drop alerts.
    assert not [a for a in alerts.find_alerts([snap()], watch(), None, NOW) if a["kind"] == "drop"]


def test_minimum_percent_on_a_watch_raises_every_floor():
    found = alerts.find_alerts([snap(promos=[deal("A", 12.0)])], watch(min_pct=25.0), None, NOW)
    assert kinds(found) == []  # 12% deal and 18-20% under-typical all fall short of 25%


# --- area and aisle filters ---------------------------------------------------


def test_town_filter_keeps_only_stores_in_those_towns():
    found = alerts.find_alerts([snap()], watch(area=alerts.Area(towns=(HFA,))), None, NOW)
    assert {a["store_id"] for a in found} == {"s2"}


def test_municipal_area_filter():
    found = alerts.find_alerts([snap()], watch(area=alerts.Area(area_ids=("t1",))), None, NOW)
    assert {a["store_id"] for a in found} == {"s1"}


def test_radius_filter_uses_store_coordinates_and_town_coordinates():
    coords = {norm_city(TLV): (32.07, 34.77)}
    area = alerts.Area(near_town=TLV, near_km=5.0)
    found = alerts.find_alerts([snap()], watch(area=area), None, NOW, coords=coords)
    assert {a["store_id"] for a in found} == {"s1"}  # Haifa is ~70 km away
    wide = alerts.Area(near_town=TLV, near_km=200.0)
    found = alerts.find_alerts([snap()], watch(area=wide), None, NOW, coords=coords)
    assert {a["store_id"] for a in found} == {"s1", "s2"}


def test_aisle_filter_skips_other_aisles():
    s = snap(cat="dairy")
    assert alerts.find_alerts([s], watch(aisles=("bakery",)), None, NOW) == []
    assert alerts.find_alerts([s], watch(aisles=("dairy",)), None, NOW) != []


def test_panel_sales_respect_towns_and_aisles():
    s = snap(promos=[deal("A", 12.0)], cat="dairy")
    df = alerts.sales([s], alerts.Area(towns=(HFA,)), aisles=("dairy",), now=NOW)
    assert set(df["store_id"]) == {"s2"}
    assert alerts.sales([s], alerts.Area(towns=(HFA,)), aisles=("meat",), now=NOW).empty


def test_watch_needs_an_area_and_a_product(tmp_path, monkeypatch):
    monkeypatch.setattr(alerts, "ALERTS_DIR", str(tmp_path))
    with pytest.raises(ValueError):
        alerts.add_watch("x", watch().code, alerts.Area())
    with pytest.raises(ValueError):
        alerts.add_watch("x", nav.encode([]), alerts.Area(towns=(TLV,)))


# --- hourly job: dedupe and last prices ----------------------------------------


def test_refresh_lists_each_alert_once_and_records_drops(tmp_path, monkeypatch):
    monkeypatch.setattr(alerts, "ALERTS_DIR", str(tmp_path))
    alerts.add_watch("Milk", watch().code, alerts.Area(towns=(TLV, HFA)))
    current = {"snaps": [snap()]}
    monkeypatch.setattr(alerts, "gather", lambda codes: current["snaps"])
    monkeypatch.setattr(alerts.D, "city_coords", lambda: {})

    alerts.refresh(now=1_000_000.0)  # first check: records prices, no drop alerts
    first = alerts.feed()
    assert first and not [a for a in first if a["kind"] == "drop"]
    assert all(a["seen"] is False for a in first)

    alerts.refresh(now=1_000_000.0 + 3600)  # same prices, an hour later: nothing new
    assert len(alerts.feed()) == len(first)

    current["snaps"] = [snap(rows=[
        store("s1", "A", TLV, 7.5, "t1", 32.08, 34.78),
        store("s2", "B", HFA, 8.2, "h1", 32.79, 34.98),
    ])]
    alerts.refresh(now=1_000_000.0 + 7200)  # s1 fell 8.0 -> 7.5 (6.25%)
    feed_after = alerts.feed()
    drops = [a for a in feed_after if a["kind"] == "drop"]
    assert [a["store_id"] for a in drops] == ["s1"]
    assert len(feed_after) == len(first) + len(
        [a for a in feed_after if a["id"] not in {f["id"] for f in first}]
    )


def test_mark_all_seen(tmp_path, monkeypatch):
    monkeypatch.setattr(alerts, "ALERTS_DIR", str(tmp_path))
    alerts.add_watch("Milk", watch().code, alerts.Area(towns=(TLV,)))
    monkeypatch.setattr(alerts, "gather", lambda codes: [snap()])
    monkeypatch.setattr(alerts.D, "city_coords", lambda: {})
    alerts.refresh(now=5.0)
    assert alerts.feed()
    alerts.mark_all_seen()
    assert all(a["seen"] for a in alerts.feed())


# --- owner-only access --------------------------------------------------------


def test_owner_key_must_be_configured_and_match_exactly():
    assert alerts.owner_ok("s3cret", "s3cret")
    assert not alerts.owner_ok("wrong", "s3cret")
    assert not alerts.owner_ok("", "s3cret")
    assert not alerts.owner_ok(None, "s3cret")
    assert not alerts.owner_ok("", "")  # no key configured: nobody is the owner
    assert not alerts.owner_ok("anything", "")
