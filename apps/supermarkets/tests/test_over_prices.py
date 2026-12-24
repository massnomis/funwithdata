"""The over.org.il price history page, with the API faked."""

import contextlib
import sys
from datetime import UTC
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import over_prices as O  # noqa: E402

STATES = [
    {
        "chain": "a:a",
        "chain_name": "Alef",
        "store_id": "1",
        "item_price": "14.70",
        "last_seen_date": "",
    },
    {
        "chain": "a:a",
        "chain_name": "Alef",
        "store_id": "2",
        "item_price": "12.90",
        "last_seen_date": "",
    },
    {
        "chain": "a:a",
        "chain_name": "Alef",
        "store_id": "3",
        "item_price": "99.00",
        "last_seen_date": "2026-10-01",
    },
    {
        "chain": "b:b",
        "chain_name": "Bet",
        "store_id": "9",
        "item_price": "11.00",
        "last_seen_date": "",
    },
]
TIMELINE = [
    {"chain": "a:a", "date": "2026-09-23", "states": 3, "min_price": 13.5, "max_price": 14.7},
    {"chain": "a:a", "date": "2026-11-02", "states": 1, "min_price": 12.9, "max_price": 14.7},
    {"chain": "b:b", "date": "2026-09-24", "states": 1, "min_price": 11.0, "max_price": 11.0},
]


def test_current_by_chain_ignores_ended_prices_and_sorts_cheapest_first():
    out = O.current_by_chain(STATES)
    assert out["chain_name"].tolist() == ["Bet", "Alef"]
    alef = out.set_index("chain_name").loc["Alef"]
    assert (alef["stores"], alef["min"], alef["max"]) == (2, 12.9, 14.7)


def test_timeline_steps_hold_each_price_until_the_next_change():
    steps = O.timeline_steps(TIMELINE, "2026-12-10")
    low = steps[(steps["chain"] == "a:a") & (steps["band"] == "min_price")]
    assert low["date"].dt.strftime("%m-%d").tolist() == ["09-23", "11-02", "11-02", "12-10"]
    assert low["price"].tolist() == [13.5, 13.5, 12.9, 12.9]
    assert O.timeline_steps([], "2026-12-10").empty


def test_record_start_is_the_first_day_in_the_timeline():
    early = TIMELINE + [
        {"chain": "b:b", "date": "2026-08-16", "states": 1, "min_price": 11.5, "max_price": 11.5}
    ]
    start = O.record_start(O.timeline_steps(early, "2026-12-10"))
    assert start == pd.Timestamp("2026-08-16")
    assert O.record_start(O.timeline_steps([], "2026-12-10")) is None


def fake_fetch(path, params, slow=False):
    if path.endswith("compare"):
        return {
            "items": [
                {
                    "chains": [
                        {
                            "chain_name": "Alef",
                            "stores": 2,
                            "min_price": 12.9,
                            "median_price": 13.0,
                            "as_of": "2026-12-10",
                        }
                    ],
                    "cheapest_stores": [
                        {
                            "chain_name": "Alef",
                            "store_name": "מרכז",
                            "address": "הרצל 1",
                            "price": 12.9,
                            "since": "2026-11-02",
                        }
                    ],
                    "store_count": 2,
                }
            ]
        }
    if path.endswith("products"):
        return {
            "items": [
                {"item_code": "7290116936291", "names": ["חלב 3%"], "chains": [{"chain": "a:a"}]}
            ]
        }
    if path.endswith("history"):
        return {"states": STATES, "timeline": TIMELINE, "truncated": False}
    return {
        "promotions": [
            {
                "chain_name": "Alef",
                "description": "2 ב-20",
                "discounted_price": "20",
                "min_qty": "2",
                "end_date": "2026-12-31",
                "stores": 5,
            }
        ]
    }


def test_page_renders_with_a_product(monkeypatch):
    # This test is about the over.org.il shelf API, which fake_fetch above covers.
    # The Staples tab would otherwise ask the live chains feed for its default item
    # and the test would hang on a timeout whenever that feed is slow or down, so
    # the staple lookups answer "not available" and the tab shows its placeholder.
    import data as D

    monkeypatch.setattr(D, "staples_prices", lambda block=True: {})
    monkeypatch.setattr(D, "product_prices", lambda barcode: None)
    script = (
        f"import sys; sys.path.insert(0, {str(ROOT)!r}); sys.path.insert(0, {str(Path(__file__).parent)!r})\n"
        "import over_prices, test_over_prices as T\n"
        "over_prices.fetch = T.fake_fetch\n"
        "from views import price_history\nprice_history.render()"
    )
    at = AppTest.from_string(script, default_timeout=60).run()
    at.text_input(key="ph_q").input("חלב").run()
    assert not at.exception
    assert [s.value for s in at.subheader] == [
        "Today, by chain",
        "Price changes over time",
        "Cheapest in a town",
        "Promotions now",
    ]
    assert isinstance(at.dataframe[0].value, pd.DataFrame)
    # The intro gives no fixed start date that a product's chart could contradict...
    assert "September" not in at.caption[0].value
    # ...and the chart's caption gives this product's own first day (TIMELINE's earliest).
    assert any("record starts on 23 September 2026" in c.value for c in at.caption)
    at.text_input(key="ph_city").input("חיפה").run()
    assert not at.exception
    assert any("Cheapest stores" in m.value for m in at.markdown)


def test_slow_call_waits_longer_and_gives_up_after_one_timeout(monkeypatch):
    """The history takes 30 to 50 s on over.org.il: it gets 90 s, and a timeout is not
    asked again, so a visitor is not kept waiting three times over."""
    import requests

    calls = []

    def timing_out(url, params=None, timeout=None, headers=None):
        calls.append(timeout)
        raise requests.ReadTimeout("slow")

    monkeypatch.setattr(O.requests, "get", timing_out)
    monkeypatch.setattr(O.time, "sleep", lambda s: None)
    try:
        O._get("/api/prices/history", {"item_code": "1"}, slow=True)
    except O.OverError:
        pass
    else:
        raise AssertionError("expected OverError")
    assert calls == [(10, 90)]

    calls.clear()
    with contextlib.suppress(O.OverError):
        O._get("/api/prices/products", {"q": "x"})
    assert calls == [(10, 30)] * 3


def test_retry_after_accepts_seconds_and_http_dates():
    """Retry-After may be seconds or an HTTP date; a date used to crash the fetch."""
    from datetime import datetime, timedelta
    from email.utils import format_datetime

    assert O.retry_after_seconds("3") == 3.0
    later = format_datetime(datetime.now(UTC) + timedelta(seconds=4), usegmt=True)
    assert 0.0 <= O.retry_after_seconds(later) <= 4.0
    past = format_datetime(datetime.now(UTC) - timedelta(hours=1), usegmt=True)
    assert O.retry_after_seconds(past) == 0.0


def test_retry_after_falls_back_and_is_capped():
    assert O.retry_after_seconds(None) == 5.0
    assert O.retry_after_seconds("") == 5.0
    assert O.retry_after_seconds("soon, maybe") == 5.0
    assert O.retry_after_seconds("nan") == 5.0
    assert O.retry_after_seconds("inf") == 10.0
    assert O.retry_after_seconds("600") == 10.0
    assert O.retry_after_seconds("-4") == 0.0
