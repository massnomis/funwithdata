"""Importing a saved basket CSV: malformed quantities and empty files get a bilingual recovery."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from views import basket  # noqa: E402


def _csv(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows).fillna("")


def test_bad_quantity_names_the_row_and_value_in_english_and_hebrew():
    df = _csv(
        [
            {"label": "Milk", "qty": "1", "barcodes": "7290000066318", "produce": ""},
            {"label": "Bread", "qty": "two", "barcodes": "7290000041445", "produce": ""},
        ]
    )
    with pytest.raises(basket._ImportProblem) as caught:
        basket._import_rows(df)

    problem = caught.value
    assert "Row 3 (<bdi>Bread</bdi>)" in problem.en
    assert 'quantity "<bdi>two</bdi>"' in problem.en
    assert "positive number" in problem.en
    assert "dot for decimals" in problem.en
    assert "upload the file again" in problem.en
    assert "בשורה 3 (<bdi>Bread</bdi>)" in problem.he
    assert "<bdi>two</bdi>" in problem.he
    assert "אינה מספר חיובי" in problem.he
    assert "נקודה עשרונית" in problem.he
    assert "העלו את הקובץ שוב" in problem.he


@pytest.mark.parametrize("raw", ["0", "-2", "nan", "inf", "1e999"])
def test_non_positive_or_non_finite_quantity_gets_the_same_specific_recovery(raw):
    df = _csv([{"label": "Milk", "qty": raw, "barcodes": "7290000066318", "produce": ""}])
    with pytest.raises(basket._ImportProblem) as caught:
        basket._import_rows(df)

    assert "Row 2 (<bdi>Milk</bdi>)" in caught.value.en
    assert f'quantity "<bdi>{raw}</bdi>"' in caught.value.en
    assert "בשורה 2 (<bdi>Milk</bdi>)" in caught.value.he


def test_imported_values_are_escaped_and_isolated_in_both_languages():
    df = _csv(
        [
            {
                "label": "<img src=x onerror=alert(1)>",
                "qty": "<b>two</b>",
                "barcodes": "7290000066318",
                "produce": "",
            }
        ]
    )
    with pytest.raises(basket._ImportProblem) as caught:
        basket._import_rows(df)

    for html in (caught.value.en, caught.value.he):
        assert "<img" not in html and "<b>two" not in html
        assert "&lt;img src=x onerror=alert(1)&gt;" in html
        assert "<bdi>&lt;img src=x onerror=alert(1)&gt;</bdi>" in html
        assert "<bdi>&lt;b&gt;two&lt;/b&gt;</bdi>" in html


def test_good_csv_still_imports_products_and_produce():
    df = _csv(
        [
            {"label": "Milk", "qty": "2", "barcodes": "7290000066318", "produce": ""},
            {"label": "Tomato", "qty": "1.5", "barcodes": "", "produce": "tomato"},
            {"label": "Defaults to one", "qty": "", "barcodes": "7290000041445", "produce": ""},
        ]
    )
    rows = basket._import_rows(df)
    assert rows[0] == {"barcodes": [7290000066318], "label": "Milk", "qty": 2.0}
    assert rows[1]["kind"] == "produce" and rows[1]["qty"] == 1.5
    assert rows[2]["qty"] == 1.0


def test_valid_csv_with_no_usable_items_keeps_the_existing_basket_and_explains():
    import importlib

    from streamlit.testing.v1 import AppTest

    # test_basket_empty's helper replaces the tab bodies on the shared module; restore
    # the real _tab_share before rendering it here.
    importlib.reload(basket)

    script = f"""
import sys
sys.path.insert(0, {str(ROOT)!r})
import streamlit as st
import nav
import ui
from views import basket
ui.begin_run()
if not st.session_state.get("seeded"):
    st.session_state["seeded"] = True
    nav.set_basket([{{"barcodes": [7290000066318], "label": "Milk", "qty": 1}}])
basket._tab_share()
"""
    at = AppTest.from_string(script, default_timeout=60).run()
    assert not at.exception, at.exception
    before = [dict(it) for it in at.session_state["basket"]]
    assert before and before[0]["label"] == "Milk"

    at.file_uploader[0].set_value(
        (
            "basket.csv",
            b"label,qty,barcodes,produce\nMystery row,1,,\nAnother row,2,,\n",
            "text/csv",
        )
    )
    at.run()
    at.button(key="bk_upload_go").click().run()
    assert not at.exception, at.exception
    assert [dict(it) for it in at.session_state["basket"]] == before
    alerts = " ".join(str(m.value) for m in at.markdown)
    assert alerts.count("bilingual-alert") == 1
    assert "role='alert'" in alerts
    assert "No usable items were found" in alerts
    assert "לא נמצאו בקובץ פריטים" in alerts


def test_bad_quantity_csv_shows_one_bilingual_alert_and_keeps_the_basket():
    import importlib

    from streamlit.testing.v1 import AppTest

    importlib.reload(basket)

    script = f"""
import sys
sys.path.insert(0, {str(ROOT)!r})
import streamlit as st
import nav
import ui
from views import basket
ui.begin_run()
if not st.session_state.get("seeded"):
    st.session_state["seeded"] = True
    nav.set_basket([{{"barcodes": [7290000066318], "label": "Milk", "qty": 1}}])
basket._tab_share()
"""
    at = AppTest.from_string(script, default_timeout=60).run()
    assert not at.exception, at.exception
    before = [dict(it) for it in at.session_state["basket"]]
    at.file_uploader[0].set_value(
        (
            "basket.csv",
            b'label,qty,barcodes,produce\n"<i>Bread</i>","two",7290000041445,\n',
            "text/csv",
        )
    )
    at.run()
    at.button(key="bk_upload_go").click().run()
    assert not at.exception, at.exception
    assert [dict(it) for it in at.session_state["basket"]] == before
    alerts = " ".join(str(m.value) for m in at.markdown)
    assert alerts.count("bilingual-alert") == 1
    assert "role='alert'" in alerts
    assert "<div lang='en' dir='ltr'>" in alerts
    assert "<div lang='he' dir='rtl' style='text-align:right'>" in alerts
    assert "Row 2 (<bdi>&lt;i&gt;Bread&lt;/i&gt;</bdi>)" in alerts
    assert "<i>Bread</i>" not in alerts
    assert "<bdi>two</bdi>" in alerts
