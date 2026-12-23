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
    assert "Row 3 (Bread)" in problem.en
    assert 'quantity "two"' in problem.en
    assert "positive number" in problem.en
    assert "dot for decimals" in problem.en
    assert "upload the file again" in problem.en
    assert "בשורה 3 (Bread)" in problem.he
    assert "<bdi>two</bdi>" in problem.he
    assert "אינה מספר חיובי" in problem.he
    assert "נקודה עשרונית" in problem.he
    assert "העלו את הקובץ שוב" in problem.he


@pytest.mark.parametrize("raw", ["0", "-2", "nan", "inf", "1e999"])
def test_non_positive_or_non_finite_quantity_gets_the_same_specific_recovery(raw):
    df = _csv([{"label": "Milk", "qty": raw, "barcodes": "7290000066318", "produce": ""}])
    with pytest.raises(basket._ImportProblem) as caught:
        basket._import_rows(df)

    assert "Row 2 (Milk)" in caught.value.en
    assert f'quantity "{raw}"' in caught.value.en
    assert "בשורה 2 (Milk)" in caught.value.he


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
    assert any("No usable items were found" in e.value for e in at.error)
    assert any("לא נמצאו בקובץ פריטים" in m.value for m in at.markdown)
