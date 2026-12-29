"""Basket CSV import/export against hostile files.

The upload is capped at 1 MB (.streamlit/config.toml), rows at
nav.MAX_LINES, and nav.set_basket bounds lines, barcodes per line,
total barcodes, label length and quantity. Also covered:

- a label starting with =, +, - or @ is neutralised on export, so
  opening basket.csv in a spreadsheet cannot run it as a formula;
- a barcode token with thousands of digits is skipped on import
  instead of making int() raise ValueError and crashing the page.
"""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = str(Path(__file__).resolve().parents[1])

SCRIPT = """
import sys
sys.path.insert(0, {root!r})
import streamlit as st
import nav
import views.basket as B
_orig = nav.PAGES
_real_download = st.download_button
def _capture(label, data, *a, **k):
    st.session_state["csv_bytes"] = data
    return _real_download(label, data, *a, **k)
st.download_button = _capture
nav.PAGES = {{"basket": st.Page(lambda: None, title="basket")}}
try:
    if {seed!r}:
        nav.set_basket([{{"barcodes": [7290000000017], "label": {seed!r}, "qty": 1}}])
    B._tab_share()
finally:
    nav.PAGES = _orig
    st.download_button = _real_download
"""


def _run(seed=""):
    at = AppTest.from_string(
        SCRIPT.format(root=ROOT, seed=seed), default_timeout=120
    ).run()
    assert not at.exception, [str(e.value) for e in at.exception]
    return at


def _import(at, payload: bytes):
    at.file_uploader[0].set_value(("basket.csv", payload, "text/csv")).run()
    go = [b for b in at.button if b.key == "bk_upload_go"]
    assert go, "Load it button missing after upload"
    return go[0].click().run()


def test_import_bounds_rows_barcodes_and_quantity():
    rows = ["label,qty,barcodes,produce"]
    rows.append("Milk,1e300," + " ".join(str(7290000000000 + i) for i in range(200)) + ",")
    rows += [f"Item{i},nan,7290000000017," for i in range(200)]
    at = _import(_run(), ("\n".join(rows) + "\n").encode())
    assert not at.exception, [str(e.value) for e in at.exception]
    basket = at.session_state["basket"]
    assert len(basket) <= 60
    assert all(len(it["barcodes"]) <= 40 for it in basket)
    assert all(0.25 <= it["qty"] <= 50 for it in basket)
    assert all(len(it["label"]) <= 80 for it in basket)


def test_import_malformed_rows_are_skipped_not_fatal():
    payload = (
        "label,qty,barcodes,produce\n"
        "No barcode,2,,\n"
        "Words,abc,not-a-barcode,\n"
        "Milk,2,7290000000017,\n"
    ).encode()
    at = _import(_run(), payload)
    assert not at.exception, [str(e.value) for e in at.exception]
    labels = [it["label"] for it in at.session_state["basket"]]
    assert labels == ["Milk"]


def test_export_neutralises_spreadsheet_formula_labels():
    at = _run(seed="=2+5+cmd|' /C calc'!A0")
    assert at.download_button, "Download as CSV button missing"
    text = at.session_state["csv_bytes"].decode("utf-8-sig")
    first_cell = text.splitlines()[1].split(",")[0].strip('"')
    assert not first_cell.startswith(("=", "+", "-", "@", "\t", "\r"))


def test_import_giant_barcode_token_is_skipped_not_fatal():
    payload = (
        "label,qty,barcodes,produce\n"
        f"Huge,1,{'9' * 5000},\n"
        "Milk,1,7290000000017,\n"
    ).encode()
    at = _import(_run(), payload)
    assert not at.exception, [str(e.value) for e in at.exception]
    labels = [it["label"] for it in at.session_state["basket"]]
    assert labels == ["Milk"]
