"""Names that used to show in Hebrew only: villages and councils, over.org.il's chains,
and the cheapest store on the fruit pages."""

from __future__ import annotations

import data as D
import pandas as pd
import ui


def test_villages_and_regional_councils_have_english_names():
    # a moshav inside a regional council: from the CBS locality list
    assert D.town_en("בת חפר") == "Bat Hefer"
    # a regional council's own full name: the council's name
    assert D.town_en("מועצה אזורית מטה בנימין") == "Mateh Binyamin Regional Council"
    # a town that is an area of its own keeps the area's spelling
    assert D.town_en("ראשון לציון") == "Rishon LeZion"
    assert D.town_en("") == ""
    assert D.town_en(float("nan")) == ""


def test_chain_en_uses_the_chain_code_then_the_hebrew_name(monkeypatch):
    monkeypatch.setattr(
        D, "_chain_names_en", lambda: {"אושר עד": "Osher Ad", "סיטי מרקט": "City Market"}
    )
    assert D.chain_en("שופרסל", "7290027600007:001") == "Shufersal"
    assert D.chain_en('אושר עד בע"מ') == "Osher Ad"
    assert D.chain_en("סיטי-מרקט") == "City Market"
    assert D.chain_en("Victory") == "Victory"
    assert D.chain_en("רשת לא ידועה") == "רשת לא ידועה"  # no English: as given
    assert D.chain_en(None) == ""


def test_chain_en_survives_a_missing_chain_list(monkeypatch):
    def down():
        raise RuntimeError("API down")

    monkeypatch.setattr(D, "_chain_names_en", down)
    assert D.chain_en("אושר עד") == "אושר עד"


def test_chain_names_come_from_the_chain_list(monkeypatch):
    chains = pd.DataFrame(
        {
            "brand": ["Osher Ad", "Shufersal", "חנות"],
            "banner": ["Osher Ad", "Shufersal · Deal", "חנות"],
            "name_he": ["אושר עד", "שופרסל", "חנות"],
            "sub_he": ["", "דיל", ""],
        }
    )
    monkeypatch.setattr(D, "chains_df", lambda: chains)
    names = D._chain_names_en.__wrapped__()  # the uncached function
    assert names["אושר עד"] == "Osher Ad"
    assert names["דיל"] == "Shufersal · Deal"
    assert "חנות" not in names  # no English for it


def test_store_text_names_the_town_in_english(monkeypatch):
    monkeypatch.setattr(D, "town_en", lambda c: {"ראשון לציון": "Rishon LeZion"}.get(c, ""))
    assert ui.store_text("Victory", "ראשון מזרח", "ראשון לציון") == "Victory, Rishon LeZion"
    # no English town: the Hebrew store name, isolated, as before
    assert ui.store_text("Rami Levy", "חדרה ויוה", "עיר") == ui.plain_place(
        "Rami Levy", "חדרה ויוה", "עיר"
    )
