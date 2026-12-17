"""Build sources/locality_names_en.json: English names for Israeli localities, keyed like urban.normalize.

    python build_names.py ../mapping_aliyah/data/localities.geojson.gz

The input is the localities layer of the sibling mapping_aliyah app (CBS locality list with OpenStreetMap
names). A few towns whose spelling differs between the Tax Authority and that list are added by hand
below. The output is committed, so the app does not need the input at run time.
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

from urban import normalize

OUT = Path(__file__).resolve().parent / "sources" / "locality_names_en.json"

# Hebrew spelling used by the Tax Authority or mitar -> English.
EXTRA = {
    "נצרת עילית": "Nof HaGalil",
    "מודיעין-מכבים-רע": "Modi'in-Makkabbim-Re'ut",  # the Tax Authority cuts the name short
    "מעלה שומרון": "Ma'ale Shomron",
    "בית אריה": "Beit Arye",
    "שערי תקווה": "Sha'arei Tikva",
    "עץ אפרים": "Etz Efraim",
    "כעביה-טבאש-חג'אג'": "Ka'abiyye-Tabbash-Hajajre",
    "הרצליה": "Herzliya",
    "נהריה": "Nahariya",
    "יהוד": "Yehud-Monosson",
    "יהוד-מונוסון": "Yehud-Monosson",
    # The CBS list spells some well-known places in a way few readers recognise; use the common spelling.
    "קיסריה": "Caesarea",
    "רעננה": "Ra'anana",
    "ראשון לציון": "Rishon LeZion",
    "פתח תקווה": "Petah Tikva",
    "כפר סבא": "Kfar Saba",
    "נס ציונה": "Ness Ziona",
    "אשקלון": "Ashkelon",
    "בני ברק": "Bnei Brak",
    "קריית גת": "Kiryat Gat",
    "קריית שמונה": "Kiryat Shmona",
    "קריית אתא": "Kiryat Ata",
    "קריית מוצקין": "Kiryat Motzkin",
    "קריית ביאליק": "Kiryat Bialik",
    "קריית ים": "Kiryat Yam",
    "קריית אונו": "Kiryat Ono",
    "קריית אתא": "Kiryat Ata",
    "קריית מלאכי": "Kiryat Malakhi",
    "קריית ארבע": "Kiryat Arba",
    "קריית עקרון": "Kiryat Ekron",
    "קריית טבעון": "Kiryat Tivon",
    "קרית טבעון": "Kiryat Tivon",
    "קריית יערים": "Kiryat Yearim",
    "מבשרת ציון": "Mevaseret Zion",
    "זכרון יעקב": "Zichron Yaakov",
    "גני תקווה": "Ganei Tikva",
    "כפר יונה": "Kfar Yona",
    "עכו": "Acre (Akko)",
    "צפת": "Safed (Tzfat)",
    "אילת": "Eilat",
    "מעלה אדומים": "Ma'ale Adumim",
    "אריאל": "Ariel",
    "עמנואל": "Immanuel",
    "גבעת זאב": "Givat Ze'ev",
    "קרני שומרון": "Karnei Shomron",
    "אלפי מנשה": "Alfei Menashe",
    "ביתר עילית": "Beitar Illit",
    "כוכב יאיר": "Kochav Yair",
    "פרדס חנה-כרכור": "Pardes Hanna-Karkur",
    "הרצליה": "Herzliya",
    "קצרין": "Katzrin",
    # Spelling variants used by the over.org.il neighbourhood price map.
    "א-טירה": "Tire",
    "א-רינה": "Reine",
    "אבו קורינאת": "Abu Qureinat",
    "אזור תעשייה משגב (תרדיון)": "Tradion Industrial Park (Misgav)",
    "איכסאל": "Iksal",
    "איעבלין": "I'billin",
    "אל-ביענה": "Bi'ne",
    "באקה אל-ר'רבייה": "Baqa Al-Gharbiyye",
    "בית א-רוש אל-פוקא": "Beit ar Rush al Fauqa",
    "ג'דידה-מכר": "Judeide-Maker",
    "ג'יסר א-זרקא": "Jisr Az-Zarqa",
    "דיר אל-אסד": "Deir Al-Asad",
    "זיכרון יעקב": "Zichron Yaakov",
    "טייבה (בשרון)": "Tayibe",
    "יוקנעם עילית": "Yoqne'am Illit",
    "יפיע (יאפת א-נאס'רה)": "Yafi",
    "כוכב יאיר-צור יגאל": "Kochav Yair-Tzur Yigal",
    "לקייה": "Laqye",
    "מיעיליא": "Mi'elya",
    "מר'אר": "Mughar",
    "עארה-ערערה": "Ar'ara",
    "עיספייא": "Isifya",
    "פארק תעשיות ספירים": "Sapir Industrial Park",
    "פורידיס": "Fureidis",
    "קס'ר א-סיר": "Qasr A-Sir",
    "קריית תעופה": "Kiryat Tufa",
    "שגב שלום (שוקייב א-סלאם)": "Segev-Shalom",
    "תל שבע (תל א-סבע)": "Tel Sheva",
    "תראבין א-ס'אנע (יישוב)": "Tarabin As-Sani",
    # Sub-districts (CBS), which the long-run table shows beside every locality.
    "ראמאללה": "Ramallah",
    "ג'נין": "Jenin",
    "השרון": "HaSharon",
    "כנרת": "Kinneret",
    "בית לחם": "Bethlehem",
    "גולן": "Golan",
    "ירדן-יריחו": "Jordan-Jericho",
}


def build(src: Path, out: Path = OUT) -> int:
    doc = json.loads(gzip.open(src, "rt", encoding="utf-8").read())
    names: dict[str, str] = {}
    for feat in doc["features"]:
        p = feat["properties"]
        if p.get("name_he") and p.get("name"):
            names.setdefault(normalize(p["name_he"]), p["name"])
    for he, en in EXTRA.items():
        names[normalize(he)] = en
    out.write_text(
        json.dumps(dict(sorted(names.items())), ensure_ascii=False, indent=0), encoding="utf-8"
    )
    return len(names)


if __name__ == "__main__":
    print(build(Path(sys.argv[1])), "names written to", OUT)
