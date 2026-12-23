"""Labels for the CBS locality codes.

Taken from the CBS dictionary API (api.cbs.gov.il/Dictionary/geo/...,
locality_types, organizational_affiliations and Religions), 2024 edition.
English names for the settlement movements are our transliterations; the
Hebrew is the CBS wording.
"""

from __future__ import annotations

# צורת יישוב שוטפת: CBS folds size into the code for towns and cities.
LOCALITY_TYPES: dict[int, str] = {
    120: "Jewish city, 500,000+",
    130: "Jewish city, 200,000–499,999",
    140: "Jewish city, 100,000–199,999",
    150: "Jewish town, 50,000–99,999",
    160: "Jewish town, 20,000–49,999",
    170: "Jewish town, 10,000–19,999",
    180: "Jewish town, 5,000–9,999",
    190: "Jewish town, 2,000–4,999",
    191: "Moshav, 2,000–4,999",
    192: "Collective moshav, 2,000–4,999",
    193: "Kibbutz, 2,000–4,999",
    250: "Non-Jewish town, 50,000–99,999",
    260: "Non-Jewish town, 20,000–49,999",
    270: "Non-Jewish town, 10,000–19,999",
    280: "Non-Jewish town, 5,000–9,999",
    290: "Non-Jewish town, 2,000–4,999",
    310: "Moshav",
    320: "Collective moshav",
    330: "Kibbutz",
    340: "Jewish institutional locality",
    350: "Other Jewish rural locality",
    370: "Communal locality (yishuv kehilati)",
    440: "Non-Jewish institutional locality",
    450: "Other non-Jewish rural locality",
    460: "Bedouin tribe",
    510: "Place",
    520: "Employment centre",
    530: "Collective code",
}

# Codes that are not places people live in: employment centres (industrial
# zones) and the bookkeeping codes CBS uses for groups of localities.
NOT_LOCALITIES: frozenset[int] = frozenset({520, 530})

# Broad family, for filtering. Order is the order shown in the app.
FAMILIES: dict[str, frozenset[int]] = {
    "City or town": frozenset({120, 130, 140, 150, 160, 170, 180, 190}),
    "Kibbutz": frozenset({330, 193}),
    "Moshav": frozenset({310, 320, 191, 192}),
    "Communal locality": frozenset({370}),
    "Arab, Druze or Circassian town or village": frozenset({250, 260, 270, 280, 290, 450}),
    "Bedouin locality": frozenset({460}),
    "Other": frozenset({340, 350, 440, 510}),
}

# השתייכות ארגונית: the settlement movement a rural locality belongs to now.
# It is usually, but not always, the movement that founded it.
MOVEMENTS: dict[int, tuple[str, str]] = {
    -1: ("No movement", "יישוב ללא השתייכות ארגונית"),
    0: ("Urban, no movement", "יישוב עירוני ללא השתייכות ארגונית"),
    1: ("Moshav Movement", "תנועת המושבים"),
    2: ("HaPoel HaMizrachi", "הפועל המזרחי"),
    3: ("Religious Kibbutz Movement", "הקיבוץ הדתי"),
    6: ("HaOved HaTzioni", "העובד הציוני"),
    7: ("Farmers' Federation", "התאחדות האיכרים"),
    8: ("Poalei Agudat Yisrael", "פועלי אגודת ישראל"),
    9: ("Herut", "חרות"),
    10: ("HaIhud HaHakla'i (Agricultural Union)", "האיחוד החקלאי"),
    11: ("Amana", "אמנה"),
    12: ("Meshek HaOved HaLeumi", "משקי העובד הלאומי"),
    13: ("HaMerkaz HaHakla'i (Agricultural Centre)", "המרכז החקלאי"),
    15: ("Kibbutz Movement", "התנועה הקיבוצית"),
    19: ("No movement", "יישוב ללא השתייכות ארגונית"),
}

# דת יישוב
RELIGIONS: dict[int, str] = {
    1: "Jewish",
    2: "Non-Jewish",
    3: "Bedouin tribe",
    4: "Mixed",
}


def family_of(type_code: int | None) -> str:
    """The broad family a CBS locality type belongs to."""
    for family, codes in FAMILIES.items():
        if type_code in codes:
            return family
    return "Other"


def movement_label(code: int | None) -> str:
    """'Kibbutz Movement (התנועה הקיבוצית)', or '' when CBS records none."""
    if code is None or code not in MOVEMENTS:
        return ""
    english, hebrew = MOVEMENTS[code]
    if code in (-1, 0, 19):
        return english
    return f"{english} ({hebrew})"
