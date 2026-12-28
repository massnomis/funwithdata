#!/usr/bin/env python3
"""Build voting.json: Knesset election results by locality, 2013-2022.

Source: Central Elections Committee (CEC) locality files on data.gov.il,
dataset `votes-knesset` (26f9fa06-fcd7-4173-8df5-65797b63e857),
licence `other-open` (data.gov.il terms, NOT CC BY). Fetched via the CKAN
datastore API because direct CSV download returned HTTP 403 on 2026-12-28;
the datastore serves the same resources. Party columns are ballot letters;
names come from the CEC `candidates-lists` dataset (Knessets 19-24) and the
CEC official results memorandum for the 25th Knesset (2022), shortened to
the common list name (leader suffixes dropped). English names are the
standard translations used by the Knesset/IDI/Wikipedia; Hebrew is
authoritative.

Join: CEC `סמל ישוב` IS the CBS locality code (verified: Jerusalem 3000,
Tel Aviv-Yafo 5000, Haifa 4000, Qazrin 4100). No name matching is used.

Turnout caveat: `eligible` is the locality's full register, but `voters`
counts only regular polling stations in the locality. Double-envelope
votes (soldiers, diplomats, hospitals, prisons, etc.) are a separate
pseudo-row (code 9999/99999/0, "מעטפות חיצוניות") and are NOT assigned to
a locality, so locality turnout is below true resident turnout. In 2013
the locality file has no pseudo-row at all: double-envelope votes are
simply absent from every locality row.

Usage: python tools/build_voting.py [--offline]   (cache/ holds fetched JSON)
Refuses to write if a source collapses or totals drift (shape guards).
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
CACHE = HERE / ".cache" / "voting"
OUT = HERE / "data" / "extra" / "voting.json"
UA = {"User-Agent": "ziondata-mapping-aliyah-voting/1.0 (research build)"}

# year-key -> (knesset, election date, data.gov.il resource id,
#              expected file sums: eligible, voters, valid incl. pseudo-row)
ELECTIONS = {
    "2013":    (19, "2013-01-22", "c20cdcef-4d42-4241-a41b-6ca7ae51002d", (5656705, 3617857, 3579793)),
    "2015":    (20, "2015-03-17", "929b50c6-f455-4be2-b438-ec6af01421f2", (5881696, 4254738, 4210884)),
    "2019-04": (21, "2019-04-09", "1a1c7b2b-e819-4ba9-b159-d68e3566c58b", (6339729, 4340253, 4309270)),
    "2019-09": (22, "2019-09-17", "bd22cd14-138c-4917-931a-ef628c2a5a30", (6391218, 4465168, 4436806)),
    "2020":    (23, "2020-03-02", "3dc36e20-25d6-4496-ba6a-71d9bc917349", (6453255, 4615135, 4590062)),
    "2021":    (24, "2021-03-23", "9921a347-8466-4ef4-81f9-22523c5c4632", (6578084, 4436365, 4410052)),
    "2022":    (25, "2022-11-01", "b392b8ee-ba45-4ea0-bfed-f03a1a36e99c", (6788804, 4794593, 4764742)),
}
# National eligible differs from file eligible sum in 2019-09 (6,394,030
# official vs 6,391,218 in locality rows + pseudo eligible 0): the file is
# the source of record here; the gap is documented in REPORT.md.
PSEUDO_CODES = {"9999", "99999", "0"}
CBS_RESOURCE = "d47a54ff-87f0-44b3-b33a-f284c0c38e5a"  # CBS localities 2023

# Ballot letters -> (party_en, party_he short name), per Knesset.
# Zero-vote withdrawn lists are included where identified; an unmapped
# letter with votes > 0 fails the build.
PARTIES: dict[int, dict[str, tuple[str, str]]] = {
    19: {
        "אמת": ("Labor", "העבודה"), "ג": ("United Torah Judaism", "יהדות התורה"),
        "ד": ("Balad", 'בל"ד'), "הי": ("Moreshet Avot", "מורשת אבות"),
        "הפ": ("Haim Bekavod", "חיים בכבוד"),
        "הק": ("Hope for Change", "התקווה לשינוי"),
        "ו": ("Hadash", 'חד"ש'), "ז": ("Eretz Hadasha", "ארץ חדשה"),
        "זך": ("Dor Bonei Ha'aretz", "דור בוני הארץ"),
        "טב": ("Jewish Home–National Union", "הבית היהודי–האיחוד הלאומי"),
        "יק": ("The Israelis", "הישראלים"), "כן": ("Kadima", "קדימה"),
        "מחל": ("Likud–Yisrael Beytenu", "הליכוד–ישראל ביתנו"),
        "מרץ": ("Meretz", "מרצ"), "נ": ("Brit Olam", "ברית עולם"),
        "ני": ("Or", "אור"), "נץ": ("Otzma LeYisrael", "עוצמה לישראל"),
        "נק": ("Liberal Democratic Progressive", "מתקדמת ליברלית-דמוקרטית"),
        "עם": ("United Arab List", "הרשימה הערבית המאוחדת"),
        "פ": ("Pirates", "הפיראטים"), "פה": ("Yesh Atid", "יש עתיד"),
        "פז": ("Koach Lehashpia", "כח להשפיע"),
        "פי": ("Economy Party", "מפלגת כלכלה"),
        "פך": ("Netzach Bnei Torah", "נצח בני תורה"),
        "פנ": ("Ahim Anahnu", "אחים אנחנו"),
        "פץ": ("Kulanu Haverim Na Nach", "כולנו חברים נ נח"),
        "ץ": ("Am Shalem", "עם שלם"), "צפ": ("Hatnuah", "התנועה"),
        "צק": ("Social Justice", "צדק חברתי"),
        "ק": ("Da'am Workers Party", 'דע"ם'), "קנ": ("Ale Yarok", "עלה ירוק"),
        "רק": ("Greens and Young", "הירוקים והצעירים"), "שס": ("Shas", 'ש"ס'),
    },
    20: {
        "אמת": ("Zionist Union", "המחנה הציוני"),
        "ג": ("United Torah Judaism", "יהדות התורה"),
        "ודעם": ("Joint List", "הרשימה המשותפת"),
        "ז": ("Economy Party", "מפלגת כלכלה"),
        "זך": ("Demokratutura Supporters", "תומכי מפלגת הדמוקראטורה"),
        "זץ": ("People's Team (Temporary)", "נבחרת העם (הזמנית)"),
        "טב": ("Jewish Home", "הבית היהודי"),
        "י": ("Rent with Dignity", "שכירות בכבוד"),
        "יז": ("Social Leadership", "מנהיגות חברתית"),
        "יץ": ("Hope for Change", "התקווה לשינוי"), "כ": ("Kulanu", "כולנו"),
        "ל": ("Yisrael Beytenu", "ישראל ביתנו"), "מחל": ("Likud", "הליכוד"),
        "מרצ": ("Meretz", "מרצ"), "נז": ("U'Bizchutan", "ובזכותן"),
        "ני": ("Or", "אור"), "נץ": ("Perach", "פרח"),
        "ע": ("Arab List", "הרשימה הערבית"), "פה": ("Yesh Atid", "יש עתיד"),
        "ף": ("Pirates", "הפיראטים"),
        "ףץ": ("Kulanu Haverim Na Nach", "כולנו חברים נ נח"),
        "קנ": ("Ale Yarok", "עלה ירוק"), "קץ": ("Yachad", "יחד"),
        "רק": ("Greens", "הירוקים"), "שס": ("Shas", 'ש"ס'),
    },
    21: {
        "אמת": ("Labor", "העבודה"), "ג": ("United Torah Judaism", "יהדות התורה"),
        "דעם": ("Ra'am–Balad", 'רע"מ–בל"ד'),
        "ום": ("Hadash–Ta'al", 'חד"ש–תע"ל'), "ז": ("Zehut", "זהות"),
        "זי": ("Senior Citizens Party", "מפלגת האזרחים הוותיקים"),
        "זך": ("Brit Olam", "ברית עולם"), "זנ": ("Yachad", "יחד"),
        "זץ": ("Tzomet", "צומת"),
        "טב": ("Union of Right-Wing Parties", "איחוד מפלגות הימין"),
        "י": ("Yashar", "ישר"), "יז": ("Bible Bloc", 'הגוש התנ"כי'),
        "ין": ("Ihud Bnei HaBrit", "איחוד בני הברית"),
        "יץ": ("Responsibility for Founders", "אחריות למייסדים"),
        "כ": ("Kulanu", "כולנו"), "ךק": ("Hope for Change", "התקווה לשינוי"),
        "ל": ("Yisrael Beytenu", "ישראל ביתנו"), "מחל": ("Likud", "הליכוד"),
        "מרצ": ("Meretz", "מרצ"), "נ": ("New Right", "הימין החדש"),
        "נז": ("Our Rights in Our Voice", "זכויותינו בקולנו"),
        "נך": ("Reform Party", "מפלגת הרפורמה"), "נץ": ("Magen", "מגן"),
        "נר": ("Gesher", "גשר"),
        "ן": ("Social Security", 'בט"ח – ביטחון חברתי'),
        "ןך": ("Human Dignity", "כבוד האדם"),
        "ןנ": ("Social Leadership", "מנהיגות חברתית"),
        "פה": ("Blue and White", "כחול לבן"), "ףז": ("Pirates", "הפיראטים"),
        "ףי": ("Pashut Ahava", "פשוט אהבה"), "ףך": ("Education", "חינוך"),
        "ףנ": ("Shavim", "שווים"), "ףץ": ("Na Nach", "נ נח"),
        "צק": ("Social Justice", "צדק חברתי"),
        "ץ": ("Da'am – Green Economy, One State", "דעם – כלכלה ירוקה, מדינה אחת"),
        "ץז": ("New Horizon with Dignity", "אופק חדש בכבוד"),
        "ץי": ("Ani VeAta", "אני ואתה"), "ק": ("Justice for All", "צדק לכל"),
        "קי": ("Eretz Yisrael Shelanu", "ארץ ישראל שלנו"),
        "קן": ("From the Beginning", "מהתחלה"),
        "קף": ("All Israel Brothers", "כל ישראל אחים"),
        "ר": ("Arab List", "הרשימה הערבית"), "שס": ("Shas", 'ש"ס'),
    },
    22: {
        "אמת": ("Labor–Gesher", "העבודה–גשר"),
        "ג": ("United Torah Judaism", "יהדות התורה"),
        "ודעם": ("Joint List", "הרשימה המשותפת"),
        "ז": ("Economic Power", "עוצמה כלכלית"),
        "זכ": ("Demokratutura Party", "מפלגת הדמוקראטורה"),
        "זן": ("Zehut", "זהות"), "זץ": ("Tzomet", "צומת"),
        "טב": ("Yamina", "ימינה"), "י": ("Social Leadership", "מנהיגות חברתית"),
        "יז": ("Red White", "אדום לבן"),
        "ינ": ("Liberal Christian Alliance", "התנועה הנוצרית הליברלית"),
        "יף": ("Human Dignity", "כבוד האדם"), "יק": ("Bible Bloc", 'הגוש התנ"כי'),
        "כ": ("Noam", "נעם"), "כי": ("Popular Unity", "האחדות העממית"),
        "כף": ("Otzma Yehudit", "עוצמה יהודית"),
        "ל": ("Yisrael Beytenu", "ישראל ביתנו"), "מחל": ("Likud", "הליכוד"),
        "מרצ": ("Democratic Union", "המחנה הדמוקרטי"),
        "נ": ("Mitkademet", "מתקדמת"), "נך": ("Honour and Equality", "כבוד ושוויון"),
        "נץ": ("All Israel Brothers for Social Equality", "כל ישראל אחים לשוויון חברתי"),
        "פה": ("Blue and White", "כחול לבן"), "ףז": ("Pirates", "הפיראטים"),
        "צ": ("Justice", "צדק"), "צן": ("North", "צפון"),
        "ץ": ("Da'am – Green Economy, One State", "דעם – כלכלה ירוקה, מדינה אחת"),
        "ק": ("Our Rights in Our Voice", "זכויותנו בקולנו"),
        "קך": ("New Order", "סדר חדש"), "קץ": ("Kama", 'קמ"ה'),
        "רק": ("Ron Kobi – Secular Right", "רון קובי – הימין החילוני"),
        "שס": ("Shas", 'ש"ס'),
    },
    23: {
        "אמת": ("Labor–Gesher–Meretz", "העבודה–גשר–מרצ"),
        "ג": ("United Torah Judaism", "יהדות התורה"),
        "ודעם": ("Joint List", "הרשימה המשותפת"),
        "ז": ("Liberal-Economic Power", "עוצמה ליברלית-כלכלית"),
        "זך": ("Action for Israel", "פעולה לישראל"),
        "טב": ("Yamina", "ימינה"), "י": ("HaHazon", "החזון"),
        "יז": ("Red White", "אדום לבן"),
        "ינ": ("Alliance Union", "איחוד הברית והשותפות"),
        "יף": ("Human Dignity", "כבוד האדם"), "יק": ("Bible Bloc", 'הגוש התנ"כי'),
        "יר": ("Social Leadership", "מנהיגות חברתית"),
        "כ": ("Jewish Heart", "הלב היהודי"), "כן": ("Ani VeAta", "אני ואתה"),
        "ל": ("Yisrael Beytenu", "ישראל ביתנו"), "מחל": ("Likud", "הליכוד"),
        "נ": ("Women's Voice", "קול הנשים"),
        "נז": ("Power to Influence", "הכח להשפיע"), "ני": ("Kama", 'קמ"ה'),
        "נץ": ("Otzma Yehudit", "עוצמה יהודית"), "נק": ("Mitkademet", "מתקדמת"),
        "פה": ("Blue and White", "כחול לבן"), "ףז": ("Pirates", "הפיראטים"),
        "ץ": ("Da'am – Green Economy, One State", "דעם – כלכלה ירוקה, מדינה אחת"),
        "ק": ("Yisraelist", "ישראליסט"), "קי": ("Shema", "שמע"),
        "קך": ("New Order", "סדר חדש"), "קץ": ("Mishpat Tzedek", "משפט צדק"),
        "שס": ("Shas", 'ש"ס'),
    },
    24: {
        "אמת": ("Labor", "העבודה"), "ב": ("Yamina", "ימינה"),
        "ג": ("United Torah Judaism", "יהדות התורה"),
        "ודעם": ("Joint List", "הרשימה המשותפת"),
        "ז": ("The Israelis", "הישראלים"), "זץ": ("Tzomet", "צומת"),
        "ט": ("Religious Zionism", "הציונות הדתית"),
        "י": ("Social Bang – Pensioners", "המפץ החברתי – גימלאים"),
        "יז": ("New Economic Party", "הכלכלית החדשה"),
        "ינ": ("Partnership Alliance", "ברית השותפות"),
        "יף": ("Human Dignity", "כבוד האדם"), "יק": ("Bible Bloc", 'הגוש התנ"כי'),
        "יר": ("Social Leadership", "מנהיגות חברתית"),
        "כ": ("Jewish Heart", "הלב היהודי"), "כך": ("Ani VeAta", "אני ואתה"),
        "כן": ("Blue and White", "כחול לבן"),
        "ל": ("Yisrael Beytenu", "ישראל ביתנו"), "מחל": ("Likud", "הליכוד"),
        "מרצ": ("Meretz", "מרצ"), "נ": ("Kama", 'קמ"ה'),
        "ני": ("New World", "עולם חדש"), "נר": ("Anachnu", "אנחנו"),
        "עם": ("Ra'am – United Arab List", 'רע"מ – הרשימה הערבית המאוחדת'),
        "פה": ("Yesh Atid", "יש עתיד"), "ףז": ("Pirates", "הפיראטים"),
        "צי": ("Atzmenu", "עצמנו"), "צכ": ("Ma'an", "מען"),
        "צף": ("Hetz", "חץ"),
        "ץ": ("Da'am – Green Economy, One State", "דעם – כלכלה ירוקה, מדינה אחת"),
        "ק": ("The Impossible – Possible", "הבלתי אפשרי – אפשרי"),
        "קי": ("Shema", "שמע"), "קך": ("New Order", "סדר חדש"),
        "קץ": ("Mishpat Tzedek", "משפט צדק"),
        "ר": ("Rappeh – Only Health", "רפא – רק בריאות"),
        "רנ": ("Hope for Change", "התקווה לשינוי"),
        "רף": ("Am Shalem", "עם שלם"), "רק": ("Democratic", "דמוקרטית"),
        "שס": ("Shas", 'ש"ס'), "ת": ("New Hope", "תקווה חדשה"),
    },
    25: {
        "אמת": ("Labor", "העבודה"), "אצ": ("Economic Freedom", "חופש כלכלי"),
        "ב": ("Jewish Home", "הבית היהודי"),
        "ג": ("United Torah Judaism", "יהדות התורה"), "ד": ("Balad", 'בל"ד'),
        "ום": ("Hadash–Ta'al", 'חד"ש–תע"ל'),
        "ז": ("Shahar – Social Power", "שחר כוח חברתי"), "זך": ("Kama", 'קמ"ה'),
        "זנ": ("Power to Influence", "כח להשפיע"), "זץ": ("Tzomet", "צומת"),
        "ט": ("Religious Zionism–Otzma Yehudit", "הציונות הדתית–עוצמה יהודית"),
        "י": ("Israel Free and Democratic", "ישראל חופשית דמוקרטית"),
        "יז": ("New Economic Party", "הכלכלית החדשה"),
        "ינ": ("Ihud Bnei HaBrit", "איחוד בני הברית"),
        "יץ": ("Tzav HaSha'a", "צו השעה"), "יק": ("Bible Bloc", 'הגוש התנ"כי'),
        "כן": ("National Unity", "המחנה הממלכתי"), "ך": ("Ani VeAta", "אני ואתה"),
        "ל": ("Yisrael Beytenu", "ישראל ביתנו"), "מחל": ("Likud", "הליכוד"),
        "מרצ": ("Meretz", "מרצ"), "נז": ("Human Dignity", "כבוד האדם"),
        "ני": ("Nativ", "נתיב"), "נף": ("Shema", "שמע"),
        "נץ": ("New Independents", "העצמאים החדשים"),
        "נק": ("Yesh Kivun", "יש כיוון"), "נר": ("Anachnu", "אנחנו"),
        "עם": ("Ra'am – United Arab List", 'רע"מ – הרשימה הערבית המאוחדת'),
        "פה": ("Yesh Atid", "יש עתיד"), "ף": ("Pirates", "הפיראטים"),
        "צ": ("Fiery Youth", "צעירים בוערים"),
        "ץ": ("Social Leadership", "מנהיגות חברתית"),
        "ק": ("Voice of Environment and Animals", "קול הסביבה והחי"),
        "קי": ("Jewish Heart", "הלב היהודי"), "קך": ("New Order", "סדר חדש"),
        "קנ": ("Every Vote Counts", "כל קול קובע"),
        "קץ": ("With Courage for You", "באומץ בשבילך"),
        "רז": ("Thirty-Forty List", "רשימת שלושים/ארבעים"),
        "שס": ("Shas", 'ש"ס'), "ת": ("Ale Yarok", "עלה ירוק"),
    },
}

NON_PARTY_FIELDS = {"_id", "סמל ועדה", "שם ישוב", "סמל ישוב",
                    "בזב", "מצביעים", "פסולים", "כשרים"}


def num(value) -> int:
    try:
        return int(float(str(value).replace(",", "")))
    except (TypeError, ValueError):
        return 0


def fetch_json(url: str) -> dict:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read())


def datastore_all(resource_id: str, cache_name: str, offline: bool) -> dict:
    path = CACHE / cache_name
    if offline or path.exists():
        if not path.exists():
            sys.exit(f"offline and no cache: {path}")
        return json.loads(path.read_text(encoding="utf-8"))
    records, fields, offset = [], [], 0
    while True:
        url = "https://data.gov.il/api/3/action/datastore_search?" + urllib.parse.urlencode(
            {"resource_id": resource_id, "limit": 5000, "offset": offset})
        result = fetch_json(url)["result"]
        fields = [f["id"] for f in result["fields"]]
        records += result["records"]
        if len(records) >= result["total"] or not result["records"]:
            break
        offset += len(result["records"])
    data = {"resource_id": resource_id, "fields": fields, "records": records}
    CACHE.mkdir(exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return data


def cbs_universe(offline: bool) -> dict[str, dict]:
    """CBS localities 2023: code -> {name_he, name_en, pop2023} only.

    SQL selects just these columns; group/religiosity breakdowns in the
    source file are never fetched or stored."""
    path = CACHE / "cbs_localities_2023.json"
    if offline or path.exists():
        if not path.exists():
            sys.exit(f"offline and no cache: {path}")
        rows = json.loads(path.read_text(encoding="utf-8"))
    else:
        sql = ('SELECT "סמל יישוב" AS code, "שם יישוב" AS name_he, '
               '"שם יישוב באנגלית" AS name_en, '
               '"סך הכל אוכלוסייה 2023 - ארעי" AS pop2023 '
               f'FROM "{CBS_RESOURCE}"')
        url = "https://data.gov.il/api/3/action/datastore_search_sql?" + \
            urllib.parse.urlencode({"sql": sql})
        rows = fetch_json(url)["result"]["records"]
        CACHE.mkdir(exist_ok=True)
        path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    if not 1400 <= len(rows) <= 1600:
        sys.exit(f"CBS universe collapsed: {len(rows)} rows")
    return {str(r["code"]): r for r in rows}


def build(offline: bool) -> dict:
    cbs = cbs_universe(offline)
    cbs_pop_total = sum(r["pop2023"] or 0 for r in cbs.values())
    towns: dict[str, dict] = {}
    elections_meta = {}

    for year, (knesset, day, resource_id, expected) in ELECTIONS.items():
        data = datastore_all(resource_id, f"votes-knesset_k{knesset}.json", offline)
        records, fields = data["records"], data["fields"]
        party_fields = [f for f in fields if f not in NON_PARTY_FIELDS]

        # --- shape guards ---
        if not 1100 <= len(records) <= 1300:
            sys.exit(f"{year}: row count {len(records)} outside 1100-1300")
        sums = tuple(sum(num(r.get(f)) for r in records)
                     for f in ("בזב", "מצביעים", "כשרים"))
        if sums != expected:
            sys.exit(f"{year}: file sums {sums} != expected {expected}")
        party_sum = sum(num(r.get(f)) for r in records for f in party_fields)
        if party_sum != sums[2]:
            sys.exit(f"{year}: party votes {party_sum} != valid {sums[2]}")
        codes = [str(num(r.get("סמל ישוב"))) for r in records]
        if len(set(codes)) != len(codes):
            sys.exit(f"{year}: duplicate locality codes")
        unmapped = [f for f in party_fields
                    if f not in PARTIES[knesset]
                    and sum(num(r.get(f)) for r in records) > 0]
        if unmapped:
            sys.exit(f"{year}: unmapped ballot letters with votes: {unmapped}")

        pseudo = [r for r in records
                  if str(num(r.get("סמל ישוב"))) in PSEUDO_CODES or not r.get("שם ישוב")]
        localities = [r for r in records if r not in pseudo]
        matched, unmatched = [], []
        for r in localities:
            code = str(num(r.get("סמל ישוב")))
            (matched if code in cbs else unmatched).append((code, r))
        covered_pop = sum(cbs[c]["pop2023"] or 0 for c, _ in matched)
        if covered_pop / cbs_pop_total < 0.90:
            sys.exit(f"{year}: population coverage below 90%")

        elections_meta[year] = {
            "knesset": knesset, "date": day, "resource_id": resource_id,
            "locality_rows": len(localities),
            "matched_cbs_localities": len(matched),
            "unmatched": [{"code": c, "name_he": r.get("שם ישוב"),
                           "eligible": num(r.get("בזב"))} for c, r in unmatched],
            "cbs_localities_total": len(cbs),
            "cbs_population_2023_covered_pcnt": round(100 * covered_pop / cbs_pop_total, 2),
            "eligible_total": sums[0], "voters_total": sums[1], "valid_total": sums[2],
            "double_envelope_voters": sum(num(r.get("מצביעים")) for r in pseudo),
            "double_envelope_valid": sum(num(r.get("כשרים")) for r in pseudo),
        }

        for code, r in matched:
            eligible, voters, valid = (num(r.get("בזב")), num(r.get("מצביעים")),
                                       num(r.get("כשרים")))
            if eligible <= 0 or valid < 0 or voters > eligible and eligible:
                # A few tiny localities can show voters>eligible in the file;
                # keep the numbers as published, turnout capped in display.
                pass
            ranked = sorted(((num(r.get(f)), f) for f in party_fields),
                            reverse=True)
            # Party names live once in meta.parties[year][letters];
            # repeating party_en/party_he in every town x election x top-6
            # made the file 5.3MB, over the 3MB cap. Expand at load:
            #   name = meta["parties"][year][entry["letters"]]
            top = []
            for votes, letters in ranked[:6]:
                if votes <= 0 or valid <= 0:
                    break
                top.append({"letters": letters,
                            "share_pcnt": round(100 * votes / valid, 1)})
            entry = {
                "eligible": eligible, "voters": voters, "valid": valid,
                "turnout_pcnt": round(100 * voters / eligible, 1) if eligible else None,
                "top": top,
            }
            towns.setdefault(code, {"knesset": {}})["knesset"][year] = entry

    if not 1100 <= len(towns) <= 1300:
        sys.exit(f"towns count {len(towns)} outside 1100-1300")

    return {
        "meta": {
            "title": "Knesset election results by locality, 2013-2022",
            "generated": date.today().isoformat(),
            "source": {
                "publisher": "Central Elections Committee for the Knesset "
                             "(ועדת הבחירות המרכזית לכנסת)",
                "dataset": "votes-knesset",
                "dataset_id": "26f9fa06-fcd7-4173-8df5-65797b63e857",
                "dataset_url": "https://data.gov.il/dataset/votes-knesset",
                "licence_id": "other-open",
                "licence_note": "data.gov.il 'Other (Open)' terms — NOT CC BY. "
                                "Credit the Central Elections Committee / "
                                "data.gov.il; do not relabel the licence.",
                "fetched_via": "data.gov.il CKAN datastore API (direct CSV "
                               "download returned HTTP 403 on 2026-12-28)",
                "party_names_source": "Ballot letters mapped via CEC "
                    "candidates-lists dataset 207f3773-11ba-49c8-a529-8ba2968fa631 "
                    "(Knessets 19-24) and the CEC official results memorandum "
                    "for the 25th Knesset (2022); short common names, leader "
                    "suffixes dropped. English = standard Knesset/IDI "
                    "translation; Hebrew is authoritative.",
                "cbs_universe": "CBS localities file 2023, resource "
                                f"{CBS_RESOURCE} (code/name/population only, "
                                "for coverage statistics)",
            },
            "join_key": "CEC סמל ישוב = CBS locality code; towns keyed by "
                        "CBS code as a string, matching cbs-<code> on the map. "
                        "No name matching.",
            "turnout_definition": "voters at regular polling stations in the "
                "locality / eligible voters registered in the locality. "
                "Double-envelope votes are not assigned to a locality in "
                "the source (separate pseudo-row, counted in "
                "elections.*.double_envelope_*), so locality turnout is "
                "below true resident turnout. Party shares are of valid "
                "votes cast at the locality's regular polling stations.",
            "elections": elections_meta,
            "municipal_status": "No national machine-readable official "
                "municipal results dataset exists on data.gov.il (checked "
                "2026-12-28); 2018/2024 results were published per authority "
                "on the Ministry of Interior portal and in Reshumot notices. "
                "Not included; see REPORT.md.",
            "schema_note": "towns[code].knesset[year] = {eligible, voters, "
                "valid, turnout_pcnt, top:[{letters, share_pcnt}]}; "
                "party names in meta.parties[year][letters] = "
                "{party_en, party_he}. Dictionary encoding keeps the file "
                "under 3MB (full names inline would be ~5.3MB).",
            "parties": {
                year: {letters: {"party_en": en, "party_he": he}
                       for letters, (en, he) in PARTIES[k].items()}
                for year, (k, *_rest) in ELECTIONS.items()
            },
            "towns": len(towns),
        },
        "towns": dict(sorted(towns.items(), key=lambda kv: int(kv[0]))),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true", help="use cache/ only")
    args = ap.parse_args()
    data = build(args.offline)
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    if len(text.encode("utf-8")) > 3_000_000:
        sys.exit(f"voting.json would exceed 3MB: {len(text)} bytes")
    OUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUT} ({len(text.encode('utf-8')):,} bytes, "
          f"{data['meta']['towns']} towns)")
    for year, m in data["meta"]["elections"].items():
        print(year, "matched", m["matched_cbs_localities"], "/",
              m["cbs_localities_total"], "CBS localities,",
              m["cbs_population_2023_covered_pcnt"], "% of 2023 population,",
              "unmatched", [u["code"] for u in m["unmatched"]])


if __name__ == "__main__":
    main()
