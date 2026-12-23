"""
Is a produce product the fresh fruit or vegetable, or something made from it?

The chains' files name a jar of pickles "מלפפון במלח 7-9 560 גרם", a tub of eggplant
salad "חציל במיונז 400 גרם" and a can of lychees "ליצי שלם 560 גרם": each starts with
the item's name, so the produce search finds them. Blocking processing words never
ends (every brand and salad has its own), so this works the other way round: a name
counts as fresh only if, after the item's own name, every word is one that fresh
produce is described with (colour, size, variety, origin, pack, weight, grower, chain,
kosher mark). Any other word means it is not plain fresh produce.

A few items are also sold tinned, dried or frozen under a bare name with a pack weight
("משמש ענק 330 גרם" is dried apricots), so for those a weight in grams is enough.
"""

from __future__ import annotations

import re
from functools import lru_cache

from categories import PROCESSED, PRODUCE, clean

# Words fresh produce is described with, whatever the item. Hebrew final letters are
# folded (ך→כ and so on) before comparing, so each word is listed once.
_GENERIC = """
גרם גר ג קג ק קילו יח יחידה יחידות במשקל משקל שקיל לפי מחיר כ סמ ממ א A
ארוז ארוזה ארוזים ארוזות מארז מארזים שקית בשקית רשת ברשת מגש במגש מגשית במגשית
תפזורת בתפזורת תיפזורת אריזה באריזה משפחתית מיכל במיכל סלסלה בסלסלה צמד זוג
טרי טריה טריות טריים טרייה רענן רעננה רעננים מובחר מובחרת מובחרים מובחרות מהודר
פרימיום פרמיום פלוס סוג בשל בשלה בשלים מוכן לאכילה למאכל מיוחד רגיל רגילה בודד בודדת
מתוק מתוקה מתוקים עגול עגולה עגולים עגולות בלדי בלאדי למילוי שלם שלמה
גדול גדולה גדולים גדולות ענק ענקית קטן קטנה קטנים קטנות בינוני בינונית בינוניים
מיני ננסי בייבי בייב
אדום אדומה אדומים אדומות ירוק ירוקה ירוקים ירוקות צהוב צהובה צהובים צהובות כתום כתומה
כתומים לבן לבנה לבנים לבנות שחור שחורה שחורים שחורות סגול סגולה חום חומה חומים חומות
ורוד ורודה ורודים בהיר בהירה בהירים כהה כהים צבעוני צבעונית צבעוניים מיקס משולש שלישייה
ישראל ישראלי ישראלית ישראליים מקומי מקומית יבוא ייבוא מיובא תוצרת איטליה איטלקי ספרד ספרדי
יוון יווני טורקיה טורקי מצרים מצרי הולנד הולנדי צרפת ארגנטינה צילה צ'ילה פרו
דרום אפריקה אמריקה ארהב ארצות הברית סין סיני ניו זילנד זילנדי ניוזילנדי
שדה מהשדה חממה מחממה הידרופוני הידרופונית שורש עם בלי ללא
אורגני אורגנית אורגניים אורגניות אורגנים
רמי לוי שופרסל יוחננוף ויקטורי אושר עד יש חסד קרפור טיב טעם קשת טעמים חצי חינם
מהדרין בדצ עדח כשר גלאט היתר מכירה
חסלט אדמה הכפר יבולי ערוגות המושב חוות שדות בעמק תקוע תקומה ארבל ויליגר מרינה אפרתי
קטיף ברכת דוד משה החוף בתלם חקלאים גידולי משק אמיתי
""".split()

# Words that belong to one item: its varieties, or the rest of a two-word name.
_KEY_WORDS = {
    "orange": "ולנסיה טבורי שמוטי נאבל מורו דם אור למיץ",
    "clementine": "מורקוט אור מיכל אודם קלמנטינה מנדרינה מנדרינות",
    "grapefruit": "אדומה לבנה סאני",
    "pomelo": "פומלית",
    "lemon": "ליים סיני",
    "avocado": "האס הס אס אטינגר ריד פינקרטון נבאל טייבה טופ גרין מור גליל גרנות",
    "banana": "",
    "mango": "מאיה קיט שלי טומי",
    "pineapple": "",
    "anona": "צרימויה שרימויה",
    "dragonfruit": "דרגון פרוט",
    "durian": "",
    "carambola": "",
    "papaya": "",
    "prickly_pear": "מקולף מקולפים",
    "feijoa": "",
    "jackfruit": "",
    "longan": "",
    "mulberry": "",
    "kiwi": "זהוב גולד סאן גרין בראשית פירו",
    "apple": "עץ גאלה גלה גרני סמית סמיט פינק ליידי פינקריספי מוזהב זהוב דלישס "
    "סטרקינג סטארקינג חרמון אנה ענה יונתן קנזי פוג'י פוגי ברייבורן נאשי גרנד לוליפופ "
    "סטורי גויה",
    "pear": "ספדונה קוסציה כוסיה דרהי יוסטה סנטה מריה אנג'ו בלניקיליה נאשי תפוח",
    "peach": "",
    "nectarine": "",
    "plum": "מטלי שגיב מאורך אבטיח",
    "apricot": "",
    "cherry": "",
    "persimmon": "שרון קרמבו",
    "pomegranate": "",
    "fig": "",
    "dates": "",
    "grapes": "ענב ענבים ללא חרצנים גרעינים סקרלוטה קרימסון אדורה סייבל טלי רד גלובל "
    "סופריור שוגראון שוגרואן אוטום ויקטוריה בוטיק ענבי טל סוויט סלבריישן קריספיז "
    "קריספ לכיש ארבע עונות",
    "watermelon": "ללא גרעינים חרצנים חצאים חצי אישי סידלס",
    "melon": "גליה כתום ספדונה אננס פונטו גולדן סוויט קנרי בוכרי שרנטה חרבוזה ארומה",
    "strawberry": "שדה",
    "blueberry": "כחולות",
    "tomato": "שרי תמר אשכולות לובלו מגי שוקו ליקופן נחומי יובל טינקרבל עגול עגולה תמרים",
    "cucumber": "",
    "pepper": "חריף חריפים רמירו רומירו שושקה שושוקה שישקה טינקרבל ביס צילי",
    "carrot": "",
    "onion": "יבש יבשה שאלוט שיפודים לשיפודים",
    "scallion": "צעיר מהשורש",
    "garlic": "יבש יבשה סולו פנינה ראשים ראש",
    "potato": "אדמה תפוא תפו גורמה אגו שף לטיגון לאפיה אפיה יפרו גלי",
    "sweet_potato": "",
    "eggplant": "בלדי",
    "zucchini": "זוקיני זוקוני ערבי",
    "pumpkin": "חתוכה חתוך ערמונים ספגטי חמאה יפנית אקזוטית",
    "cabbage": "סיני ניצנים",
    "cauliflower": "",
    "broccoli": "",
    "lettuce": "אייסברג ערבית לבבות רומית קיסר לאליק לליק סלנובה",
    "herbs": "גומי",
    "celery": "עלים ועלים שורש ושורש ושורשים ראש אמריקאי חתוך",
    "beet": "עלים מנגולד",
    "radish": "עלים",
    "kohlrabi": "",
    "fennel": "",
    "leek": "לוף",
    "spinach": "עלים עלי סלק מנגולד ניו זילנדי ניוזילנדי",
    "artichoke": "",
    "corn": "",
    "mushroom": "שמפניון שמפיניון פורטובלו פורטבלו פורטובלה פורטבולה שימאגי שיטאקי מלך "
    "היער יער סטייק שינוקי טריו אקזוטי",
    "green_beans": "דקה",
    "okra": "כפתורים",
    "ginger": "",
}

# Items sold tinned, dried or as salads under a bare name with a pack weight:
# for these, a weight in grams on the label means it is not fresh.
_PACKED_IS_PROCESSED = frozenset(
    "apricot plum cherry lychee peach pineapple fig mango papaya "
    "eggplant beet corn artichoke cabbage lettuce okra".split()
)
# Items whose big bags are frozen: a pack of at least this many grams is not fresh.
_FROZEN_BAG_G = {
    "broccoli": 400,
    "cauliflower": 400,
    "blueberry": 300,
    "green_beans": 600,
    "spinach": 600,
    "carrot": 600,
    "strawberry": 800,
}
# Words that mark the tinned or frozen form of one item even though they describe
# fresh produce elsewhere: whole green beans come frozen, whole lychees tinned.
_KEY_DENY = {"green_beans": {"שלמה"}, "lychee": {"שלם", "שלמים"}}
_MULTIPACK = re.compile(r"\d\s*\*\s*\d")
# Dates are always sold packed and dried, so for them only processed forms are
# left out (date paste, stuffed or coated dates).
_PACKED_ANYWAY = {"dates"}
_DATES_PROCESSED = re.compile(r"מרוסק|ממרח|סילאן|ממולא|מצופ|חטיף|עוגי")

_FOLD = str.maketrans("ךםןףץ", "כמנפצ")
_GRAMS = re.compile(r"(\d{2,4})\s*(?:גרם|גר|ג)(?![א-ת])")
_KILOS = re.compile(r"(\d{1,2}(?:\.\d)?)\s*(?:ק\"ג|קג|קילו)")
_ITEM_RX = {p.key: re.compile(r"^" + p.pattern) for p in PRODUCE}


def _fold(word: str) -> str:
    return word.translate(_FOLD)


def _words(text: str) -> list[str]:
    # Join abbreviations (בד"ץ, ק"ג, תפו"א, ג') before splitting on punctuation.
    t = re.sub(r"(?<=[א-ת])[\"'`׳״](?=[א-ת]|\s|$)", "", text)
    t = re.sub(r"[()\[\]{}*.,:;!?\"'`׳״/\\+\-–_|%~#=&]+", " ", t)
    t = re.sub(r"(?<=\d)(?=[^\d\s])|(?<=[^\d\s])(?=\d)", " ", t)
    return [_fold(w) for w in t.split() if not w.isdigit()]


_GENERIC_SET = frozenset(_words(" ".join(_GENERIC)))
_KEY_SETS = {k: frozenset(_words(v)) for k, v in _KEY_WORDS.items()}
_KEY_DENY = {k: frozenset(_words(" ".join(v))) for k, v in _KEY_DENY.items()}


@lru_cache(maxsize=20000)
def is_fresh(key: str, name: str) -> bool:
    """True if `name` (a product of produce item `key`) is the fresh item itself."""
    n = clean(name)
    rx = _ITEM_RX.get(key)
    m = rx.match(n) if rx else None
    if m is None:
        return False
    if key in _PACKED_ANYWAY:
        return not (_DATES_PROCESSED.search(n) or PROCESSED.search(n))
    # Drop the rest of the word the item's pattern stopped in ("עגבני|ות").
    rest = re.sub(r"^[א-ת'\"`׳״]*", "", n[m.end() :])
    grams = [int(g) for g in _GRAMS.findall(rest)]
    grams += [round(float(k) * 1000) for k in _KILOS.findall(rest)]
    if key in _PACKED_IS_PROCESSED and (grams or _MULTIPACK.search(rest)):
        return False
    if key in _FROZEN_BAG_G and any(g >= _FROZEN_BAG_G[key] for g in grams):
        return False
    allowed = _GENERIC_SET | _KEY_SETS.get(key, frozenset())
    words = _words(rest)
    if _KEY_DENY.get(key, set()) & set(words):
        return False
    for i, w in enumerate(words):
        if w in allowed or len(w) == 1:
            continue
        # Names are cut at about 20 characters: a cut-off last word passes if it
        # starts an allowed one.
        if i == len(words) - 1 and len(n) >= 18 and any(a.startswith(w) for a in allowed):
            continue
        return False
    return True
