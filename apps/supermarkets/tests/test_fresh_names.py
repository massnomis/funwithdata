import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fresh_names import is_fresh  # noqa: E402

# Real names from the chains' files.
FRESH = [
    ("cucumber", "מלפפון"),
    ("cucumber", "מלפפון בייבי 350 גרם"),
    ("eggplant", "חציל בלדי"),
    ("tomato", "עגבניה"),
    ("tomato", "עגבניות שרי לובלו"),
    ("onion", "בצל יבש"),
    ("garlic", "שום יבש"),
    ("pepper", "פלפל אדום"),
    ("pepper", "פלפל צ'ילי בשקית א.אדמה"),
    ("corn", "תירס ארוז"),
    ("apple", "תפוח עץ גאלה איטליה*16קג"),
    ("lettuce", "חסה עגולה"),
    ("watermelon", "אבטיח ללא גרעינים"),
    ("pumpkin", "דלעת ארוזה חתוכה"),
    ("broccoli", "ברוקולי ארוז כ-350גרם"),
    ("blueberry", "אוכמניות 125 גרם"),
    ("dates", "תמר מגהול ענק 400 גרם"),
    ("green_beans", "שעועית ירוקה"),
    ("celery", "סלרי עלים חתוך (ק)"),
    ("anona", "אנונה"),
    ("anona", "אנונה, מחיר לפי משקל"),
    ("anona", "אנונה אורגנית במשקל"),
    ("dragonfruit", "פיטאיה"),
    ("carambola", "קרמבולה"),
    ("carambola", "קרמבולה א. אדמה"),
    ("papaya", "פפאיה כתומה"),
    ("papaya", "פאפאיה"),
    ("papaya", "פאפיה במשקל"),
    ("prickly_pear", "סברס ישראלי"),
    ("prickly_pear", "סברס מקולף"),
    ("feijoa", "פיג'ויה"),
    ("mulberry", "תות עץ"),
    ("strawberry", "תותים"),
]
PROCESSED = [
    ("cucumber", "מלפפון במלח 7-9 560 גרם"),
    ("cucumber", "מלפפונים חומץ10-12 560 ג"),
    ("cucumber", "מלפפון/ירקות במשקל"),
    ("eggplant", "חציל במיונז 250 גרם"),
    ("eggplant", "חציל פיקנטי 225ג צבר"),
    ("tomato", "עגבניות מרוסקות יכין"),
    ("garlic", "שום גבישי"),
    ("garlic", "שום קלוף 500 גרם"),
    ("corn", "תירס לפופקורן 500ג סוגת"),
    ("corn", "תירס מתוק מארז 3*123"),
    ("cabbage", "כרוב אדום 200 גרם"),
    ("broccoli", "ברוקולי 800 גר סנפרוסט"),
    ("green_beans", "שעועית ירוקה שלמה מו"),
    ("apricot", "משמש ענק 330 גרם"),
    ("plum", "שזיפים ללא גלעין 330 גרם"),
    ("cherry", "דובדבנים ללא חרצנים680גר"),
    ("lychee", "ליצי שלם"),
    ("strawberry", "תות שדה Muller Simpl"),
    ("lemon", "לימון JAVELאבקת ניקוי"),
    ("dates", "תמרים מרוסקים 500 גר"),
    ("blueberry", "אוכמניות כחולות מוקפ"),
    ("dragonfruit", "פיטאיה מיובש בטעם שוקולד אוכמניות 130 גר"),
    ("papaya", "פפאיה מיובשת"),
    ("papaya", "פאפאיה מיובשת 250 גר"),
    ("papaya", "פפאיה מסוכרת קופסא 1"),
]


@pytest.mark.parametrize(("key", "name"), FRESH)
def test_fresh(key, name):
    assert is_fresh(key, name)


@pytest.mark.parametrize(("key", "name"), PROCESSED)
def test_processed(key, name):
    assert not is_fresh(key, name)


def test_name_of_another_item_is_not_fresh():
    assert not is_fresh("tomato", "מלפפון")
