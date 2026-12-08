"""
Wholesale fruit and vegetable prices, from the Ministry of Agriculture.

Every market morning the Ministry and the government company Totzeret
Haaretz (Israel Wholesale Market) survey what fruit and vegetables sell for
at Tzrifin, the country's main wholesale market (Sunday to Thursday), and
once a week at the Jerusalem market. The survey is published from 06:00 at
prices.moag.gov.il ("מחירי תוצרת הארץ"), in shekels per kilo (per unit where
the item says so), for two grades: class A (סוג א') and premium (מובחר).

What this module keeps in cache/:

    wholesale_daily.parquet  every Tzrifin survey of the last ~13 months, one
                             row per day and product (backfilled once, then
                             a new day each morning), plus Jerusalem surveys
                             from the day the app first saw them
    wholesale_latest.json    each market's latest survey as published, with
                             the Ministry's own week/month/year averages
    wholesale_checked.json   past days already asked for, so empty days
                             (Fridays, Saturdays, holidays) aren't asked again

It also sets a supermarket shelf price beside each wholesale price (see
`markup`), from the store prices that produce.py collects.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import data as D
import numpy as np
import pandas as pd
import requests
from categories import PRODUCE_BY_KEY, match_produce
from config import CACHE_DIR

log = logging.getLogger(__name__)

SOURCE_SITE = "https://prices.moag.gov.il"
API = SOURCE_SITE + "/api/"
# The site's firewall refuses clients that don't look like a browser.
USER_AGENT = (
    "Mozilla/5.0 (compatible; supermarket-explorer/1.0; +https://supermarkets.ziondata.link)"
)
MARKETS = {1: "Tzrifin", 2: "Jerusalem"}
MARKET_NOTES = {1: "daily, Sunday to Thursday", 2: "weekly"}
CATEGORIES = {2: "Vegetables", 1: "Fruit", 0: "Citrus"}

DAILY_FILE = os.path.join(CACHE_DIR, "wholesale_daily.parquet")
LATEST_FILE = os.path.join(CACHE_DIR, "wholesale_latest.json")
CHECKED_FILE = os.path.join(CACHE_DIR, "wholesale_checked.json")
BACKFILL_DAYS = 400
CHECK_EVERY_MIN = 30
FETCH_PARALLEL = 3
MIN_SHELF_STORES = 40

_lock = threading.Lock()
_last_check = 0.0
_session: requests.Session | None = None


# ===========================================================================
#  Talking to the Ministry's site
# ===========================================================================


def _http() -> requests.Session:
    global _session
    if _session is None:
        s = requests.Session()
        s.headers.update(
            {
                "User-Agent": USER_AGENT,
                "Accept": "application/json, text/plain, */*",
                "Accept-Language": "he-IL,he;q=0.9,en;q=0.8",
            }
        )
        _session = s
    return _session


def _post(path: str, params: dict | None = None, body: dict | None = None):
    for attempt in range(3):
        try:
            r = _http().post(API + path, params=params, json=body, timeout=(10, 60))
            r.raise_for_status()
            return r.json()
        except (requests.RequestException, ValueError):
            if attempt == 2:
                raise
            time.sleep(2 * (attempt + 1))
    return None


def last_survey_date(site: int) -> dt.date:
    text = _post("getLastSurveyDate", {"siteId": site}, {"responseType": "text"})
    return dt.date.fromisoformat(str(text)[:10])


def fetch_day(day: dt.date, site: int) -> list[dict]:
    """Every product surveyed at a market on a day (empty when there was no survey)."""
    rows = _post(
        "agpsearch",
        {"NAME": "", "DATE": f"{day.isoformat()} 00:00:00", "SITEID": site, "TYPEAGR": -1},
    )
    return rows or []


def monthly_history(product_id: int, site: int = 1) -> pd.DataFrame:
    """Monthly average prices for one product over about two years (the site's
    own chart data). Fetched on demand; callers cache it."""
    out = _post(
        "chart/get-prices-graph",
        body={
            "productId": int(product_id),
            "siteId": int(site),
            "date": D.now_il().date().isoformat(),
            "period": 3,
            "deviceType": "desktop",
        },
    )
    df = pd.DataFrame((out or {}).get("prices") or [])
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"])
    return df.rename(columns={"priceA": "price_a", "priceM": "price_m"}).sort_values("date")


# ===========================================================================
#  Keeping the cache up to date
# ===========================================================================


def _num(v) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return np.nan
    return f if f > 0 else np.nan


def _daily_rows(rows: list[dict], site: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": [pd.Timestamp(str(r["date"])[:10]) for r in rows],
            "site": site,
            "product_id": [int(r["product_id"]) for r in rows],
            "name": [str(r["name"]).strip() for r in rows],
            "type": [int(r["type"]) for r in rows],
            "price_a": [_num(r.get("dailypricea")) for r in rows],
            "price_m": [_num(r.get("dailypricem")) for r in rows],
        }
    )


def _read_json(path: str, default):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def _write_json(path: str, obj) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)
    os.replace(tmp, path)


def _read_daily() -> pd.DataFrame:
    try:
        return pd.read_parquet(DAILY_FILE)
    except (OSError, ValueError):
        return pd.DataFrame()


def _save_daily(df: pd.DataFrame) -> None:
    df = (
        df.drop_duplicates(["date", "site", "product_id"], keep="last")
        .sort_values(["site", "date", "product_id"])
        .reset_index(drop=True)
    )
    tmp = DAILY_FILE + ".tmp"
    df.to_parquet(tmp, index=False)
    os.replace(tmp, DAILY_FILE)


def refresh(force: bool = False) -> None:
    """Fetch each market's latest survey and fill in any missing Tzrifin days.
    Cheap when nothing is new: two small requests at most every half hour."""
    global _last_check
    with _lock:
        if not force and time.time() - _last_check < CHECK_EVERY_MIN * 60:
            return
        _last_check = time.time()
        os.makedirs(CACHE_DIR, exist_ok=True)
        latest = _read_json(LATEST_FILE, {})
        daily = _read_daily()
        fresh: list[pd.DataFrame] = []

        for site in MARKETS:
            try:
                day = last_survey_date(site)
            except (requests.RequestException, ValueError) as e:
                log.warning("wholesale: no survey date for market %s: %s", site, e)
                continue
            have = latest.get(str(site), {})
            if have.get("date") == day.isoformat() and not force:
                continue
            rows = fetch_day(day, site)
            if not rows:
                continue
            latest[str(site)] = {
                "date": day.isoformat(),
                "fetched": D.now_il().isoformat(timespec="seconds"),
                "rows": rows,
            }
            fresh.append(_daily_rows(rows, site))
            log.info("wholesale: %s survey of %s, %d products", MARKETS[site], day, len(rows))
        if fresh:
            _write_json(LATEST_FILE, latest)

        # Backfill the Tzrifin history. Market days only; a day that came back
        # empty is remembered so it isn't asked for again.
        newest = latest.get("1", {}).get("date")
        if newest:
            end = dt.date.fromisoformat(newest)
            checked = set(_read_json(CHECKED_FILE, []))
            have_days = (
                set(daily.loc[daily["site"] == 1, "date"].dt.date.map(dt.date.isoformat))
                if not daily.empty
                else set()
            )
            todo = [
                d
                for d in (end - dt.timedelta(days=i) for i in range(1, BACKFILL_DAYS + 1))
                if d.weekday() not in (4, 5)  # Friday, Saturday
                and d.isoformat() not in checked
                and d.isoformat() not in have_days
            ]
            if todo:
                log.info("wholesale: backfilling %d Tzrifin days", len(todo))

                def one(d: dt.date) -> tuple[dt.date, list[dict] | None]:
                    try:
                        return d, fetch_day(d, 1)
                    except (requests.RequestException, ValueError):
                        return d, None

                with ThreadPoolExecutor(FETCH_PARALLEL) as pool:
                    for d, rows in pool.map(one, todo):
                        if rows is None:
                            continue  # failed; try again next time
                        if rows:
                            fresh.append(_daily_rows(rows, 1))
                        checked.add(d.isoformat())
                cutoff = (end - dt.timedelta(days=BACKFILL_DAYS + 30)).isoformat()
                _write_json(CHECKED_FILE, sorted(d for d in checked if d >= cutoff))

        if fresh:
            frames = [f for f in [daily, *fresh] if not f.empty]
            _save_daily(pd.concat(frames, ignore_index=True))
        _frames.clear()


def built_age() -> float | None:
    """Hours since the latest survey was fetched, or None before the first fetch."""
    try:
        return (time.time() - os.path.getmtime(LATEST_FILE)) / 3600
    except OSError:
        return None


# ===========================================================================
#  Names: which fruit or vegetable, which variety, in English
# ===========================================================================

# Wholesale spellings the store-side matcher doesn't know.
_ALIASES = (
    ("קליפים", "clementine"),
    ("גויב", "guava"),
    ("דלורית", "pumpkin"),
    ("צנוניות", "radish"),
    ("קולורבי", "kohlrabi"),
    ("קינרס", "artichoke"),
    ("קשוא", "zucchini"),
)
# Items with no store-side counterpart: English name only.
_OTHER_EN = {"פפאיה": "Papaya", "לוביה": "Yardlong beans", "לוף": "Luffa", "לפת": "Turnip"}

_WORDS_EN = {
    "אטינגר": "Ettinger",
    "האס": "Hass",
    "מיני": "mini",
    "ספדונה": "Spadona",
    "קוסציה": "Coscia",
    "יבוא": "imported",
    "טריומף": "Triumph",
    "אדומות": "red",
    "אדומה": "red",
    "אדום": "red",
    "לבנה": "white",
    "לבן": "white",
    "ולנסיה": "Valencia",
    "טבורי": "navel",
    "מיכל": "boxed",
    "גליה": "Galia",
    "שרנטה": "Charentais",
    "כתום": "orange-flesh",
    "אננס": "Ananas",
    "בהיר": "white",
    "כהה": "dark",
    "אוטם": "Autumn",
    "קריספ": "Crisp",
    "ביג": "Big",
    "פרל": "Pearl",
    "סקרלוטה": "Scarlotta",
    "קרימסון": "Crimson",
    "ארוז": "packed",
    "ארוזה": "packed",
    "ברונו": "Bruno",
    "בלק": "Black",
    "דיימונד": "Diamond",
    "גלה": "Gala",
    "גרני": "Granny",
    "סמיט": "Smith",
    "זהוב": "Golden",
    "דלישס": "Delicious",
    "סטרקינג": "Starking",
    "דל": "Del.",
    "פינק": "Pink",
    "ליידי": "Lady",
    "מקומי": "local",
    "יבש": "dry",
    "ריברסייד": "Riverside",
    "תפזורת": "loose",
    "חממה": "greenhouse",
    "עגולה": "round",
    "ערבית": "romaine",
    "אשכולות": "on the vine",
    "שרי": "cherry",
    "תמר": "plum",
    "חריף": "hot",
    "ירוק": "green",
    "צהוב": "yellow",
    "דזירה": "Desiree",
    "סגול": "purple",
    "יחידה": "per unit",
    "SBS": "SBS",
}
_SPEC = re.compile(
    r"קוטר\s*([\d.\-]+)|([\d.\-]+)\s*קוטר|([\d.\-]+)\s*ק\"ג|([\d.\-]+)\s*ס\"מ|יח'\s*1|\(([^)]*)\)"
)
_PER_UNIT = re.compile(r"יח'|יחידה")
_TWO_WORD_ITEMS = {"scallion", "green_beans", "potato"}


def item_key(name: str) -> str | None:
    n = str(name).strip()
    for prefix, key in _ALIASES:
        if n.startswith(prefix):
            return key
    p = match_produce(n)
    return p.key if p else None


def basis(name: str) -> str:
    return "unit" if _PER_UNIT.search(str(name)) else "kg"


def _variety_en(name: str, key: str | None) -> str:
    """'עגבניות שרי אשכולות' -> 'cherry, on the vine'; unknown words stay in Hebrew."""
    n = str(name)
    specs = []
    for m in _SPEC.finditer(n):
        if m.group(1) or m.group(2):
            size = (m.group(1) or m.group(2)).strip("-")
            # Fruit sizes are given in cm ("6.5"), vegetables in mm ("60-85").
            first = float(re.split(r"-", size)[0] or 0)
            specs.append(f"⌀{size} {'mm' if first >= 15 else 'cm'}")
        elif m.group(3):
            specs.append(f"{m.group(3)} kg")
        elif m.group(4):
            specs.append(f"{m.group(4)} cm")
    # The first word names the item ("בצל ירוק", "תפוח אדמה": the first two).
    words = _SPEC.sub(" ", n).split()[2 if key in _TWO_WORD_ITEMS else 1 :]
    out = " ".join(_WORDS_EN.get(w, w) for w in words)
    return " · ".join(p for p in (out, ", ".join(specs)) if p)


def label_for(name: str) -> tuple[str, str, str]:
    """(item label with emoji, English variety, produce key or '')."""
    key = item_key(name)
    if key:
        return PRODUCE_BY_KEY[key].label, _variety_en(name, key), key
    first = (str(name).split() or [""])[0]
    return "🧺 " + _OTHER_EN.get(first, str(name)), _variety_en(name, None), ""


# ===========================================================================
#  Frames for the page
# ===========================================================================

_frames: dict[str, tuple[float, object]] = {}


def _cached(name: str, path: str, build):
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        return None
    hit = _frames.get(name)
    if hit is not None and hit[0] == mtime:
        return hit[1]
    value = build()
    _frames[name] = (mtime, value)
    return value


def _avg(r: dict, period: str, grade: str) -> float:
    return _num(r.get(f"{period}price{grade}"))


def latest(site: int = 1) -> pd.DataFrame:
    """A market's latest survey: one row per product, with the Ministry's
    averages and English labels. `price` is class A where there is one,
    otherwise premium; `grade` says which."""

    def build() -> dict[int, pd.DataFrame]:
        out = {}
        for s, snap in _read_json(LATEST_FILE, {}).items():
            rows = []
            for r in snap.get("rows", []):
                item, variety, key = label_for(r["name"])
                a, m = _num(r.get("dailypricea")), _num(r.get("dailypricem"))
                g = "a" if np.isfinite(a) else "m"
                price = a if g == "a" else m
                change = _num(r.get(f"dailychange{g}"))
                rows.append(
                    {
                        "product_id": int(r["product_id"]),
                        "name": str(r["name"]).strip(),
                        "item": item,
                        "variety": variety,
                        "key": key,
                        "category": CATEGORIES.get(int(r["type"]), "Other"),
                        "basis": basis(r["name"]),
                        "date": pd.Timestamp(snap["date"]),
                        "price_a": a,
                        "price_m": m,
                        "grade": "Class A" if g == "a" else "Premium",
                        "price": price,
                        # The site sends today's price as a ratio of the previous survey's.
                        "change": (change - 1) * 100 if np.isfinite(change) else np.nan,
                        "week": _avg(r, "week", g),
                        "month": _avg(r, "month", g),
                        "quarter": _avg(r, "quarter", g),
                        "year": _avg(r, "year", g),
                    }
                )
            df = pd.DataFrame(rows)
            if not df.empty:
                for p in ("month", "year"):
                    df[f"vs_{p}"] = (df["price"] / df[p] - 1) * 100
            out[int(s)] = df
        return out

    got = _cached("latest", LATEST_FILE, build) or {}
    return got.get(site, pd.DataFrame())


def survey_date(site: int = 1) -> pd.Timestamp | None:
    snap = _read_json(LATEST_FILE, {}).get(str(site))
    return pd.Timestamp(snap["date"]) if snap else None


def daily(site: int = 1) -> pd.DataFrame:
    """Every stored survey for a market: date, product, class A and premium prices."""

    def build() -> pd.DataFrame:
        df = _read_daily()
        return df if df.empty else df.sort_values(["date", "product_id"]).reset_index(drop=True)

    df = _cached("daily", DAILY_FILE, build)
    if df is None or df.empty:
        return pd.DataFrame()
    return df[df["site"] == site]


def series(df: pd.DataFrame) -> pd.DataFrame:
    """One price per day per product, always from the same grade: class A if the
    product had a class A price on most days, otherwise premium."""
    if df.empty:
        return df
    share_a = df.groupby("product_id")["price_a"].apply(lambda s: s.notna().mean())
    use_a = df["product_id"].map(share_a) >= 0.5
    out = df.assign(price=np.where(use_a, df["price_a"], df["price_m"]))
    return out.dropna(subset=["price"])


def index(site: int = 1, min_products: int = 30) -> pd.DataFrame:
    """A wholesale produce index: each product's price over its own average across
    the stored period, and per survey day the median of those ratios (100 =
    average). A median of ratios is not thrown by a few products swinging hard."""
    s = series(daily(site))
    if s.empty:
        return s
    s = s.assign(rel=s["price"] / s.groupby("product_id")["price"].transform("mean"))
    by_day = s.groupby("date").agg(index=("rel", "median"), products=("rel", "size")).reset_index()
    by_day = by_day[by_day["products"] >= min_products]
    by_day["index"] = by_day["index"] * 100
    return by_day


# ===========================================================================
#  From market to shelf
# ===========================================================================

# Per item, the plain Hebrew names a shop gives the fresh, everyday version.
# A shelf product counts only if its whole name is one of these words plus
# harmless descriptors (colour, origin, packed/loose, variety): so "חציל" counts
# and "חציל במיונז 250 גרם" or "עגבניות מרוסקות" do not.
_PLAIN = {
    "tomato": ("עגבניה", "עגבנייה", "עגבניות"),
    "cucumber": ("מלפפון", "מלפפונים"),
    "pepper": ("פלפל", "פלפלים"),
    "carrot": ("גזר",),
    "onion": ("בצל", "בצלים"),
    "potato": ("תפוח אדמה", "תפוחי אדמה", 'תפו"א', "תפוא"),
    "sweet_potato": ("בטטה", "בטטות"),
    "eggplant": ("חציל", "חצילים"),
    "zucchini": ("קישוא", "קישואים"),
    "cabbage": ("כרוב",),
    "cauliflower": ("כרובית",),
    "broccoli": ("ברוקולי",),
    "lettuce": ("חסה",),
    "beet": ("סלק",),
    "radish": ("צנון", "צנונית", "צנוניות"),
    "kohlrabi": ("קולרבי",),
    "fennel": ("שומר",),
    "garlic": ("שום",),
    "pumpkin": ("דלעת",),
    "green_beans": ("שעועית ירוקה",),
    "artichoke": ("ארטישוק",),
    "scallion": ("בצל ירוק",),
    "orange": ("תפוז", "תפוזים"),
    "clementine": ("קלמנטינה", "קלמנטינות", "מנדרינה", "מנדרינות"),
    "grapefruit": ("אשכולית", "אשכוליות"),
    "pomelo": ("פומלה", "פומלית"),
    "lemon": ("לימון", "לימונים"),
    "avocado": ("אבוקדו",),
    "banana": ("בננה", "בננות"),
    "watermelon": ("אבטיח",),
    "melon": ("מלון",),
    "pear": ("אגס", "אגסים"),
    "apple": ("תפוח", "תפוחים", "תפוח עץ", "תפוחי עץ"),
    "persimmon": ("אפרסמון",),
    "pomegranate": ("רימון", "רימונים"),
    "kiwi": ("קיווי",),
    "grapes": ("ענבים", "ענב"),
    "plum": ("שזיף", "שזיפים"),
    "pineapple": ("אננס",),
    "passion": ("פסיפלורה",),
    "guava": ("גויאבה", "גויאבות"),
}
_HARMLESS = (
    "טרי טריה טריות טריים מובחר מובחרת מובחרים ארוז ארוזה ארוזים תפזורת בתפזורת במשקל משקל "
    "לפי ישראל ישראלי ישראלית מקומי מקומית יבוא סוג א ק אדום אדומה אדומים אדומות ירוק ירוקה "
    "ירוקים ירוקות צהוב צהובה צהובים לבן לבנה לבנים יבש יבשה גדול גדולה גדולים גדולות חממה "
    "שדה כתום כתומה בהיר בהירים כהה כהים עגול עגולה עגולות מארז מגש במגש בשקית שקית "
    "גאלה גלה גרני סמית סמיט פינק ליידי זהוב דלישס סטרקינג חרמון אנה יונתן "
    "האס אטינגר ריד פינקרטון נאבל מורקוט אור ולנסיה טבורי שמוטי "
    "קרימסון סקרלוטה תמר אשכולות גליה ספדונה קוסציה דזירה"
).split()
_HARMLESS_RX = "|".join(sorted((re.escape(w) for w in _HARMLESS), key=len, reverse=True))
_PLAIN_RX = {
    key: re.compile(
        rf"^(?:{'|'.join(sorted((re.escape(w) for w in words), key=len, reverse=True))})"
        rf"(?:\s+(?:{_HARMLESS_RX}))*$"
    )
    for key, words in _PLAIN.items()
}


# Sold so differently in the two places that the prices don't compare.
NOT_COMPARABLE = {
    ("pineapple", "*"): "the market prices whole fruit of unknown size, by the kilo or per fruit",
    ("scallion", "kg"): "shops sell bunches, which come out at a meaningless price per kilo",
    (
        "pumpkin",
        "kg",
    ): "the market sells whole pumpkins of 10–25 kg; shops sell cut, wrapped pieces",
}


def _plain(name: str) -> str:
    n = re.sub(r"[()\[\]'׳*.,\-/]+", " ", str(name))
    n = re.sub(r"\s+", " ", n).strip()
    return n


def shelf_prices() -> pd.DataFrame:
    """Per item and basis: across supermarkets, the median of each store's
    cheapest plain, fresh version of it (organic left out)."""
    import produce  # noqa: PLC0415 (the produce module loads the store directory)

    df = produce.prices()
    if df.empty:
        return pd.DataFrame()
    d = df[~df["organic"] & df["key"].isin(list(_PLAIN))]
    names = d[["key", "name"]].drop_duplicates()
    names = names[
        [
            bool(_PLAIN_RX[k].match(_plain(n)))
            for k, n in zip(names["key"], names["name"], strict=True)
        ]
    ]
    d = d.merge(names, on=["key", "name"])
    per_store = d.groupby(["key", "basis", "store_id"])["price"].min().reset_index()
    out = (
        per_store.groupby(["key", "basis"])
        .agg(
            shelf=("price", "median"),
            shelf_low=("price", lambda s: s.quantile(0.25)),
            stores=("store_id", "nunique"),
        )
        .reset_index()
    )
    return out[out["stores"] >= MIN_SHELF_STORES]


def markup(site: int = 1) -> pd.DataFrame:
    """One row per fruit or vegetable sold both ways on the same basis (per kg
    or per unit): the wholesale price, the typical shelf price, and the gap.

    Wholesale is the median of the item's surveyed varieties (class A where
    graded, else premium). Cherry tomatoes are left out of tomatoes, as the
    shelf side only counts plain tomatoes."""
    lat = latest(site)
    if lat.empty:
        return pd.DataFrame()
    w = lat[(lat["key"] != "") & lat["price"].notna() & ~lat["name"].str.contains("שרי")]
    whole = (
        w.groupby(["key", "basis"])
        .agg(
            wholesale=("price", "median"),
            wholesale_year=("year", "median"),
            varieties=("name", "size"),
            names=("name", lambda s: " · ".join(s)),
        )
        .reset_index()
    )
    shelf = shelf_prices()
    if shelf.empty:
        return pd.DataFrame()
    m = whole.merge(shelf, on=["key", "basis"])
    m = m[
        [
            (k, b) not in NOT_COMPARABLE and (k, "*") not in NOT_COMPARABLE
            for k, b in zip(m["key"], m["basis"], strict=True)
        ]
    ]
    # A shelf price under the wholesale one means the two units differ (a small
    # fruit on the shelf, a large one at the market), not a bargain.
    m = m[m["shelf"] >= m["wholesale"]]
    m["item"] = m["key"].map(lambda k: PRODUCE_BY_KEY[k].label)
    m["kind"] = m["key"].map(lambda k: PRODUCE_BY_KEY[k].kind)
    m["gap"] = m["shelf"] - m["wholesale"]
    m["markup"] = (m["shelf"] / m["wholesale"] - 1) * 100
    m["share"] = m["wholesale"] / m["shelf"] * 100
    return m.sort_values("markup", ascending=False, ignore_index=True)


__all__ = [
    "MARKETS",
    "SOURCE_SITE",
    "refresh",
    "built_age",
    "latest",
    "survey_date",
    "daily",
    "series",
    "index",
    "monthly_history",
    "markup",
    "shelf_prices",
]
