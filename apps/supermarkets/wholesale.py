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


def _chart_history(product_id: int, site: int, period: int) -> pd.DataFrame:
    out = _post(
        "chart/get-prices-graph",
        body={
            "productId": int(product_id),
            "siteId": int(site),
            "date": D.now_il().date().isoformat(),
            "period": int(period),
            "deviceType": "desktop",
        },
    )
    df = pd.DataFrame((out or {}).get("prices") or [])
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"])
    out = df.rename(columns={"priceA": "price_a", "priceM": "price_m"}).sort_values("date")
    for col in ("price_a", "price_m"):
        if col in out:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def monthly_history(product_id: int, site: int = 1) -> pd.DataFrame:
    """Monthly average prices for one product over about two years (the site's
    own chart data). Fetched on demand; callers cache it."""
    return _chart_history(product_id, site, 3)


def yearly_history(product_id: int, site: int = 1) -> pd.DataFrame:
    """Yearly average prices for one product over about six years (the site's
    own chart data, period 4). Fetched on demand; callers cache it."""
    return _chart_history(product_id, site, 4)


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


def refresh(force: bool = False, deadline: float | None = None) -> None:
    """Fetch each market's latest survey and fill in any missing Tzrifin days.
    Cheap when nothing is new: two small requests at most every half hour.
    Past the deadline (jobs.py's budget) no new fetch is started; what was
    fetched is still saved and the backfill continues next check."""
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
            if deadline is not None and time.monotonic() >= deadline:
                log.warning("wholesale: time budget used up, stopping")
                break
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
        if newest and not (deadline is not None and time.monotonic() >= deadline):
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
                    if deadline is not None and time.monotonic() >= deadline:
                        return d, None  # not checked: asked again next time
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

# The market items with a shelf twin to compare them with. The shelf side is the
# fresh version of each: fresh_names.is_fresh, which produce.prices() already applies.
COMPARABLE = frozenset(
    "tomato cucumber pepper carrot onion potato sweet_potato eggplant zucchini cabbage "
    "cauliflower broccoli lettuce beet radish kohlrabi fennel garlic pumpkin green_beans "
    "artichoke scallion orange clementine grapefruit pomelo lemon avocado banana watermelon "
    "melon pear apple persimmon pomegranate kiwi grapes plum pineapple passion guava".split()
)
# Cherry tomatoes are dearer than the plain ones, so both sides leave them out.
_CHERRY = re.compile("שרי")
# The wholesale side is the median over the market days of the last this many days.
WEEK_DAYS = 7


# Sold so differently in the two places that the prices don't compare.
NOT_COMPARABLE = {
    ("pineapple", "*"): "the market prices whole fruit of unknown size, by the kilo or per fruit",
    ("scallion", "kg"): "shops sell bunches, which come out at a meaningless price per kilo",
    (
        "pumpkin",
        "kg",
    ): "the market sells whole pumpkins of 10–25 kg; shops sell cut, wrapped pieces",
}


def _week_prices(site: int = 1) -> pd.Series:
    """Per variety: the median of its price over the market days in the last
    WEEK_DAYS calendar days, the latest survey day included."""
    s = series(daily(site))
    if s.empty:
        return pd.Series(dtype=float)
    last = s["date"].max()
    recent = s[s["date"] > last - pd.Timedelta(days=WEEK_DAYS)]
    return recent.groupby("product_id")["price"].median()


def shelf_prices() -> pd.DataFrame:
    """Per item and basis: across supermarkets, the median of each store's cheapest
    fresh version of it (organic and cherry tomatoes left out)."""
    import produce  # noqa: PLC0415 (the produce module loads the store directory)

    df = produce.prices()  # already fresh produce only (fresh_names.is_fresh)
    if df.empty:
        return pd.DataFrame()
    d = df[~df["organic"] & df["key"].isin(COMPARABLE)]
    d = d[~d["name"].str.contains(_CHERRY)]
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


def _whole(site: int = 1) -> pd.DataFrame:
    """Per item and basis, the wholesale median over its surveyed varieties, for the
    items that compare with a shelf twin (NOT_COMPARABLE items are left out)."""
    lat = latest(site)
    if lat.empty:
        return pd.DataFrame()
    w = lat[(lat["key"] != "") & lat["price"].notna() & ~lat["name"].str.contains(_CHERRY)].copy()
    w["price"] = w["product_id"].map(_week_prices(site)).fillna(w["price"])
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
    keep = [
        (k, b) not in NOT_COMPARABLE and (k, "*") not in NOT_COMPARABLE
        for k, b in zip(whole["key"], whole["basis"], strict=True)
    ]
    return whole[keep].reset_index(drop=True)


def item_history(
    key: str, unit: str, site: int = 1, df: pd.DataFrame | None = None
) -> pd.DataFrame:
    """One fruit or vegetable's wholesale price per market day (date, wholesale): the
    median over its surveyed varieties, as _whole() takes it, for the stored year or so.
    Empty for items whose market and shelf prices don't compare (NOT_COMPARABLE)."""
    if key not in COMPARABLE or (key, unit) in NOT_COMPARABLE or (key, "*") in NOT_COMPARABLE:
        return pd.DataFrame(columns=["date", "wholesale"])
    s = series(daily(site) if df is None else df)
    if s.empty or "name" not in s:
        return pd.DataFrame(columns=["date", "wholesale"])
    names = s["name"].drop_duplicates()
    ok = {
        n for n in names if item_key(n) == key and basis(n) == unit and not _CHERRY.search(str(n))
    }
    s = s[s["name"].isin(ok)]
    if s.empty:
        return pd.DataFrame(columns=["date", "wholesale"])
    return (
        s.groupby("date")["price"]
        .median()
        .rename("wholesale")
        .reset_index()
        .sort_values("date", ignore_index=True)
    )


def market_floor(site: int = 1) -> pd.DataFrame:
    """Per item and basis, the wholesale median that markup() uses. The produce deals
    check their shelf prices against it: far under the market's price is a unit mix-up."""
    whole = _whole(site)
    if whole.empty:
        return pd.DataFrame(columns=["key", "basis", "wholesale"])
    return whole[["key", "basis", "wholesale"]]


def markup(site: int = 1) -> pd.DataFrame:
    """One row per fruit or vegetable sold both ways on the same basis (per kg
    or per unit): the wholesale price, the typical shelf price, and the gap.

    Wholesale is the median of the item's surveyed varieties (class A where graded,
    else premium), each variety's price its median over the week's market days, so a
    single survey day that swings does not move the gap. Cherry tomatoes are left out
    on both sides."""
    whole = _whole(site)
    if whole.empty:
        return pd.DataFrame()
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
    "yearly_history",
    "item_history",
    "markup",
    "shelf_prices",
]
