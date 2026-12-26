"""Resale deals from the Tax Authority, through the over.org.il public API.

    python over_deals.py --from 2024-01-01 --to today     # weekly windows, resumable
    python over_deals.py --recent 90                      # daily job: re-fetch the last 90 days

--recent is what the daily launchd job runs (ops/refresh_deals.sh). Deals reach the source weeks
after they are signed, so a window fetched once goes stale. --recent re-fetches every week from 90
days ago (or from the end of the last stored window, if that is older) to today and replaces the
stored rows for those dates. If the source returns clearly fewer rows than are stored for a week,
that week is kept as it was and the run says so.

Source: Over (over.org.il), which publishes the Tax Authority's deal records (dataset fd06f5ae).
Its docs say use is open for any purpose, and that high-volume use should keep a local copy.
That is what this does: each weekly window is fetched once and stored in the local database.

Limits it respects: 200 rows per request; a query reports at most 10,000 rows in total, so a
week that is capped is split into single days; one request at a time with a pause; on 429 it waits
for Retry-After. Deal values are declared amounts, not verified market prices.
No Streamlit here.
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
import time
from datetime import date, datetime, timedelta

import db as nadlan_db
import requests

API = "https://www.over.org.il/api/deals/search"
USER_AGENT = "funwithdata-nadlan/1.0 (+https://nadlan.ziondata.link)"
PAGE = 200
CAP = 10000
PAUSE_S = 2.0
TIMEOUT_S = 60
MAX_FAILURES = 5

SCHEMA = """
CREATE TABLE IF NOT EXISTS deals (
    date TEXT NOT NULL, amount REAL, declared_amount REAL, nature TEXT, area_sqm REAL, rooms REAL,
    year_built INTEGER, portion_fraction REAL, price_per_sqm_normalized REAL,
    settlement TEXT, settlement_code TEXT, gush TEXT, helka TEXT, sub_parcel TEXT, addresses TEXT
);
CREATE INDEX IF NOT EXISTS deals_date ON deals(date);
CREATE INDEX IF NOT EXISTS deals_settlement ON deals(settlement);
CREATE TABLE IF NOT EXISTS deal_windows (
    start TEXT NOT NULL, end TEXT NOT NULL, rows INTEGER NOT NULL, done_at TEXT NOT NULL,
    total INTEGER,
    PRIMARY KEY (start, end)
);
"""


class Stop(Exception):
    """The download stopped on purpose; the message says why."""


class Capped(Exception):
    """This window has more than CAP rows, so it must be split."""


def ensure_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)
    cols = {r[1] for r in conn.execute("PRAGMA table_info(deal_windows)")}
    if "total" not in cols:  # older databases: fetched-vs-reported audit column
        conn.execute("ALTER TABLE deal_windows ADD COLUMN total INTEGER")


def _get(session: requests.Session, params: dict, sleep) -> dict:
    failures = 0
    limited = 0
    while True:
        try:
            r = session.get(API, params=params, timeout=TIMEOUT_S)
        except requests.RequestException as exc:
            failures += 1
            if failures >= MAX_FAILURES:
                raise Stop(f"network: {exc}") from exc
            sleep(30)
            continue
        if r.status_code == 429:
            limited += 1
            if limited >= 20:
                raise Stop("still rate-limited (429) after 20 waits")
            try:
                wait = int(r.headers.get("Retry-After") or 60)
            except ValueError:
                wait = 60
            sleep(min(wait, 600))
            continue
        if r.status_code == 200:
            return r.json()
        failures += 1
        if failures >= MAX_FAILURES:
            raise Stop(f"HTTP {r.status_code} for {params}")
        sleep(30)


def fetch_window(session: requests.Session, start: date, end: date, sleep=time.sleep) -> list[dict]:
    """Every deal dated from start to end inclusive. Raises Capped if the window is too big."""
    params = {
        "date_from": start.isoformat(),
        "date_to": end.isoformat(),
        "limit": PAGE,
        "offset": 0,
    }
    first = _get(session, params, sleep)
    total = first.get("total") or 0
    if first.get("total_capped") or total >= CAP:
        raise Capped()
    rows = list(first.get("data") or [])
    while len(rows) < total:
        sleep(PAUSE_S)
        params["offset"] = len(rows)
        body = _get(session, params, sleep)
        if (body.get("total") or 0) != total:
            raise Stop(
                f"total changed mid-pagination for {start}..{end}: "
                f"{total} then {body.get('total')}; window left unstored, rerun"
            )
        page = body.get("data") or []
        if not page:
            raise Stop(
                f"empty page at offset {len(rows)} of {total} for {start}..{end}; "
                "partial window left unstored, rerun"
            )
        rows.extend(page)
    if len(rows) != total:
        raise Stop(f"fetched {len(rows)} of {total} for {start}..{end}; window left unstored")
    return rows


def _row(d: dict) -> tuple:
    return (
        d.get("date"),
        d.get("amount"),
        d.get("declared_amount"),
        d.get("nature"),
        d.get("area_sqm"),
        d.get("rooms"),
        d.get("year_built"),
        d.get("portion_fraction"),
        d.get("price_per_sqm_normalized"),
        d.get("settlement"),
        d.get("settlement_code"),
        d.get("gush"),
        d.get("helka"),
        d.get("sub_parcel"),
        "; ".join(d.get("addresses") or []),
    )


def store(conn: sqlite3.Connection, start: date, end: date, rows: list[dict]) -> None:
    """Replace the window's dates with ``rows`` in one transaction, so an
    overlapping rerun can never double the deals (there is no row key)."""
    with conn:
        conn.execute(
            "DELETE FROM deals WHERE date >= ? AND date <= ?",
            (start.isoformat(), end.isoformat()),
        )
        conn.executemany(
            "INSERT INTO deals VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", [_row(r) for r in rows]
        )
        conn.execute(
            "INSERT OR REPLACE INTO deal_windows (start, end, rows, done_at, total)"
            " VALUES (?,?,?,?,?)",
            (
                start.isoformat(),
                end.isoformat(),
                len(rows),
                datetime.now().isoformat(timespec="seconds"),
                len(rows),  # fetch_window only returns a complete window
            ),
        )


def done_windows(conn: sqlite3.Connection) -> set[tuple[str, str]]:
    return {(s, e) for s, e in conn.execute("SELECT start, end FROM deal_windows")}


def windows(start: date, end: date, days: int = 7):
    cur = start
    while cur <= end:
        yield cur, min(cur + timedelta(days=days - 1), end)
        cur += timedelta(days=days)


def run(
    conn: sqlite3.Connection,
    start: date,
    end: date,
    *,
    log=print,
    sleep=time.sleep,
    session: requests.Session | None = None,
) -> int:
    session = session or requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    ensure_schema(conn)
    done = done_windows(conn)
    total = 0
    pending = [w for w in windows(start, end) if (w[0].isoformat(), w[1].isoformat()) not in done]
    log(f"{len(pending)} weekly windows to fetch")
    for i, (s, e) in enumerate(pending, 1):
        try:
            rows = fetch_window(session, s, e, sleep)
        except Capped:
            new = 0
            for day in windows(s, e, days=1):
                if (day[0].isoformat(), day[1].isoformat()) in done:
                    continue  # stored by an earlier, interrupted run
                rows_day = fetch_window(session, day[0], day[1], sleep)  # one day is never capped
                store(conn, day[0], day[1], rows_day)
                new += len(rows_day)
                sleep(PAUSE_S)
            with conn:  # the week is done once all its days are stored
                conn.execute(
                    "INSERT OR REPLACE INTO deal_windows (start, end, rows, done_at, total)"
                    " VALUES (?,?,?,?,?)",
                    (
                        s.isoformat(),
                        e.isoformat(),
                        new,
                        datetime.now().isoformat(timespec="seconds"),
                        new,
                    ),
                )
            total += new
            log(f"  {i}/{len(pending)} {s}..{e} split by day: {new} deals")
            sleep(PAUSE_S)
            continue
        store(conn, s, e, rows)
        total += len(rows)
        log(f"  {i}/{len(pending)} {s}..{e}: {len(rows)} deals")
        sleep(PAUSE_S)
    return total


SHRINK_TOLERANCE = 0.9  # a re-fetch must return at least 90% of the rows already stored


def _fetch_split(session: requests.Session, s: date, e: date, sleep) -> list[dict]:
    """Every deal from s to e, fetched day by day when the whole range is capped."""
    try:
        return fetch_window(session, s, e, sleep)
    except Capped:
        rows: list[dict] = []
        for d, _ in windows(s, e, days=1):
            sleep(PAUSE_S)
            rows.extend(fetch_window(session, d, d, sleep))  # one day is never capped
        return rows


def refresh_start(conn: sqlite3.Connection, end: date, days: int) -> date:
    """Where a refresh starts: `days` before `end`, or earlier if the stored windows stop earlier."""
    start = end - timedelta(days=days - 1)
    last = conn.execute("SELECT MAX(end) FROM deal_windows").fetchone()[0]
    if last:
        start = min(start, date.fromisoformat(last) + timedelta(days=1))
    return start


def refresh(
    conn: sqlite3.Connection,
    end: date,
    days: int = 90,
    *,
    log=print,
    sleep=time.sleep,
    session: requests.Session | None = None,
) -> dict:
    """Re-fetch the last `days` days (and any gap before them) and replace those dates' rows.

    Returns counts: added (net new rows), weeks, kept (weeks left alone because the source
    returned too few rows).
    """
    session = session or requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    ensure_schema(conn)
    start = refresh_start(conn, end, days)
    todo = list(windows(start, end))
    log(f"refreshing {start}..{end}: {len(todo)} weekly windows")
    added = kept = 0
    for i, (s, e) in enumerate(todo, 1):
        rows = _fetch_split(session, s, e, sleep)
        span = (s.isoformat(), e.isoformat())
        had = conn.execute(
            "SELECT COUNT(*) FROM deals WHERE date >= ? AND date <= ?", span
        ).fetchone()[0]
        if had and len(rows) < had * SHRINK_TOLERANCE:
            kept += 1
            log(f"  {i}/{len(todo)} {s}..{e}: source has {len(rows)}, stored {had}; kept stored")
            sleep(PAUSE_S)
            continue
        with conn:  # the dates' old rows go and the new ones arrive together
            conn.execute("DELETE FROM deals WHERE date >= ? AND date <= ?", span)
            conn.executemany(
                "INSERT INTO deals VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", [_row(r) for r in rows]
            )
            conn.execute(
                "INSERT OR REPLACE INTO deal_windows (start, end, rows, done_at, total)"
                " VALUES (?,?,?,?,?)",
                (*span, len(rows), datetime.now().isoformat(timespec="seconds"), len(rows)),
            )
        added += len(rows) - had
        log(f"  {i}/{len(todo)} {s}..{e}: {len(rows)} deals ({len(rows) - had:+d})")
        sleep(PAUSE_S)
    return {"added": added, "weeks": len(todo), "kept": kept}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--from", dest="start", default="2024-01-01")
    p.add_argument("--to", dest="end", default="today")
    p.add_argument(
        "--recent",
        type=int,
        metavar="DAYS",
        help="re-fetch the last DAYS days up to --to and replace them (the daily job)",
    )
    args = p.parse_args()
    end = date.today() if args.end == "today" else date.fromisoformat(args.end)
    conn = sqlite3.connect(nadlan_db.default_path())
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=30000")  # the app may be reading
    log = lambda m: print(m, flush=True)  # noqa: E731
    try:
        if args.recent:
            r = refresh(conn, end, args.recent, log=log)
            newest, total = conn.execute("SELECT MAX(date), COUNT(*) FROM deals").fetchone()
            print(
                f"done: {r['added']:+d} deals over {r['weeks']} weeks, {r['kept']} weeks kept; "
                f"{total} deals, newest {newest}"
            )
        else:
            n = run(conn, date.fromisoformat(args.start), end, log=log)
            print(f"done: {n} deals stored this run")
    except Stop as exc:
        print(f"stopped: {exc}", file=sys.stderr)
        return 1
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
