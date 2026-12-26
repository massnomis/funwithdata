"""Fetch the public price pages from nadlan.gov.il into the local database.

    python crawl.py                 # everything: settlements, their rents, then neighbourhoods
    python crawl.py --only settlements
    python crawl.py --max 20        # a small trial

Polite by design: one request at a time with the 5 second pause that the site's robots.txt asks
for, an honest User-Agent, and a stop if the site looks like it is refusing us. About 2,100
requests, so around three hours. Safe to stop and start again: pages fetched in the last
``--refresh-days`` days are skipped. The site's data changes about once a month.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import source
from db import Store

MAX_CONSECUTIVE_MISSING = (
    30  # a file store that denies everything is blocking us, not missing files
)
MAX_CONSECUTIVE_ERRORS = 5
RETRY_PAUSE_S = 60


class Stop(Exception):
    """The crawl stopped early, on purpose; the message says why."""


@dataclass
class Tally:
    fetched: int = 0
    missing: int = 0
    skipped: int = 0
    errors: int = 0
    notes: list[str] = field(default_factory=list)


def fetch_one(
    store: Store,
    client: source.Client,
    kind: str,
    market: str,
    pid: int,
    tally: Tally,
    sleep: Callable[[float], None],
    run: dict,
) -> None:
    """Fetch and store one page, retrying passing errors. Tracks runs of misses and errors."""
    for attempt in range(1, 4):
        try:
            doc = client.get(source.page_path(kind, market, pid))
            break
        except source.SourceError as exc:
            tally.errors += 1
            run["errors"] += 1
            tally.notes.append(str(exc))
            if run["errors"] >= MAX_CONSECUTIVE_ERRORS:
                raise Stop(f"{run['errors']} errors in a row, last: {exc}") from exc
            if attempt == 3:
                return
            sleep(RETRY_PAUSE_S)
    else:  # pragma: no cover - the loop always breaks or returns
        return
    run["errors"] = 0
    if doc is None:
        store.mark_missing(kind, pid, market)
        tally.missing += 1
        run["missing"] += 1
        if run["missing"] >= MAX_CONSECUTIVE_MISSING:
            raise Stop(
                f"{run['missing']} files in a row were refused: blocked, or the paths changed"
            )
        return
    run["missing"] = 0
    try:
        page = source.parse_page(kind, market, doc)
    except (ValueError, KeyError, TypeError) as exc:
        # Do not save, and do not mark fresh: the old page stays until the
        # feed shape is understood. A run of these stops the crawl loudly.
        tally.errors += 1
        run["errors"] += 1
        tally.notes.append(f"{kind} {market} {pid}: {exc}")
        if run["errors"] >= MAX_CONSECUTIVE_ERRORS:
            raise Stop(f"{run['errors']} unparsable pages in a row, last: {exc}") from exc
        return
    store.save_page(kind, market, page)
    tally.fetched += 1


def crawl_step(
    store: Store,
    client: source.Client,
    kind: str,
    market: str,
    ids: list[int],
    *,
    refresh_days: float,
    limit: int | None,
    tally: Tally,
    log: Callable[[str], None],
    sleep: Callable[[float], None],
) -> None:
    run = {"missing": 0, "errors": 0}
    todo = [i for i in ids if not store.is_fresh(kind, i, market, refresh_days)]
    tally.skipped += len(ids) - len(todo)
    if limit is not None:
        todo = todo[:limit]
    log(f"{kind} {market}: {len(todo)} to fetch, {len(ids) - len(todo)} already fresh")
    for n, pid in enumerate(todo, 1):
        fetch_one(store, client, kind, market, pid, tally, sleep, run)
        if n % 25 == 0 or n == len(todo):
            log(
                f"  {kind} {market} {n}/{len(todo)} (fetched {tally.fetched}, missing {tally.missing})"
            )


def run(
    store: Store,
    client: source.Client,
    *,
    only: str | None = None,
    refresh_days: float = 25,
    limit: int | None = None,
    log: Callable[[str], None] = print,
    sleep: Callable[[float], None] = time.sleep,
) -> Tally:
    tally = Tally()
    if not store.settlement_ids():
        log("fetching the settlement index (one 7 MB file)")
        index = client.get("index/PolyNeighSett.json")
        if not index:
            raise Stop("the settlement index is not available")
        store.save_settlement_ids(source.settlement_ids(index))
    settlements = store.settlement_ids()
    log(f"{len(settlements)} settlements in the index")

    steps = []
    if only in (None, "settlements"):
        steps += [("settlement", "buy"), ("settlement", "rent")]
    if only in (None, "neighborhoods"):
        steps += [("neighborhood", "buy")]
    for kind, market in steps:
        ids = settlements if kind == "settlement" else store.neighborhood_ids()
        if not ids:
            log(f"no {kind} ids yet; run the settlement step first")
            continue
        crawl_step(
            store,
            client,
            kind,
            market,
            ids,
            refresh_days=refresh_days,
            limit=limit,
            tally=tally,
            log=log,
            sleep=sleep,
        )
    log(
        f"done: fetched {tally.fetched}, missing {tally.missing}, skipped {tally.skipped}, errors {tally.errors}"
    )
    return tally


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--only", choices=["settlements", "neighborhoods"])
    parser.add_argument(
        "--max", type=int, dest="limit", help="fetch at most this many pages per step"
    )
    parser.add_argument("--refresh-days", type=float, default=25)
    parser.add_argument(
        "--delay",
        type=float,
        default=source.CRAWL_DELAY_S,
        help="seconds between requests (default 5, the site's request; do not go lower)",
    )
    args = parser.parse_args()
    if args.delay < source.CRAWL_DELAY_S:
        print(
            f"refusing a delay under {source.CRAWL_DELAY_S} s: it is what the site asks for",
            file=sys.stderr,
        )
        return 2
    store = Store()
    try:
        run(
            store,
            source.Client(delay_s=args.delay),
            only=args.only,
            refresh_days=args.refresh_days,
            limit=args.limit,
        )
    except Stop as exc:
        print(f"stopped: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
