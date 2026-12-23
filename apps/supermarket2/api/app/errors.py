"""Map the data layer's upstream errors to HTTP errors."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import TypeVar

from fastapi import HTTPException

from .bridge import data  # noqa: F401  (imported so the bridge is loaded first)

T = TypeVar("T")
log = logging.getLogger(__name__)

# The web app prints `detail` as is, so it is written for visitors.
NOT_FOUND = (
    "No prices are available for this yet. Try another product or a barcode. · "
    "אין עדיין מחירים לחיפוש הזה. נסו מוצר אחר או ברקוד."
)
UNAVAILABLE = (
    "We couldn't load prices just now. Try again in a minute. · "
    "לא הצלחנו לטעון מחירים כרגע. נסו שוב בעוד דקה."
)


@contextmanager
def upstream() -> Iterator[None]:
    """Turn an OSM error into a 502 with the upstream's status, or a 404 when not found."""
    from osm_client import OSMError, OSMNotFound  # type: ignore[import-not-found]

    try:
        yield
    except OSMNotFound as err:
        log.info("not found: %s", err)
        raise HTTPException(status_code=404, detail=NOT_FOUND) from err
    except OSMError as err:
        log.warning("upstream error", exc_info=err)
        raise HTTPException(status_code=502, detail=UNAVAILABLE) from err


def soft(fn: Callable[[], T], label: str) -> tuple[T | None, str | None]:
    """Run a call that may fail upstream; return (value, error) so a page can still render."""
    from osm_client import OSMError  # type: ignore[import-not-found]

    try:
        return fn(), None
    except OSMError:
        log.warning("%s unavailable", label, exc_info=True)
        return None, f"{label} is unavailable right now."
