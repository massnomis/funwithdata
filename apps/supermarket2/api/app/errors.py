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

# The web app puts "Couldn't load <what>:" before `detail`, so the English part is a
# fragment that follows it rather than another "We couldn't load..." prefix. Non-product
# endpoints get neutral data wording; only product routes use PRODUCT_NOT_FOUND.
NOT_FOUND = "This data isn't available yet. · הנתונים האלה עדיין לא זמינים."
PRODUCT_NOT_FOUND = (
    "No prices are available for this product yet. Try another product or a barcode. · "
    "אין עדיין מחירים למוצר הזה. נסו מוצר אחר או ברקוד."
)
UNAVAILABLE = (
    "Something went wrong on our side. Try again in a minute. · משהו השתבש אצלנו. נסו שוב בעוד דקה."
)


@contextmanager
def upstream(*, not_found: str = NOT_FOUND, unavailable: str = UNAVAILABLE) -> Iterator[None]:
    """Turn an OSM error into a 502 with the upstream's status, or a 404 when not found."""
    from osm_client import OSMError, OSMNotFound  # type: ignore[import-not-found]

    try:
        yield
    except OSMNotFound as err:
        log.info("not found: %s", err)
        raise HTTPException(status_code=404, detail=not_found) from err
    except OSMError as err:
        log.warning("upstream error", exc_info=err)
        raise HTTPException(status_code=502, detail=unavailable) from err


def soft(fn: Callable[[], T], label: str) -> tuple[T | None, str | None]:
    """Run a call that may fail upstream; return (value, error) so a page can still render."""
    from osm_client import OSMError  # type: ignore[import-not-found]

    try:
        return fn(), None
    except OSMError:
        log.warning("%s unavailable", label, exc_info=True)
        return None, f"{label} is unavailable right now."
