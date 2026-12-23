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


def bi(en: str, he: str) -> dict[str, str]:
    """A visitor-facing message in both languages, kept separate so the web app can
    mark each one with its own language and text direction."""
    return {"en": en, "he": he}


# The web app puts "Couldn't load <what>:" before `detail`, so the English part is a
# fragment that follows it rather than another "We couldn't load..." prefix. Non-product
# endpoints get neutral data wording; only product routes use PRODUCT_NOT_FOUND.
NOT_FOUND = bi("This data isn't available yet.", "הנתונים האלה עדיין לא זמינים.")
PRODUCT_NOT_FOUND = bi(
    "No prices are available for this product yet. Try another product or a barcode.",
    "אין עדיין מחירים למוצר הזה. נסו מוצר אחר או ברקוד.",
)
UNAVAILABLE = bi(
    "Something went wrong on our side. Try again in a minute.",
    "משהו השתבש אצלנו. נסו שוב בעוד דקה.",
)


@contextmanager
def upstream(
    *, not_found: dict[str, str] = NOT_FOUND, unavailable: dict[str, str] = UNAVAILABLE
) -> Iterator[None]:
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


def soft(fn: Callable[[], T], label: str, label_he: str) -> tuple[T | None, dict[str, str] | None]:
    """Run a call that may fail upstream; return (value, bilingual error) so a page can
    still render."""
    from osm_client import OSMError  # type: ignore[import-not-found]

    try:
        return fn(), None
    except OSMError:
        log.warning("%s unavailable", label, exc_info=True)
        return None, bi(
            f"{label} is unavailable right now.", f"{label_he} אינו זמין כרגע."
        )
