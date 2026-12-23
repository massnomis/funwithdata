"""Map the data layer's upstream errors to HTTP errors."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import TypeVar

from fastapi import HTTPException

from .bridge import data  # noqa: F401  (imported so the bridge is loaded first)

T = TypeVar("T")


@contextmanager
def upstream() -> Iterator[None]:
    """Turn an OSM error into a 502 with the upstream's status, or a 404 when not found."""
    from osm_client import OSMError, OSMNotFound  # type: ignore[import-not-found]

    try:
        yield
    except OSMNotFound as err:
        raise HTTPException(status_code=404, detail=str(err)) from err
    except OSMError as err:
        raise HTTPException(status_code=502, detail=f"Upstream error: {err}") from err


def soft(fn: Callable[[], T], label: str) -> tuple[T | None, str | None]:
    """Run a call that may fail upstream; return (value, error) so a page can still render."""
    from osm_client import OSMError  # type: ignore[import-not-found]

    try:
        return fn(), None
    except OSMError as err:
        return None, f"{label} is unavailable right now ({err})."
