"""FastAPI app for the shared server. ``app`` is what uvicorn loads; the DB opens per request."""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI

from server.routers import ROUTERS
from shared.cache import get_cache
from shared.geostore import GeoStore

DEFAULT_DB = Path(os.environ.get("FW_GEO_DB", "~/funwithdata-data/geo.sqlite")).expanduser()


def create_app(store_path: str | Path = DEFAULT_DB) -> FastAPI:
    app = FastAPI(title="funwithdata shared server", version="0.1.0")
    app.state.store = GeoStore(store_path)
    app.state.cache = get_cache()
    for router in ROUTERS:
        app.include_router(router)

    @app.get("/health", tags=["service"])
    def health() -> dict[str, str]:
        return {"ok": "true", "service": "funwithdata-shared"}

    return app


app = create_app()
