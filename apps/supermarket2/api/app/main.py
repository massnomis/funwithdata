"""supermarket2 API: Israeli grocery prices, read from the Streamlit app's data layer.

Set SUPERMARKETS_SRC (checkout of funwithdata/supermarkets) and
SUPERMARKETS_CACHE_DIR to the same cache folder the Streamlit app keeps current.
"""

from __future__ import annotations

import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse

from .bridge import data  # noqa: F401  (loads the data layer; fails fast if misconfigured)
from .routers import (
    assortment,
    basket,
    chains,
    deals,
    exotic,
    history,
    index,
    maps,
    meat,
    overview,
    pipeline,
    popular,
    products,
    season,
    wholesale,
)


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Opt-in: collect the slow meat and cheese answers at start-up instead of on the first visit.
    if os.environ.get("SUPERMARKETS2_WARM") == "1":
        threading.Thread(target=meat.warm, daemon=True, name="warm-meat").start()
    yield


app = FastAPI(title="supermarket2 API", version="0.3.0", lifespan=lifespan)
# Compress JSON and the map outlines (about 0.5 MB raw) for clients that accept gzip.
app.add_middleware(GZipMiddleware, minimum_size=1000)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["GET"],
    allow_headers=["*"],
)

for module in (
    overview,
    popular,
    products,
    chains,
    pipeline,
    index,
    deals,
    meat,
    assortment,
    wholesale,
    season,
    exotic,
    basket,
    history,
    maps,
):
    app.include_router(module.router)


@app.get("/api/health")
def health() -> dict:
    from . import bridge

    return {"status": "ok", "collection_queue": bridge.collection_stats()}


WEB_DIST = Path(__file__).resolve().parents[2] / "web" / "dist"
if WEB_DIST.is_dir():
    _root = WEB_DIST.resolve()

    @app.get("/{path:path}", include_in_schema=False)
    def web(path: str):
        if path.startswith("api/"):
            return JSONResponse({"detail": "not found"}, status_code=404)
        candidate = (_root / path).resolve()
        if path and candidate.is_file() and _root in candidate.parents:
            # Built files under assets/ carry a content hash in their name,
            # so a changed file is a new address and this copy can be kept
            # for a year. Everything else is rechecked, so a deploy is
            # picked up on the next visit instead of hours later.
            cache = (
                "public, max-age=31536000, immutable"
                if path.startswith("assets/")
                else "no-cache"
            )
            return FileResponse(candidate, headers={"Cache-Control": cache})
        if path.startswith("assets/") or path.rsplit(".", 1)[-1] in {
            "js", "css", "svg", "png", "ico", "json", "map", "woff2",
        }:
            # A missing script or style must say so. Answering with the
            # front page (200, HTML) leaves a visitor who still holds an
            # old page reference staring at a blank screen.
            return JSONResponse({"detail": "not found"}, status_code=404)
        return FileResponse(_root / "index.html", headers={"Cache-Control": "no-cache"})
