"""Read-only JSON API for nadlan2: sales on a parcel, comparable sales, place and address search,
and saved searches that report new sales.

Run (from apps/nadlan2_service):
      NADLAN_PRICES=/path/to/nadlan_prices uvicorn api.app:app --host 127.0.0.1 --port 8780
      add NADLAN_REDIS_URL=redis://127.0.0.1:6379/0 to turn on caching, rate limits and saved searches.

The site keeps working without this service. See apps/nadlan2/README.md for the settings.
"""

from __future__ import annotations

import calendar
import re
import secrets
from datetime import date

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .cache import Cache
from .config import Settings, load_settings
from .store import Store

DIGITS = re.compile(r"^\d{1,9}$")
WINDOWS = (3, 6, 12)
AREA_TOLERANCE = 0.15  # the same ±15% band the estimate page uses


class SavedSearch(BaseModel):
    code: int = Field(..., ge=1)
    area: float = Field(..., ge=20, le=400)
    window: int = Field(12, description="months: 3, 6 or 12")
    rooms: float | None = Field(None, ge=1, le=10)
    built: int | None = Field(None, ge=1900, le=date.today().year + 1)


def window_since(through: str, months: int) -> str:
    """The date ``months`` before ``through``, keeping the day or the month's last day."""
    y, m, d = (int(x) for x in through.split("-"))
    total = y * 12 + (m - 1) - months
    ny, nm = divmod(total, 12)
    nm += 1
    nd = min(d, calendar.monthrange(ny, nm)[1])
    return f"{ny:04d}-{nm:02d}-{nd:02d}"


def create_app(settings: Settings | None = None, cache: Cache | None = None) -> FastAPI:
    settings = settings or load_settings()
    store = Store(settings)
    cache = cache if cache is not None else Cache(settings.redis_url, settings.cache_ttl)

    app = FastAPI(
        title="Nadlan API",
        version="1.0",
        description="Read-only sales data from the nadlan2 pipeline. Whole-unit residential sales, as on the site.",
    )
    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(settings.cors_origins),
            allow_methods=["GET", "POST"],
            allow_headers=["content-type"],
        )

    def client_key(request: Request) -> str:
        if settings.trust_proxy and request.headers.get("cf-connecting-ip"):
            return request.headers["cf-connecting-ip"]
        return request.client.host if request.client else "unknown"

    @app.middleware("http")
    async def rate_limit(request: Request, call_next):
        if request.url.path != "/v1/health" and cache.over_limit(
            client_key(request), settings.rate_limit, settings.rate_window
        ):
            return JSONResponse(
                {"detail": "Too many requests. Try again shortly."},
                status_code=429,
                headers={"Retry-After": str(settings.rate_window)},
            )
        return await call_next(request)

    def need_db() -> None:
        if not store.available:
            raise HTTPException(503, "The deal database is not available on this server.")

    def cached(request: Request, compute):
        # B6: outside file mode the response cache is bypassed, so a
        # fallback (SQLite) answer is never cached as a core answer and
        # flipping ZIONDATA_PROPERTY_SOURCE cannot serve up to an hour
        # of the other source. Search is cheap; correctness wins.
        if store.source_mode() != "file":
            return compute()
        key = "api:" + request.url.path + "?" + str(sorted(request.query_params.multi_items()))
        hit = cache.get_json(key)
        if hit is not None:
            return hit
        value = compute()
        cache.set_json(key, value)
        return value

    def through_or_404() -> str:
        need_db()
        through = store.deals_through()
        if not through:
            raise HTTPException(503, "The deal database has no records.")
        return through

    @app.get("/v1/health", tags=["service"])
    def health():
        return {
            "ok": True,
            "database": store.available,
            "deals_through": store.deals_through() if store.available else None,
            "redis": cache.up,
            "redis_error": cache.error_text,
            "cache_errors": cache.errors,
        }

    @app.get("/v1/parcels/{code}/{gush}/{helka}", tags=["sales"])
    def parcel(
        request: Request, code: int, gush: str, helka: str, limit: int = Query(200, ge=1, le=200)
    ):
        if not DIGITS.match(gush) or not DIGITS.match(helka):
            raise HTTPException(422, "Block (gush) and parcel (helka) are numbers.")

        def compute():
            through = through_or_404()
            total, sales = store.parcel_sales(code, gush, helka, limit)
            return {
                "code": code,
                "gush": gush,
                "helka": helka,
                "count": total,
                "shown": len(sales),
                "sales": sales,
                "deals_through": through,
                "rule": "Whole-unit sales of residential property, as in the pipeline.",
            }

        return cached(request, compute)

    @app.get("/v1/comps", tags=["sales"])
    def comps(
        request: Request,
        code: int,
        area: float = Query(..., ge=20, le=400),
        window: int = Query(12),
        rooms: float | None = Query(None, ge=1, le=10),
        built: int | None = Query(None, ge=1900, le=date.today().year + 1),
        limit: int = Query(50, ge=1, le=200),
    ):
        if window not in WINDOWS:
            raise HTTPException(422, "window must be 3, 6 or 12 months.")

        def compute():
            through = through_or_404()
            lo, hi = area * (1 - AREA_TOLERANCE), area * (1 + AREA_TOLERANCE)
            res = store.comps(code, window_since(through, window), lo, hi, rooms, built, limit)
            return {
                "code": code,
                "area": area,
                "area_range": [round(lo, 1), round(hi, 1)],
                "window_months": window,
                "since": window_since(through, window),
                "rooms": rooms,
                "built": built,
                "deals_through": through,
                **res,
            }

        return cached(request, compute)

    @app.get("/v1/search", tags=["search"])
    def search(
        request: Request,
        q: str = Query(..., min_length=2, max_length=60),
        limit: int = Query(20, ge=1, le=50),
    ):
        def compute():
            need_db()
            return {"q": q, "results": store.search_places(q.strip(), limit)}

        return cached(request, compute)

    @app.get("/v1/search/addresses", tags=["search"])
    def search_addresses(
        request: Request, code: int, q: str = Query(..., min_length=3, max_length=60)
    ):
        def compute():
            need_db()
            return {"code": code, "q": q, "results": store.search_addresses(code, q.strip())}

        return cached(request, compute)

    # ----- saved searches (no accounts: the token is the key) -----

    def check_window(search: dict) -> dict:
        through = through_or_404()
        lo, hi = search["area"] * (1 - AREA_TOLERANCE), search["area"] * (1 + AREA_TOLERANCE)
        return store.comps(
            search["code"],
            window_since(through, search["window"]),
            lo,
            hi,
            search.get("rooms"),
            search.get("built"),
            200,
        ) | {"deals_through": through}

    @app.post("/v1/saved", tags=["saved"], status_code=201)
    def save(body: SavedSearch):
        need_db()
        if not cache.up:
            raise HTTPException(503, "Saved searches need the Redis store, which is not reachable.")
        through = through_or_404()
        token = secrets.token_urlsafe(16)
        record = {"search": body.model_dump(), "created": through, "last_checked": through}
        if not cache.put_saved(token, record, settings.saved_days * 86400):
            raise HTTPException(503, "Could not save the search right now.")
        return {"token": token, "expires_in_days": settings.saved_days, "search": record["search"]}

    def load_saved(token: str) -> dict:
        if not re.fullmatch(r"[A-Za-z0-9_-]{16,64}", token):
            raise HTTPException(404, "No saved search with that link.")
        if not cache.up:
            raise HTTPException(503, "Saved searches need the Redis store, which is not reachable.")
        rec = cache.get_saved(token)
        if rec is None:
            raise HTTPException(404, "No saved search with that link. It may have expired.")
        return rec

    @app.get("/v1/saved/{token}", tags=["saved"])
    def saved(token: str):
        rec = load_saved(token)
        res = check_window(rec["search"])
        return {
            "search": rec["search"],
            "created": rec["created"],
            "last_checked": rec["last_checked"],
            "total": res["total"],
            "median_ppm": res["median_ppm"],
            "deals_through": res["deals_through"],
        }

    @app.get("/v1/saved/{token}/changes", tags=["saved"])
    def saved_changes(token: str):
        """Sales since the last check. Calling it moves the check date forward, so the next call starts from here."""
        rec = load_saved(token)
        res = check_window(rec["search"])
        new = [r for r in res["rows"] if r["date"] > rec["last_checked"]]
        previous = rec["last_checked"]
        rec["last_checked"] = res["deals_through"]
        cache.update_saved(token, rec)
        return {
            "search": rec["search"],
            "since": previous,
            "new_sales": len(new),
            "new": new[:20],
            "deals_through": res["deals_through"],
        }

    return app


app = create_app()
